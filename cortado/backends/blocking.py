"""
Native PySpark implementation of MixMax, built for extreme scale. This implementation will be slower than `crema`
for small datasets, but should be capable of scaling to large datasets, including PSM-level FDR at scale.
"""

import logging as _logging
from typing import (
    Any as _Any,
    Dict as _Dict,
    Iterable as _Iterable,
    Optional as _Optional,
    Union as _Union,
)

import numpy as np
from numba import njit as _njit
import numpy as _np
import pandas as _pd
from scipy.ndimage import uniform_filter1d as _uniform_filter1d
from pyspark.sql import Column as _Col
from pyspark.sql import functions as _fns

from pyspark.ml.feature import QuantileDiscretizer as _QuantileDiscretizer

from cortado.utils import estimate_pi0
from crema.qvalues import _fdr2qvalue

from wheely.mammoth import (
    PsmDataset as _PsmDataset,
    ConfidenceDataset as _ConfidenceDataset,
)

_logger = _logging.getLogger(__name__)

_mixmax = "mixmax"

__all__ = [
    "run_blocking_mixmax",
    "compute_mixmax_spark_blocking_local",
    "estimate_pep",
]


@_njit
def _harmonic_sum(n: int) -> float:
    if n <= 0:
        return 0.0
    if n < 1000:
        s = 0.0
        for i in range(1, n + 1):
            s += 1.0 / float(i)
        return s
    # Euler-Maclaurin expansion for H_n, accurate to <1e-16 for n >= 1000
    nf = float(n)
    inv_n = 1.0 / nf
    inv_n2 = inv_n * inv_n
    return (
        np.log(nf)
        + 0.5772156649015328606
        + 0.5 * inv_n
        - inv_n2 * (1.0 / 12.0 - inv_n2 * (1.0 / 120.0))
    )


@_njit
def _sigma_p_hat_range(
    a: int, n_z: int, n_w_le_z: float, pi0_v: float, pi1_v: float
) -> float:
    if n_z <= 0:
        return 0.0
    lo = a + 1
    hi = a + n_z
    # est(k) = (W - pi0*k)/(pi1*k) >= 1.0  <=>  k <= W
    k_one_hi = int(np.floor(n_w_le_z))
    if k_one_hi > hi:
        k_one_hi = hi
    res = 0.0
    if k_one_hi >= lo:
        res += float(k_one_hi - lo + 1)
    # est(k) <= 0.0  <=>  pi0*k >= W
    if pi0_v > 0.0:
        k_pos_hi = int(np.floor(n_w_le_z / pi0_v))
        if k_pos_hi > hi:
            k_pos_hi = hi
    else:
        k_pos_hi = hi
    mid_lo = k_one_hi + 1 if k_one_hi + 1 > lo else lo
    # Handle any small prefix (k <= 1000) exactly in O(1) so the Euler-
    # Maclaurin tail below always has m = mid_lo - 1 >= 1000.
    if k_pos_hi >= mid_lo and mid_lo <= 1000:
        prefix_hi = k_pos_hi if k_pos_hi < 1000 else 1000
        for k in range(mid_lo, prefix_hi + 1):
            est = (n_w_le_z - pi0_v * float(k)) / (pi1_v * float(k))
            if est > 1.0:
                est = 1.0
            elif est < 0.0:
                est = 0.0
            res += est
        mid_lo = prefix_hi + 1
    if k_pos_hi >= mid_lo:
        cnt = k_pos_hi - mid_lo + 1
        if cnt <= 1000000:
            for k in range(mid_lo, k_pos_hi + 1):
                est = (n_w_le_z - pi0_v * float(k)) / (pi1_v * float(k))
                if est > 1.0:
                    est = 1.0
                elif est < 0.0:
                    est = 0.0
                res += est
        else:
            # Compute H(k_pos_hi) - H(mid_lo - 1) via log1p so the Euler-
            # Mascheroni constant and leading log terms do not cancel.
            m = float(mid_lo - 1)
            nf = float(k_pos_hi)
            inv_n = 1.0 / nf
            inv_m = 1.0 / m
            inv_n2 = inv_n * inv_n
            inv_m2 = inv_m * inv_m
            h_diff = (
                np.log1p(float(cnt) / m)
                + 0.5 * (inv_n - inv_m)
                - (inv_n2 * (1.0 / 12.0 - inv_n2 / 120.0))
                + (inv_m2 * (1.0 / 12.0 - inv_m2 / 120.0))
            )
            mid_sum = (n_w_le_z * h_diff - pi0_v * float(cnt)) / pi1_v
            if mid_sum < 0.0:
                mid_sum = 0.0
            elif mid_sum > float(cnt):
                mid_sum = float(cnt)
            res += mid_sum
    return res


def run_blocking_mixmax(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc=False,
    pi0_kwargs: _Dict[str, _Any] = dict(),
    **kwargs,
) -> _ConfidenceDataset:
    """
    Estimate FDR using Spark to down-sample, then invoke an efficient driver-local implementation of MixMax.

    To use this backend for FDR estimation, use::

        backend = "blocking_mixmax"

    Due to the nature of this implementation, it will not return the precise *q*-value that would be estimated
    from the algorithm using full-precision scores. Instead, the reduction tracks the loss of precision and
    computes exact bounds for the range of possible estimates; the upper bound is returned (in the ``q-value``
    column) to guarantee that this procedure correctly controls FDR at any desired level.

    Lower bounds for *q*-value estimates are also returned (in the ``q-value_lwr`` column), to permit inspection
    and evaluation of the loss of precision. Precision will generally be improved by increasing the ``num_blocks``
    parameter, and vice-versa.

    In addition to *q*-values, posterior error probabilities (PEP) are estimated from down-sampled statistics
    by :py:func:`~cortado.backends.blocking.estimate_pep`.

    Parameters
    ----------
    dataset : PsmDataset
        The dataset over which to estimate *q*-values
    score_column : str | pyspark.sql.Column
        The column to use for ranking PSMs and estimating *q*-values
    desc : boolean, optional
        True if lower score values should be considered better. Default: ``False``
    pi0_kwargs : optional
        The MixMax procedure requires estimating the proportion of target sequences searched that are not found,
        also known as π₀ or `pi0`. This estimate is made from a sample of the full dataset; for more information
        see :py:func:`cortado.utils.estimate_pi0`.

        Notable keys:

        * ``subset_size`` the (approximate) number of PSMs to sample for ``pi0`` estimation
    num_blocks : int, optional
        The number of blocks into which PSMs will be sampled prior to estimating *q*-values.
        Default: 100,000
    kwargs :
        Additional keyword arguments are passed to :py:func:`~cortado.backends.blocking.compute_mixmax_spark_blocking_local`

    Returns
    -------
    out : wheely.mammoth.ConfidenceDataset
        The returned dataset will be a :py:class:`~wheely.mammoth.ConfidenceDataset` including a ``qvalue_column``,
        ``errprob_column``, and ``pi0`` estimate.
    """
    # If not specified this will "just work", but we pop it just in case
    method = kwargs.pop("method", _mixmax)

    if method != _mixmax:
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "{_mixmax}" method is supported!'
        )

    pi0 = estimate_pi0(dataset, score_column, desc, **pi0_kwargs)

    if pi0 == 1.0:
        # Singular case: all targets are false, all q-values are 1.0

        _logger.warning("Got pi0 == 1.0! All q-values will be 1.0!")

        qval_df = dataset.data.withColumns(
            {
                "q-value": _fns.lit(1.0),
                "q-value_lwr": _fns.lit(1.0),
                "errprob": _fns.lit(1.0),
            }
        )
    else:
        qval_df = compute_mixmax_spark_blocking_local(
            dataset, score_column, desc, pi0, **kwargs
        )

    assert "q-value" in qval_df.columns
    assert "errprob" in qval_df.columns

    return _ConfidenceDataset(
        qval_df,
        pi0=pi0,
        qvalue_column="q-value",
        errprob_column="errprob",
        target_column=dataset.target_column,
        spectrum_columns=dataset.spectrum_columns,
        score_columns=dataset.score_columns,
        peptide_column=dataset.peptide_column,
        charge_column=dataset.charge_column,
        protein_column=dataset.protein_column,
        protein_delim=dataset.protein_delim,
    )


def compute_mixmax_spark_blocking_local(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool,
    pi0: float,
    num_blocks: int = 100000,
    errprob_filt_frac: float = None,
    errprob_decoy_ratio: float = None,
    errprob_kwargs: _Optional[_Dict[str, _Any]] = None,
    block_relative_error: float = None,
):
    """
    Run MixMax to estimate *q*-values for the provided dataset, using the given score and
    direction.

    Parameters
    ----------
    dataset : PsmDataset
        The dataset over which to estimate *q*-values
    score_column : str | pyspark.sql.Column
        The column to use for ranking PSMs and estimating *q*-values
    desc : boolean
        True if lower score values should be considered better
    pi0 : float
        The estimated proportion of target sequences searched that are not found
    num_blocks : int, optional
        The number of blocks into which PSMs will be sampled prior to estimating *q*-values.
    errprob_filt_frac : float, optional
        Deprecated alias for ``errprob_kwargs.filter_fraction``
    errprob_decoy_ratio : float, optional
        Deprecated alias for ``errprob_kwargs.decoy_ratio``
    errprob_kwargs : dict, optional
        Additional keyword arguments to pass to :py:func:`~cortado.backends.blocking.estimate_pep`
    block_relative_error : float, optional
        Relative error enforced by PySpark's `QuantileDiscretizer` in picking block boundaries.

    Returns
    -------
    data : pyspark.sql.DataFrame
        The dataset's underlying :py:class:`pyspark.sql.DataFrame` with additional
        columns for ``q-value``, ``q-value_lwr``, and ``errprob``.
    """

    assert 0 <= pi0 < 1, f"pi_0 out of range: {pi0}"

    pi1 = 1.0 - pi0

    score_column = (
        score_column
        if isinstance(score_column, _Col)
        else _fns.col(score_column)
    )

    # Get the column name this way to support users passing
    # a pyspark.sql.Column containing the score.
    score_column_name = dataset.data.select(score_column).columns[0]

    # Step 0: Fit a quantizer to give us defined blocks

    spark_blocks, data = apply_spark_blocking(
        dataset.data,
        num_blocks,
        score_column_name,
        dataset.target_column,
        block_relative_error=block_relative_error,
    )

    # ... and collect all the blocks locally onto the driver
    pd_blocks = spark_blocks.toPandas()

    # Sort best to worst
    pd_blocks.sort_values("__max_score", ascending=desc, inplace=True)

    @_njit
    def calculate_mixmax_qval_blocked(score, tgts, decs):
        # Step 1: Compute histograms over blocks
        # assert len(score) == len(tgts) == len(decs)

        n_w_lt = _np.zeros(len(decs))  # histogram for N_{w<=z}
        n_z_lt = _np.zeros(len(decs))  # histogram for N_{z<=z}

        n_w_lt[-1] = 0
        n_z_lt[-1] = 0

        for j in range(len(decs) - 2, -1, -1):
            # We can linearly compute this because all blocks are assumed to
            # have distinct scores; in the general impl you have to account
            # for ties by (possibly) looking ahead.
            n_w_lt[j] = n_w_lt[j + 1] + tgts[j + 1]
            n_z_lt[j] = n_z_lt[j + 1] + decs[j + 1]

        # Step 2: Use the histograms to compute key values underlying the calculation.
        # We only calculate these values once per block, so we need to estimate the result of
        # visiting multiple decoys, then multiple targets. It's critical here to pay attention
        # to boundary conditions and off-by-one errors, as these could affect the error bounds
        # of this rough estimate.

        fdr = np.zeros(len(tgts))
        alt_fdr = np.zeros(len(tgts))

        e1_cum = 0.0
        alt_e1_cum = 0.0

        n_w_ge_w = 0
        n_z_ge_w = 0
        alt_n_w_ge_w = 0
        alt_n_z_ge_w = 0

        for i in range(0, len(tgts)):
            # Counts in the ith block
            n_w = tgts[i]
            n_z = decs[i]

            # Conservatively, assume that all the decoys in the block have the best score, and all
            # the targets have the worst score.

            # Total less than or equal to this block's decoys assuming
            # this block's targets are less than all its decoys
            n_w_le_z = n_w_lt[i] + n_w

            # Count all this block's decoys using O(1) clamped-region skip + zero-alloc loop.
            n_z_le_z = int(n_z_lt[i])
            sigma_p_hat = _sigma_p_hat_range(
                n_z_le_z, int(n_z), float(n_w_le_z), pi0, pi1
            )

            e1_cum += sigma_p_hat * pi1

            n_z_ge_w += n_z  # assuming this block's targets are less than all its decoys

            if n_w > 0:
                # Give most conservative interpretation of this block by dividing by n_w_ge_w + 1,
                # then accumulating the full n_w targets after this
                fdr[i] = min(1.0, (pi0 * n_z_ge_w + e1_cum) / (n_w_ge_w + 1))
            else:
                fdr[i] = 1.0

            n_w_ge_w += n_w  # assuming this block's targets are all equal

            # Alternatively, assume that all the targets in the block have the best score, and all
            # the decoys have the worst score.

            # Total less than or equal to the previous block's decoys (which are only being accounted
            # for with these targets, under the alternative anti-conservative assumption).
            # (assuming each block's targets are greater than all its decoys)
            alt_n_w_le_z = n_w_lt[i]

            # Important! The number of decoys counted in this block needs to be decs[i - 1]
            # to ensure we lag the decoys to "come after" the block where they're recorded!
            alt_n_z = decs[i - 1] if i > 0 else 0

            alt_n_z_le_z = int(n_z_lt[i - 1])
            alt_sigma_p_hat = _sigma_p_hat_range(
                alt_n_z_le_z, int(alt_n_z), float(alt_n_w_le_z), pi0, pi1
            )

            alt_e1_cum += alt_sigma_p_hat * pi1

            alt_n_w_ge_w += n_w

            # lagging cumulative sum
            alt_n_z_ge_w += alt_n_z

            if alt_n_w_ge_w > 0:
                alt_fdr[i] = min(
                    1.0, (pi0 * alt_n_z_ge_w + alt_e1_cum) / alt_n_w_ge_w
                )
            else:
                alt_fdr[i] = 1.0

        # This method requires worst-to-best sorting
        qval = _fdr2qvalue(score[::-1], fdr[::-1])[::-1]
        qval_lwr = _fdr2qvalue(score[::-1], alt_fdr[::-1])[::-1]

        return (
            [
                "q-value",
                "q-value_lwr",
            ],
            (
                qval,
                qval_lwr,
            ),
        )

    scores, tgts, decs = [
        pd_blocks[c].to_numpy()
        for c in ["__max_score", "__num_targets", "__num_decoys"]
    ]

    # Compute MixMax results for blocks -- multiple columns returned as ([names], [values])
    cols, arrs = calculate_mixmax_qval_blocked(scores, tgts, decs)

    # Compute PEPs for blocks
    _errprob_kwargs = dict(errprob_kwargs or dict())
    if errprob_filt_frac is not None:
        _logger.warning(
            "errprob_filter_frac is deprecated; use errprob_kwargs.filter_fraction"
        )

        if "filter_fraction" not in _errprob_kwargs:
            _errprob_kwargs["filter_fraction"] = errprob_filt_frac
    if errprob_decoy_ratio is not None:
        _logger.warning(
            "errprob_decoy_ratio is deprecated; use errprob_kwargs.decoy_ratio"
        )

        if "decoy_ratio" not in _errprob_kwargs:
            _errprob_kwargs["decoy_ratio"] = errprob_decoy_ratio
    block_errprobs = estimate_pep(
        tgts,
        decs,
        **_errprob_kwargs,
    )

    pd_blocks = pd_blocks.assign(
        **dict(zip(cols, arrs)),
        errprob=block_errprobs,
    )

    block_fdr_data = dataset.data.sparkSession.createDataFrame(
        pd_blocks[
            [
                "__block",
                "q-value",
                "q-value_lwr",
                "errprob",
            ]
        ],
        verifySchema=False,
    )

    # Step 4: Join block-level FDR estimates back into the full dataset.
    # Don't bother to re-estimate FDR more granularly as that can be
    # very slow.
    join_data = data.join(
        # Key optimization: broadcast the block-level data
        _fns.broadcast(block_fdr_data),
        on="__block",
        how="left",
    ).drop("__block")

    return join_data


def apply_spark_blocking(
    df,
    num_blocks,
    score_column_name,
    target_column_name,
    block_relative_error=None,
):
    """
    Down-sample the given :py:class:`pyspark.sql.DataFrame` to "blocks" with
    a range of scores and counts of targets/decoys. This is suitable for more
    efficient computation of cumulative sums.

    Parameters
    ----------
    df
        The :py:class:`pyspark.sql.DataFrame` which will be reduced
    num_blocks : int
        The (approximate) number of blocks that will be created
    score_column_name : str
        The column with score values
    target_column_name : str
        The column with the boolean target/decoy flag (True == target)
    block_relative_error : float, optional
        The relative error to enforce when picking block boundaries.
        This is passed to PySpark's ``QuantileDiscretizer`` when not ``None``.

    Returns
    -------
    blocks
        The down-sampled dataframe with one row per block
    data
        The original input data, with an added column indicating the block each row belongs to
    """
    assert num_blocks and num_blocks > 1, f"Invalid {num_blocks=}"

    _disc = _QuantileDiscretizer(
        numBuckets=num_blocks,
        inputCol=score_column_name,
        outputCol=f"__block",
    )

    if block_relative_error is not None:
        _disc.setRelativeError(block_relative_error)

    disc = _disc.fit(df)

    # this should be efficiently parallelized
    data = disc.transform(df)

    # ...and compute block-level stats within each partition. This will reduce the dataset
    # size for the next operation (grouping), provided that there are more rows per partition
    # than blocks.

    def _reduce_part(
        iter: _Iterable[_pd.DataFrame],
    ) -> _Iterable[_pd.DataFrame]:
        for d in iter:
            yield d.groupby("__block").agg(
                **{
                    "__min_score": (score_column_name, "min"),
                    "__max_score": (score_column_name, "max"),
                    "__num_targets": (
                        target_column_name,
                        lambda t: t.astype(int).sum(),
                    ),
                    "__num_decoys": (
                        target_column_name,
                        lambda t: (~t).astype(int).sum(),
                    ),
                }
            ).reset_index(drop=False)

    block_schema = "__block int, __min_score float, __max_score float, __num_targets int, __num_decoys int"

    downsampled = data.select(
        "__block",
        _fns.col("`" + score_column_name.replace("`", "``") + "`"),
        _fns.col("`" + target_column_name.replace("`", "``") + "`"),
    ).mapInPandas(_reduce_part, block_schema)

    assert "__block" in downsampled.columns, str(downsampled.columns)

    def _reduce_blocks(key, grp):
        return _pd.DataFrame(
            [
                {
                    "__block": key[0],
                    "__min_score": grp["__min_score"].min(),
                    "__max_score": grp["__max_score"].max(),
                    "__num_targets": grp["__num_targets"].sum(),
                    "__num_decoys": grp["__num_decoys"].sum(),
                }
            ]
        )

    blocks = downsampled.groupby("__block").applyInPandas(
        _reduce_blocks, schema=block_schema
    )

    assert "__block" in blocks.columns, str(blocks.columns)

    return blocks, data


def estimate_pep(tgts, decs, filter_fraction=None, decoy_ratio=None):
    """
    Estimate posterior error probabilities (PEP) from target/decoy counts within blocks.
    First, the proportion of decoys within each block is computed, then a filter is applied
    to produce a smoothed, monotonically-increasing result.

    Parameters
    ----------
    tgts : numpy.array
        the target counts for each block, ordered from best to worst score
    decs : numpy.array
        the decoy counts for each block, ordered from best to worst score
    filter_fraction : float
        the proportion of blocks to use as the smoothing filter's size

        Default: ``0.05``
    decoy_ratio : float (optional)
        The original ratio of targets to decoys, used as a scaling factor
        for the estimated PEP. When unset or ``None``, uses the total
        counts from ``tgts`` and ``decs`` to estimate the ratio.

    Returns
    -------
    A Numpy array containing the estimated posterior error probabilities for each block
    """
    if filter_fraction is None or filter_fraction <= 0:
        filter_fraction = 0.05

    peps_est = decs / (tgts + decs)

    if decoy_ratio is None:
        decoy_ratio = decs.sum() / tgts.sum()
        _logger.info(
            "Estimating PEP using automatic decoy weighting by ratio %.02f",
            decoy_ratio,
        )
    else:
        _logger.debug(
            "Will weight PEPs by user-specified ratio %.02f", decoy_ratio
        )

    peps_est = peps_est / decoy_ratio

    filter_size = max(2, min(len(tgts), int(len(tgts) * filter_fraction)))
    _logger.debug(
        "Using filter size %d for fraction %f", filter_size, filter_fraction
    )

    peps = np.maximum.accumulate(
        _uniform_filter1d(
            peps_est,
            size=filter_size,
            mode="nearest",
        )
    )
    peps = np.minimum(peps, 1.0)

    assert np.all(peps >= 0), "Some PEPs were negative (or NaN)!"
    assert np.all(peps <= 1.0), "Some PEPs were > 1.0 (or NaN)!"

    return peps
