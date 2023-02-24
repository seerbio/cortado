"""
`cortado.backends.mixmax`: Native PySpark implementation of MixMax, built for extreme
scale. This implementation will be slower than `crema` for small datasets, but should
be capable of scaling to large datasets, including PSM-level FDR at scale.
"""

import logging as _logging
from typing import Iterable as _Iterable, Union as _Union

import numpy as np
from numba import njit as _njit
import numpy as _np
import pandas as _pd
from pyspark.sql import Column as _Col
from pyspark.sql import DataFrame as _PsDataframe
from pyspark.sql import Window as _Window, WindowSpec as _WindowSpec
from pyspark.sql import functions as _fns

from pyspark.ml.feature import QuantileDiscretizer as _QuantileDiscretizer

from crema.qvalues import _fdr2qvalue

from wheely.mammoth import (
    PsmDataset as _PsmDataset,
    ConfidenceDataset as _ConfidenceDataset,
)

from ..utils import fdr_to_qvalue_unsorted as _fdr_to_qvalue

_logger = _logging.getLogger(__name__)

_mixmax = "mixmax"


def run_spark_blocking(
    dataset: _PsmDataset, score_column: str, desc=False, **kwargs
) -> _ConfidenceDataset:
    """
    Estimate FDR with a native Spark implementation.
    """
    method = kwargs.pop("method", _mixmax)

    if method != _mixmax:
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "{_mixmax}" method is supported!'
        )

    return _run_mixmax_spark_blocking(
        dataset, score_column=score_column, desc=desc, **kwargs
    )


def _run_mixmax_spark_blocking(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool = False,
    **kwargs,
) -> _ConfidenceDataset:
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.
    """
    pi0 = estimate_pi0(dataset, score_column, desc)

    if pi0 == 1.0:
        # Singular case: all targets are false, all FDRs/q-values are 1.0
        fdrs = dataset.data.withColumn("fdr", _fns.lit(1.0)).withColumn(
            "fdr_lwr", _fns.lit(1.0)
        )
    else:
        fdrs = compute_mixmax_fdr_spark_blocking(
            dataset, score_column, desc, pi0, **kwargs
        )

    # Compute convex hulls to convert (instant) FDR to q-value
    qval_df: _PsDataframe = fdr_bounds_to_qvalues(
        fdrs, score_column, dataset.target_column
    )

    assert "q-value" in qval_df.columns

    return _ConfidenceDataset(
        qval_df,
        pi0=pi0,
        qvalue_column="q-value",
        target_column=dataset.target_column,
        spectrum_columns=dataset.spectrum_columns,
        score_columns=dataset.score_columns,
        peptide_column=dataset.peptide_column,
        protein_column=dataset.protein_column,
        protein_delim=dataset.protein_delim,
    )


def run_spark_blocking_local(
    dataset: _PsmDataset, score_column: str, desc=False, **kwargs
) -> _ConfidenceDataset:
    """
    Estimate FDR using Spark to down-sample, then invoke an efficient driver-local implementation.
    """
    method = kwargs.pop("method", _mixmax)

    if method != _mixmax:
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "{_mixmax}" method is supported!'
        )

    return _run_mixmax_spark_blocking_local(
        dataset, score_column=score_column, desc=desc, **kwargs
    )


def _run_mixmax_spark_blocking_local(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool = False,
    **kwargs,
) -> _ConfidenceDataset:
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.
    """
    pi0 = estimate_pi0(dataset, score_column, desc)

    if pi0 == 1.0:
        # Singular case: all targets are false, all q-values are 1.0
        qval_df = dataset.data.withColumn("q-value", _fns.lit(1.0)).withColumn(
            "q-value_lwr", _fns.lit(1.0)
        )
    else:
        qval_df = compute_mixmax_spark_blocking_local(
            dataset, score_column, desc, pi0, **kwargs
        )

    assert "q-value" in qval_df.columns

    return _ConfidenceDataset(
        qval_df,
        pi0=pi0,
        qvalue_column="q-value",
        target_column=dataset.target_column,
        spectrum_columns=dataset.spectrum_columns,
        score_columns=dataset.score_columns,
        peptide_column=dataset.peptide_column,
        protein_column=dataset.protein_column,
        protein_delim=dataset.protein_delim,
    )


def fdr_bounds_to_qvalues(
    fdrs: _PsDataframe,
    score_column: _Union[str, _Col],
    target_column: _Union[str, _Col],
) -> _PsDataframe:
    if not isinstance(score_column, _Col):
        score_column = _fns.col(score_column)

    if not isinstance(target_column, _Col):
        target_column = _fns.col(target_column)

    return (
        fdrs.select(
            "*",
            _fdr_to_qvalue(
                _fns.col("fdr"),
                score_col=score_column,
                result_col="q-value",
            ),
            _fdr_to_qvalue(
                _fns.col("fdr_lwr"),
                score_col=score_column,
                result_col="q-value_lwr",
            ),
        )
        .filter(target_column)
        .drop("fdr", "fdr_lwr")
    )


def estimate_pi0(
    dataset: _PsmDataset, score_column: _Union[str, _Col], desc: bool = False
):
    """
    Estimate the value of pi0 for the provided dataset, using the given score and direction.
    """
    _logger.warning("TODO: estimate pi0! Using pi0=0.99 for now")
    return 0.99


def compute_mixmax_fdr_spark_blocking(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool,
    pi0: float,
    num_blocks: int = 100000,
):
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.

    Returns the dataset's underlying :py:class:`pyspark.sql.DataFrame` with an additional
    column `fdr` containing the raw ("instantaneous") FDR for each row; this must be converted
    to a _q_-value by the convex hull method; see `cortado.utils.fdr_to_qvalue`.
    """

    assert 0 <= pi0 < 1, f"pi_0 out of range: {pi0}"

    pi0 = _fns.lit(pi0)
    pi1 = _fns.lit(1.0) - pi0

    score_column = (
        score_column
        if isinstance(score_column, _Col)
        else _fns.col(score_column)
    )

    # Get the column name this way to support users passing
    # a pyspark.sql.Column containing the score.
    score_column_name = dataset.data.select(score_column).columns[0]

    # While the code follows the general approach from the pseudocode in Keich, Noble, et al (2015)
    # it must be adapted to run efficiently in a distributed computing environment. In particular,
    # because cumulative sums/counts require coordinating the entire dataset, we instead reduce the
    # data to appropriately-sized blocks and perform the MixMax calculation over those. In a final
    # step (not implemented) we can propagate fine-grained q-value estimates within each block.
    #
    # W == target score vector
    # Z == decoy score vector

    # Step 0: Fit a quantizer to give us defined blocks

    blocks, data = apply_spark_blocking(
        dataset.data, num_blocks, score_column_name, dataset.target_column
    )

    # Step 1: Compute histograms over blocks using window functions

    # Sort best to worst
    block_score_col = _fns.col("__max_score")
    block_score_order: _Col = (
        block_score_col if desc else block_score_col.desc()
    )
    best_to_worst: _WindowSpec = _Window.orderBy(block_score_order)

    n_w: _Col = _fns.sum(blocks.__num_targets)
    n_z: _Col = _fns.sum(blocks.__num_decoys)

    # Only sum over preceding or following blocks; we will handle the contribution
    # of the targets/decoys grouped within each row ourselves.
    lt: _WindowSpec = best_to_worst.rowsBetween(1, _Window.unboundedFollowing)
    gt: _WindowSpec = best_to_worst.rowsBetween(_Window.unboundedPreceding, -1)

    # n_w_lt: for each block count the number of targets (w) strictly worse than it
    n_w_lt: _Col = _fns.coalesce(n_w.over(lt), _fns.lit(0))

    # n_z_lt: for each block count the number of decoys (z) strictly worse than it
    n_z_lt: _Col = _fns.coalesce(n_z.over(lt), _fns.lit(0))

    # n_z_gt: for each block count the number of decoys (z) strictly better than it
    n_z_gt: _Col = _fns.coalesce(n_z.over(gt), _fns.lit(0))

    # n_w_gt: for each block count the number of targets (w) strictly better than it
    n_w_gt: _Col = _fns.coalesce(n_w.over(gt), _fns.lit(0))

    # Step 2: Use the histograms to compute key values underlying the calculation.
    # We only calculate these values once per block, so we need to estimate the result of
    # visiting multiple decoys, then multiple targets. It's critical here to pay attention
    # to boundary conditions and off-by-one errors, as these could affect the error bounds
    # of this rough estimate.

    # Conservatively, assume that all the decoys in the block have the best score, and all
    # the targets have the worst score.

    n_w_le_z: _Col = n_w_lt + _fns.col("__num_targets")
    n_z_le_z: _Col = n_z_lt + _fns.col("__num_decoys")

    n_w_ge_w: _Col = n_w_gt + _fns.col("__num_targets")
    n_z_ge_w: _Col = n_z_gt + _fns.col("__num_decoys")

    est_pct_lt_z: _Col = (n_w_le_z - pi0 * n_z_le_z) / (pi1 * n_z_le_z)

    est_pct_lt_z_clip = _fns.when(
        est_pct_lt_z < _fns.lit(0), _fns.lit(0)
    ).otherwise(
        _fns.when(est_pct_lt_z > _fns.lit(1), _fns.lit(1)).otherwise(
            est_pct_lt_z
        )
    )

    # This is the total p_hat value for num_decoys decoy rows
    sigma_p_hat = _fns.col("__num_decoys") * est_pct_lt_z_clip

    e1_cum: _Col = _fns.sum(sigma_p_hat * pi1).over(
        best_to_worst.rowsBetween(
            _Window.unboundedPreceding, _Window.currentRow
        )
    )

    # Step 3: Compute estimated FDR from the other values
    fdr: _Col = (pi0 * n_z_ge_w + e1_cum) / n_w_ge_w

    fdr_clip: _Col = _fns.when(fdr > 1.0, 1.0).otherwise(fdr)

    # Alternatively, assume that all the targets in the block have the best score, and all
    # the decoys have the worst score.

    alt_n_w_le_z: _Col = n_w_lt
    alt_n_z_le_z: _Col = n_z_lt + _fns.col("__num_decoys")

    alt_n_w_ge_w: _Col = n_w_gt + _fns.col("__num_targets")
    alt_n_z_ge_w: _Col = n_z_gt

    alt_est_pct_lt_z: _Col = (alt_n_w_le_z - pi0 * alt_n_z_le_z) / (
        pi1 * alt_n_z_le_z
    )

    alt_est_pct_lt_z_clip = _fns.when(
        alt_est_pct_lt_z < _fns.lit(0), _fns.lit(0)
    ).otherwise(
        _fns.when(alt_est_pct_lt_z > _fns.lit(1), _fns.lit(1)).otherwise(
            alt_est_pct_lt_z
        )
    )

    # This is the total p_hat value for num_decoys decoy rows
    alt_sigma_p_hat = _fns.col("__num_decoys") * alt_est_pct_lt_z_clip

    # Important, this must LAG by one row, as the p_hat contribution
    # of this block's decoys doesn't come until the next block (under
    # this alternate, liberal assumption)
    alt_e1_cum: _Col = _fns.sum(alt_sigma_p_hat * pi1).over(
        best_to_worst.rowsBetween(_Window.unboundedPreceding, -1)
    )

    # Step 3: Compute estimated FDR from the other values
    alt_fdr: _Col = (
        pi0 * alt_n_z_ge_w + _fns.coalesce(alt_e1_cum, _fns.lit(0))
    ) / alt_n_w_ge_w

    alt_fdr_clip: _Col = _fns.when(alt_fdr > 1.0, 1.0).otherwise(alt_fdr)

    block_fdr_data = blocks.select(
        "__block",
        # n_w_lt.alias("n_w_lt"),
        # n_z_lt.alias("n_z_lt"),
        # n_w_gt.alias("n_w_gt"),
        # n_z_gt.alias("n_z_gt"),
        # n_w_le_z.alias("n_w_le_z"),
        # n_z_le_z.alias("n_z_le_z"),
        # n_w_ge_w.alias("n_w_ge_w"),
        # n_z_ge_w.alias("n_z_ge_w"),
        # sigma_p_hat.alias("sigma_p_hat"),
        # e1_cum.alias("E1"),
        fdr_clip.alias("fdr"),
        # alt_e1_cum.alias("E1_lwr"),
        alt_fdr_clip.alias("fdr_lwr"),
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


def compute_mixmax_spark_blocking_local(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool,
    pi0: float,
    num_blocks: int = 100000,
):
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.

    Returns the dataset's underlying :py:class:`pyspark.sql.DataFrame` with an additional
    column `fdr` containing the raw ("instantaneous") FDR for each row; this must be converted
    to a _q_-value by the convex hull method; see `cortado.utils.fdr_to_qvalue`.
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
        dataset.data, num_blocks, score_column_name, dataset.target_column
    )

    # ... and collect all the blocks locally onto the driver
    pd_blocks = spark_blocks.toPandas()

    # Sort best to worst
    pd_blocks.sort_values("__max_score", ascending=desc, inplace=True)

    @_njit
    def calculate_mixmax_qval_blocked(score, tgts, decs):
        # Step 1: Compute histograms over blocks
        # assert len(score) == len(tgts) == len(decs)

        n_w = _np.sum(tgts)
        n_z = _np.sum(decs)

        n_w_lt = _np.zeros(len(decs))  # histogram for N_{w<=z}
        n_z_lt = _np.zeros(len(decs))  # histogram for N_{z<=z}

        n_w_lt[0] = n_w
        n_z_lt[0] = n_z

        for j in range(0, len(decs) - 1):
            # We can linearly compute this because all blocks are assumed to
            # have distinct scores; in the general impl you have to account
            # for ties by (possibly) looking ahead.
            n_w_lt[j] -= tgts[j]
            n_w_lt[j + 1] = n_w_lt[j]

            n_z_lt[j] -= decs[j]
            n_z_lt[j + 1] = n_z_lt[j]

        # Step 2: Use the histograms to compute key values underlying the calculation.
        # We only calculate these values once per block, so we need to estimate the result of
        # visiting multiple decoys, then multiple targets. It's critical here to pay attention
        # to boundary conditions and off-by-one errors, as these could affect the error bounds
        # of this rough estimate.

        # Alternatively, assume that all the targets in the block have the best score, and all
        # the decoys have the worst score.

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

            # Total less than or equal to this block
            n_w_le = n_w_lt[i] + n_w
            n_z_le = n_z_lt[i] + n_z

            if n_z_le > 0:
                est_pct_lt_z = (n_w_le - pi0 * n_z_le) / (pi1 * n_z_le)
                sigma_p_hat = n_z * min(1.0, max(0.0, est_pct_lt_z))
            else:
                sigma_p_hat = 0.0

            e1_cum += sigma_p_hat * pi1

            n_w_ge_w += n_w
            n_z_ge_w += n_z

            if n_w_ge_w > 0:
                fdr[i] = min(1.0, (pi0 * n_z_ge_w + e1_cum) / n_w_ge_w)
            else:
                fdr[i] = 1.0

            # n_w_le_z: _Col = n_w_lt + _fns.col("__num_targets")
            # n_z_le_z: _Col = n_z_lt + _fns.col("__num_decoys")
            #
            # n_w_ge_w: _Col = n_w_gt + _fns.col("__num_targets")
            # n_z_ge_w: _Col = n_z_gt + _fns.col("__num_decoys")
            #
            # est_pct_lt_z: _Col = (n_w_le_z - pi0 * n_z_le_z) / (pi1 * n_z_le_z)
            #
            # est_pct_lt_z_clip = _fns.when(
            #     est_pct_lt_z < _fns.lit(0), _fns.lit(0)
            # ).otherwise(
            #     _fns.when(est_pct_lt_z > _fns.lit(1), _fns.lit(1)).otherwise(
            #         est_pct_lt_z
            #     )
            # )
            #
            # # This is the total p_hat value for num_decoys decoy rows
            # sigma_p_hat = _fns.col("__num_decoys") * est_pct_lt_z_clip
            #
            # e1_cum: _Col = _fns.sum(sigma_p_hat * pi1).over(
            #     best_to_worst.rowsBetween(
            #         _Window.unboundedPreceding, _Window.currentRow
            #     )
            # )
            #
            # # Step 3: Compute estimated FDR from the other values
            # fdr: _Col = (pi0 * n_z_ge_w + e1_cum) / n_w_ge_w
            #
            # fdr_clip: _Col = _fns.when(fdr > 1.0, 1.0).otherwise(fdr)

            # Alternatively, assume that all the targets in the block have the best score, and all
            # the decoys have the worst score.

            # alt_n_w_le_z: _Col = n_w_lt
            # alt_n_z_le_z: _Col = n_z_lt + _fns.col("__num_decoys")
            #
            # alt_n_w_ge_w: _Col = n_w_gt + _fns.col("__num_targets")
            # alt_n_z_ge_w: _Col = n_z_gt
            #
            # alt_est_pct_lt_z: _Col = (alt_n_w_le_z - pi0 * alt_n_z_le_z) / (
            #     pi1 * alt_n_z_le_z
            # )
            #
            # alt_est_pct_lt_z_clip = _fns.when(
            #     alt_est_pct_lt_z < _fns.lit(0), _fns.lit(0)
            # ).otherwise(
            #     _fns.when(alt_est_pct_lt_z > _fns.lit(1), _fns.lit(1)).otherwise(
            #         alt_est_pct_lt_z
            #     )
            # )
            #
            # # This is the total p_hat value for num_decoys decoy rows
            # alt_sigma_p_hat = _fns.col("__num_decoys") * alt_est_pct_lt_z_clip
            #
            # # Important, this must LAG by one row, as the p_hat contribution
            # # of this block's decoys doesn't come until the next block (under
            # # this alternate, liberal assumption)
            # alt_e1_cum: _Col = _fns.sum(alt_sigma_p_hat * pi1).over(
            #     best_to_worst.rowsBetween(_Window.unboundedPreceding, -1)
            # )
            #
            # # Step 3: Compute estimated FDR from the other values
            # alt_fdr: _Col = (
            #                     pi0 * alt_n_z_ge_w + _fns.coalesce(alt_e1_cum, _fns.lit(0))
            #                 ) / alt_n_w_ge_w
            #
            # alt_fdr_clip: _Col = _fns.when(alt_fdr > 1.0, 1.0).otherwise(alt_fdr)

        # This method requires worst-to-best sorting
        qval = _fdr2qvalue(score[::-1], fdr[::-1])[::-1]
        qval_lwr = _fdr2qvalue(score[::-1], alt_fdr[::-1])[::-1]

        return qval, qval_lwr

    qvals = calculate_mixmax_qval_blocked(
        *[
            pd_blocks[c].to_numpy()
            for c in ["__max_score", "__num_targets", "__num_decoys"]
        ]
    )

    pd_blocks = pd_blocks.assign(
        **dict(zip(["q-value", "q-value_lwr"], qvals))
    )

    block_fdr_data = dataset.data.sparkSession.createDataFrame(
        pd_blocks[
            [
                "__block",
                "q-value",
                "q-value_lwr",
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
    df, num_blocks, score_column_name, target_column_name
):
    """
    Down-sample the given :py:class:`pyspark.sql.DataFrame` to "blocks" with
    a range of scores and counts of targets/decoys. This is suitable for more
    efficient computation of cumulative sums.

    Parameters
    ----------
    df
        The :py:class:`pyspark.sql.DataFrame` which will be reduced
    num_blocks
        The (approximate) number of blocks that will be created
    score_column_name
        The column with score values
    target_column_name
        The column with the boolean target/decoy flag (True == target)

    Returns
    -------
    blocks
        The down-sampled dataframe with one row per block
    data
        The original input data, with an added column indicating the block each row belongs to
    """
    assert num_blocks and num_blocks > 1, f"Invalid {num_blocks=}"

    disc = _QuantileDiscretizer(
        numBuckets=num_blocks,
        inputCol=score_column_name,
        outputCol=f"__block",
    ).fit(df)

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
                    "__min_score": (score_column_name, _np.min),
                    "__max_score": (score_column_name, _np.max),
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

    downsampled = data.mapInPandas(_reduce_part, block_schema)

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
