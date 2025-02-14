"""
`cortado.utils`: shared utility implementations

Note that the current FDR-to-q-value implementations use pure
Spark SQL window functions which may be extremely slow!!
These are maintained as (tested) reference implementations
that should be scalable, if inefficient.
"""

import logging as _logging
from typing import (
    Literal as _Literal,
    Optional as _Optional,
    Union as _Union,
)

from numba import njit as _njit
import numpy as _np
from pyspark.sql import DataFrame as _PsDF, Column as _Col
from pyspark.sql import Column as _PsCol
from pyspark.sql import Window as _PsWindow
import pyspark.sql.functions as _fns

from wheely.mammoth import PsmDataset as _PsmDataset

_logger = _logging.getLogger(__name__)

__all__ = ["sample", "estimate_pi0", "reduce_to_level"]


def sample(
    dataset: _PsmDataset,
    subset_size: _Optional[int],
    seed: _Optional[int] = None,
):
    """
    Return a dataset that's sub-sampled to the given size.
    If `subset_size` is zero or `None` the entire dataset will be
    returned.
    """
    subset_size = subset_size or 0

    size = dataset.data.count()
    frac = subset_size / size

    # Check for in-bounds, both in fraction and absolute size.
    # Using 2 as the size min is very liberal, but we need at least
    # one target and one decoy, what mokapot does from there is on it.
    if not 0 < frac < 1 or int(frac * size) <= 2:
        _logger.info(
            f"Using full list instead of subset ({subset_size=} {size=} {frac=:0.03f})"
        )
        return dataset

    return dataset.with_data(
        dataset.data.sampleBy(
            dataset.targets.astype("boolean"),
            {label: frac for label in (True, False)},
            seed=seed,
        )
    )


def estimate_pi0(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool = False,
    subset_size: int = 100_000,
    seed=None,
):
    """
    Estimate the value of ``pi0`` for the provided dataset, using the given score and direction.

    Parameters
    ----------
    dataset : PsmDataset
        The dataset over which to estimate *q*-values
    score_column : str | pyspark.sql.Column
        The column to use for ranking PSMs and estimating *q*-values
    desc: boolean, optional
        True if lower score values should be considered better.

        Default: ``False``
    subset_size : int, optional
        The (approximate) number of PSMs to sample for ``pi0`` estimation
    seed: int, optional
        A seed to use when sampling the dataset. Note that in some cases
        Spark sampling is not deterministic, even with the same seed.
    """

    subset = sample(dataset, subset_size, seed=seed)

    _logger.info(
        "Estimating pi0 from %d PSMs (subset_size=%d)",
        subset.data.count(),
        subset_size,
    )

    data = subset.data.select(score_column, subset.targets).toPandas()

    # We must sort best-to-worst; use sample() to shuffle input first (in case we're not working
    # on a subset).
    data = data.sample(frac=1, replace=False, random_state=seed).sort_values(
        score_column, ascending=desc, ignore_index=True
    )

    score = data[score_column]
    target = data[dataset.target_column]

    n_decoys = 1
    pos_same = 0
    neg_same = 0
    pval_list = []
    cur_score = None
    for score, target in zip(score, target):
        if target:
            pos_same += 1
        else:
            neg_same += 1

        # TODO Unclear if need if statement. This appears in Percolator code
        # however, adding it makes Crema and Percolator pValList different length
        # if curScore != score:
        for ix in range(0, pos_same):
            pval_list.append(n_decoys + (neg_same * (ix + 1)) / (pos_same + 1))

        n_decoys += neg_same
        neg_same = 0
        pos_same = 0
        cur_score = score
    pval_list = _np.array(pval_list) / n_decoys

    pi0 = _estimate_pi0(pval_list, seed=seed)

    _logger.info("Estimated pi0=%f", pi0)

    return pi0


@_njit
def _estimate_pi0(pval_list, seed=None):
    """
    Code adapted from `crema.qvalues` used under Apache 2 license:
    https://github.com/Noble-Lab/crema/blob/811b26f2cb0ebb5a8f4228a1022046fd1ca94b42/LICENSE
    """
    if seed is not None:
        _np.random.seed(seed)

    num_lambda = 100
    max_lambda = 0.5
    num_boot = 100

    n_pval = pval_list.size
    lambda_list = []
    pi0s_list = []
    for idx in range(0, num_lambda):
        cur_lambda = ((idx + 1) / num_lambda) * max_lambda

        # Find the index of the first element in pval_list
        # that is > lambda.
        start = _np.searchsorted(pval_list, cur_lambda)
        W1 = n_pval - start
        pi0 = W1 / n_pval / (1.0 - cur_lambda)

        if pi0 > 0.0:
            lambda_list.append(cur_lambda)
            pi0s_list.append(pi0)

    # LOGGER.debug("%s", lambda_list)
    # LOGGER.debug("%s", pi0s_list)

    assert len(pi0s_list) != 0, (
        "Error in the input data: "
        "too good separation between target and decoy PSMs."
    )

    minPi0 = min(pi0s_list)

    mse_list = _np.zeros(len(pi0s_list))
    max_size = 1000

    # Examine which lambda level that is most stable under bootstrap
    for i in range(0, num_boot):
        # Create an array of bootstrapped p-values, and sort in ascending order.
        num_draw = min(n_pval, max_size)
        pBoot_list = _np.random.choice(pval_list, size=num_draw, replace=True)
        pBoot_list.sort()

        for idx in range(0, len(lambda_list)):
            start = _np.searchsorted(pBoot_list, lambda_list[idx])
            W1 = num_draw - start
            pi0Boot = W1 / num_draw / (1.0 - lambda_list[idx])

            # Estimated mean-squared error
            mse_list[idx] += (pi0Boot - minPi0) * (pi0Boot - minPi0)

    # Which index did the iterator go?
    minIdx = _np.argmin(mse_list)

    # _logger.debug(
    #     f"Estimated pi0=%f at lambda=%f (MSE=%f)",
    #     pi0s_list[minIdx],
    #     lambda_list[minIdx],
    #     mse_list[minIdx],
    # )

    pi0 = max(min(pi0s_list[minIdx], 1.0), 0.0)
    return pi0


def select_fdr_from_qvalue_sorted(
    dataframe: _PsDF, fdr_col: _Union[str, _PsCol], result_col="q-value"
):
    """
    Given a :py:class:`pyspark.sql.DataFrame` and a column of estimated
    "instant"  FDRs, return a dataframe containing a column with the
    corresponding _q_-values, named according to `result_col`. The dataframe
    MUST be sorted from best to worst.
    """

    if not isinstance(fdr_col, _PsCol):
        fdr_col = _fns.col(fdr_col)

    return dataframe.select(
        "*",
        fdr_to_qvalue_sorted(fdr_col, result_col=result_col),
    )


def fdr_to_qvalue_sorted(fdr_col: _PsCol, result_col="q-value") -> _PsCol:
    """
    Given a :py:class:`pyspark.sql.Column`, of estimated "instant" FDRs,
    return a column with the corresponding _q_-values, named according to
    `result_col`. The input column MUST be sorted from best to worst.
    """
    return (
        _fns.min(fdr_col)
        .over(
            _PsWindow.rowsBetween(
                _PsWindow.currentRow, _PsWindow.unboundedFollowing
            )
        )
        .alias(result_col)
    )


def select_fdr_from_qvalue_unsorted(
    dataframe: _PsDF,
    fdr_col: _Union[str, _PsCol],
    score_col: _Union[str, _PsCol],
    result_col="q-value",
):
    """
    Given a :py:class:`pyspark.sql.DataFrame` and a column of estimated
    "instant" FDRs, return a dataframe containing a column with the
    corresponding _q_-values, named according to `result_col`. The necessary
    sorting will be computed in a window function, assuming `score_col`
    is increasing (for descending scores, pass `score_col=score.desc()`) but
    will NOT be applied to the returned dataframe (though the resulting execution
    plan may result in sorted results). NOTE: this sorting may result in
    significant performance degradation, depending on the layout of the frame.
    """

    if not isinstance(fdr_col, _PsCol):
        fdr_col = _fns.col(fdr_col)

    if not isinstance(score_col, _PsCol):
        score_col = _fns.col(score_col)

    return dataframe.select(
        "*",
        fdr_to_qvalue_unsorted(
            fdr_col, score_col=score_col, result_col=result_col
        ),
    )


def fdr_to_qvalue_unsorted(
    fdr_col: _PsCol, score_col: _PsCol, result_col="q-value"
) -> _PsCol:
    """
    Given a :py:class:`pyspark.sql.Column`, return a column with the
    corresponding _q_-values, named according to `result_col`. The necessary
    sorting will be computed in a window function, assuming `score_col`
    is increasing (for descending scores, pass `score_col=score.desc`).
    NOTE: this sorting may result in significant performance degradation,
    depending on the layout of the column's underlying dataframe.
    """
    return (
        _fns.min(fdr_col)
        .over(
            _PsWindow.orderBy(score_col.desc()).rowsBetween(  # best to worst
                _PsWindow.currentRow, _PsWindow.unboundedFollowing
            )
        )
        .alias(result_col)
    )


def reduce_to_level(
    dset: _PsmDataset,
    level: _Literal["peptide-only", "precursor-only"],  # noqa: F821
    score_column: _Union[str, _PsCol],
    desc: bool = False,
) -> _PsmDataset:
    """
    Reduce the given dataset to a higher level by taking the best PSM for each peptide or precursor.

    Parameters
    ----------
    dset : PsmDataset
        Dataset
    level : str
        One of ``{"peptide-only", "precursor-only"}``
    score_column : str | pyspark.sql.Column
        The name of the column giving scores
    desc : bool
        True if lower scores are better

    Returns
    -------
    out : PsmDataset
        A dataset with one row per peptide or precursor
    """

    # Compute best scoring PSM for each peptide

    if level == "peptide-only":
        group_by = [dset.peptides]
    elif level == "precursor-only":
        if hasattr(dset, "charges") and dset.charges is not None:
            charges = dset.charges
        elif hasattr(dset, "charge_column") and dset.charge_column:
            charges = _fns.col(dset.charge_column)
        else:
            raise ValueError(
                f"Can't apply precursor-only FDR! Dataset does not have a charge_column!"
            )

        group_by = [dset.peptides, charges]
    else:
        raise NotImplementedError(
            f'Unsupported level: {level}. Only "peptide-only" and "precursor-only" are supported!'
        )

    if isinstance(score_column, _PsCol):
        scores = score_column
    else:
        scores = _fns.col(score_column)

    window = (
        _PsWindow.partitionBy(*group_by)
        # best first; we will take rank 1
        .orderBy(scores if desc else scores.desc())
    )

    return dset.with_data(
        dset.data.select(
            "*",
            # Note: we use row_number() instead of rank() to (arbitrarily) resolve ties
            _fns.row_number().over(window).alias("rank"),
        )
        .filter(_fns.col("rank") == 1)
        .drop("rank"),
    )
