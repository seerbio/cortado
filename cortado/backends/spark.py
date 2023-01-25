"""
`cortado.backends.mixmax`: Native PySpark implementation of MixMax, built for extreme
scale. This implementation will be slower than `crema` for small datasets, but should
be capable of scaling to large datasets, including PSM-level FDR at scale.
"""

import logging as _logging
from typing import Union as _Union

from pyspark.sql import Column as _Col
from pyspark.sql import DataFrame as _PsDataframe
from pyspark.sql import Window as _Window, WindowSpec as _WindowSpec
from pyspark.sql import functions as _fns

from wheely.mammoth import PsmDataset as _PsmDataset

from ..utils import fdr_to_qvalue as _fdr_to_qvalue

_logger = _logging.getLogger(__name__)

_mixmax = "mixmax"


def run_spark(dataset: _PsmDataset, score_column: str, desc=False, **kwargs):
    """
    Estimate FDR with a native Spark implementation.
    """
    method = kwargs.pop("method", _mixmax)

    assert (
        not kwargs.keys()
    ), f"Got unexpected keyword argument(s): {list(kwargs.keys())}"

    if method != _mixmax:
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "{_mixmax}" method is supported!'
        )

    return run_mixmax(dataset, score_column=score_column, desc=desc)


def run_mixmax(
    dataset: _PsmDataset, score_column: _Union[str, _Col], desc: bool = False
):
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.
    """
    pi0 = estimate_pi0(dataset, score_column, desc)

    if pi0 == 1.0:
        # Singular case: all targets are false, all FDRs/q-values are 1.0
        fdrs = dataset.data.withColumn("fdr", _fns.lit(1.0))
    else:
        fdrs = compute_mixmax_fdr(dataset, score_column, desc, pi0)

    qval_df: _PsDataframe = (
        _fdr_to_qvalue(fdrs, "fdr")
        .filter(_fns.col(dataset.target_column))
        .drop("fdr")
    )

    assert "q-value" in qval_df.columns

    return (
        pi0,
        qval_df.toPandas(),  # TODO: return native Spark
    )


def estimate_pi0(
    dataset: _PsmDataset, score_column: _Union[str, _Col], desc: bool = False
):
    """
    Estimate the value of pi0 for the provided dataset, using the given score and direction.
    """
    _logger.warning("TODO: estimate pi0! Using pi0=0.99 for now")
    return 0.99


def compute_mixmax_fdr(
    dataset: _PsmDataset,
    score_column: _Union[str, _Col],
    desc: bool,
    pi0: float,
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

    # Sort best to worst
    score_order: _Col = score_column if desc else score_column.desc()
    best_to_worst: _WindowSpec = _Window.orderBy(score_order, dataset.targets)

    # While the code follows the general approach from the pseudocode in Keich, Noble, et al (2015)
    # it must be adapted to run efficiently in a distributed computing environment. In particular,
    # because cumulative sums/counts require coordinating the entire dataset, we instead reduce the
    # data to appropriately-sized blocks and perform the MixMax calculation over those. In a final
    # step (not implemented) we can propagate fine-grained q-value estimates within each block.
    #
    # W == target score vector
    # Z == decoy score vector

    # Step 1: Compute histograms using window functions

    n_w: _Col = _fns.sum(dataset.targets.astype("int"))
    n_z: _Col = _fns.sum((~dataset.targets).astype("int"))

    le_z: _WindowSpec = best_to_worst.rowsBetween(
        _Window.currentRow, _Window.unboundedFollowing
    )
    ge_w: _WindowSpec = best_to_worst.rowsBetween(
        _Window.unboundedPreceding, _Window.currentRow
    )

    # n_w_le_z: for each row count the number of target scores (w) worse than or tying it
    n_w_le_z: _Col = n_w.over(le_z)

    # n_z_le_z: for each row count the number of decoy scores (z) worse than or tying it
    n_z_le_z: _Col = n_z.over(le_z)

    # n_z_ge_w: for each row count the number of decoy scores (z) that exceed or tie it
    n_z_ge_w: _Col = n_z.over(ge_w)

    # n_w_ge_w: for each row count the number of target scores (w) that exceed or tie it
    n_w_ge_w: _Col = n_w.over(ge_w)

    # Step 2: Use the histograms to compute key values underlying the calculation.
    # This takes some attention as it's not immediately clear how to vectorize the nested loops.
    # For now, apply to all rows, not only targets.

    est_pct_lt_z: _Col = (n_w_le_z - pi0 * n_z_le_z) / (pi1 * n_z_le_z)

    est_pct_lt_z_clip = _fns.when(
        est_pct_lt_z < _fns.lit(0), _fns.lit(0)
    ).otherwise(
        _fns.when(est_pct_lt_z > _fns.lit(1), _fns.lit(1)).otherwise(
            est_pct_lt_z
        )
    )

    est_pct_lt_z_clip_decoys = _fns.when(
        dataset.targets, _fns.lit(0)
    ).otherwise(est_pct_lt_z_clip)

    e1_cum: _Col = _fns.sum(est_pct_lt_z_clip_decoys * pi1).over(
        best_to_worst.rowsBetween(
            _Window.unboundedPreceding, _Window.currentRow
        )
    )

    # Step 3: Compute estimated FDR from the other values
    fdr: _Col = (pi0 * n_z_ge_w + e1_cum) / n_w_ge_w

    fdr_clip: _Col = _fns.when(fdr > 1.0, 1.0).otherwise(fdr)

    return dataset.data.select(
        "*",
        # n_w_le_z.alias("n_w_le_z"),
        # n_z_le_z.alias("n_z_le_z"),
        # n_z_ge_w.alias("n_z_ge_w"),
        # n_w_ge_w.alias("n_w_ge_w"),
        # est_pct_lt_z_clip_decoys.alias("p_hat"),
        # e1_cum.alias("E1"),
        fdr_clip.alias("fdr"),
    )
