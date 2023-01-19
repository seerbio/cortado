"""
`cortado.backends.mixmax`: Native PySpark implementation of MixMax, built for extreme
scale. This implementation will be slower than `crema` for small datasets, but should
be capable of scaling to large datasets, including PSM-level FDR at scale.
"""

import logging as _logging

import pandas as _pd

from pyspark.sql import Column as _PsCol
from pyspark.sql import Window as _PsWindow
from pyspark.sql import functions as _fns

from wheely.mammoth import PsmDataset as _PsmDataset

from ..utils import fdr_to_qvalue as _fdr_to_qvalue

_logger = _logging.getLogger(__name__)


def run_mixmax(dataset: _PsmDataset, score_column: str, desc: bool = False):
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.
    """
    pi0 = estimate_pi0(dataset, score_column, desc)

    fdrs = compute_mixmax_fdr(dataset, score_column, desc, pi0)

    return (
        pi0,
        _fdr_to_qvalue(fdrs, "fdr").drop("fdr"),
    )


def estimate_pi0(dataset: _PsmDataset, score_column: str, desc: bool = False):
    """
    Estimate the value of pi0 for the provided dataset, using the given score and direction.
    """
    _logger.warning("TODO: estimate pi0! Using pi0=1.0 for now")
    return 1.0


def compute_mixmax_fdr(
    dataset: _PsmDataset, score_column: str, desc: bool, pi0: float
):
    """
    Run MixMax to estimate _q_-values for the provided dataset, using the given score and
    direction.

    Returns the dataset's underlying :py:class:`pyspark.sql.DataFrame` with an additional
    column `fdr` containing the raw ("instantaneous") FDR for each row; this must be converted
    to a _q_-value by the convex hull method; see `cortado.utils.fdr_to_qvalue`.
    """

    # For now, we begin by following the pseudocode laid out in Keich, Noble, et al (2015)
    # even though this implementation may not be optimized for distributed computing.
    # However, we do attempt to use efficient vectorized representations and the PySpark SQL
    # API instead of the looping approach presented in the publication.
    #
    # W == target score vector
    # Z == decoy score vector

    # Step 1: Compute histograms using window functions

    # N_w_le_z: for each row count the number of target scores (w) worse than or tying it
    N_w_le_z: _PsCol = (
        _fns.sum(dataset.targets.astype("int"))
        .over(
            # Sort best to worst
            _PsWindow.orderBy(
                _fns.col(score_column)
                if desc
                else _fns.col(score_column).desc()
            ).rowsBetween(_PsWindow.currentRow, _PsWindow.unboundedFollowing)
        )
        .alias("N_w_le_z")
    )

    # N_z_le_z: for each row count the number of decoy scores (z) worse than or tying it
    N_z_le_z: _PsCol = (
        _fns.sum((~dataset.targets).astype("int"))
        .over(
            # Sort best to worst
            _PsWindow.orderBy(
                _fns.col(score_column)
                if desc
                else _fns.col(score_column).desc()
            ).rowsBetween(_PsWindow.currentRow, _PsWindow.unboundedFollowing)
        )
        .alias("N_z_le_z")
    )

    # N_z_ge_w: for each row count the number of decoy scores (z) that exceed or tie it
    N_z_ge_w: _PsCol = (
        _fns.sum((~dataset.targets).astype("int"))
        .over(
            # Sort best to worst
            _PsWindow.orderBy(
                _fns.col(score_column)
                if desc
                else _fns.col(score_column).desc()
            ).rowsBetween(_PsWindow.unboundedPreceding, _PsWindow.currentRow)
        )
        .alias("N_z_ge_w")
    )

    # N_w_ge_w: for each row count the number of target scores (w) that exceed or tie it
    N_w_ge_w: _PsCol = (
        _fns.sum(dataset.targets.astype("int"))
        .over(
            # Sort best to worst
            _PsWindow.orderBy(
                _fns.col(score_column)
                if desc
                else _fns.col(score_column).desc()
            ).rowsBetween(_PsWindow.unboundedPreceding, _PsWindow.currentRow)
        )
        .alias("N_w_ge_w")
    )

    # DEBUG: print data
    with _pd.option_context("display.max_columns", None):
        msg = str(
            dataset.data.select(
                [
                    # *dataset.spectra,
                    # dataset.peptides,
                    *dataset.scores,
                    dataset.targets,
                    N_w_le_z,
                    N_z_le_z,
                    N_z_ge_w,
                    N_w_ge_w,
                ]
            ).toPandas()
        )
        _logger.debug(msg)

    raise NotImplementedError("TODO")  # TODO
