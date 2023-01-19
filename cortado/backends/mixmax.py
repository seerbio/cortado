"""
`cortado.backends.mixmax`: Native PySpark implementation of MixMax, built for extreme
scale. This implementation will be slower than `crema` for small datasets, but should
be capable of scaling to large datasets, including PSM-level FDR at scale.
"""

import logging as _logging

from wheely.mammoth import PsmDataset as _PsmDataset

from ..utils import fdr_to_qvalue as _fdr_to_qvalue

_logger = _logging.getLogger(__name__)


def compute_mixmax(dataset, score_column, desc, pi0):
    pass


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
    raise NotImplementedError("TODO")  # TODO
