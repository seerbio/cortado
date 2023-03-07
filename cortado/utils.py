"""
`cortado.utils`: shared utility implementations

Note that the current FDR-to-q-value implementations use pure
Spark SQL window functions which may be extremely slow!!
These are maintained as (tested) reference implementations
that should be scalable, if inefficient.
"""

import logging as _logging
from typing import Union as _Union

from pyspark.sql import DataFrame as _PsDF, Column as _Col
from pyspark.sql import Column as _PsCol
from pyspark.sql import Window as _PsWindow
import pyspark.sql.functions as _fns

from wheely.mammoth import PsmDataset as _PsmDataset

_logger = _logging.getLogger(__name__)


def estimate_pi0(
    dataset: _PsmDataset, score_column: _Union[str, _Col], desc: bool = False
):
    """
    Estimate the value of pi0 for the provided dataset, using the given score and direction.
    """
    _logger.warning("TODO: estimate pi0! Using pi0=0.99 for now")
    return 0.99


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
