"""
`cortado.utils`: shared utility implementations
"""

from typing import Union as _Union

from pyspark.sql import DataFrame as _PsDF
from pyspark.sql import Column as _PsCol
from pyspark.sql import Window as _PsWindow
import pyspark.sql.functions as _fns


def fdr_to_qvalue(
    dataframe: _PsDF, fdr_col: _Union[str, _PsCol], result_col="q-value"
):
    """
    Given a :py:class:`pyspark.sql.DataFrame` and a column of estimated
    FDRs, return a dataframe containing a column with the corresponding
    _q_-value, named according to `result_col`. The dataframe MUST be
    sorted from best to worst.
    """

    if not isinstance(fdr_col, _PsCol):
        fdr_col = _fns.col(fdr_col)

    return dataframe.select(
        "*",
        _fns.min(fdr_col)
        .over(
            _PsWindow.rowsBetween(
                _PsWindow.currentRow, _PsWindow.unboundedFollowing
            )
        )
        .alias(result_col),
    )
