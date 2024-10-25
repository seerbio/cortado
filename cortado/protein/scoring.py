"""
`cortado.proteins.confidence` -- methods for protein scoring
"""

from typing import (
    Literal as _Literal,
    Union as _Union,
)

from pyspark.sql import (
    Column as _Column,
)

from wheely.mammoth import PsmDataset as _PsmDataset
from wheely.mammoth.proteins import ProteinDataset as _ProteinDataset


def score_proteins(
    dset: _PsmDataset,
    rollup_level: _Literal["peptide", "precursor"],
    score_column: _Union[str, _Column],
) -> _ProteinDataset:
    """
    Assign scores to proteins using the provided dataset of PSMs.

    Parameters
    ----------
    dset : PsmDataset
    rollup_level:
        Before aggregating protein scores, take the best-scoring PSM for each
        peptide or precursor, as specified.
    score_column: str|pyspark.sql.Column
        The column used to sort PSMs. Default: `dset.qvalue_column`

    Returns
    -------
    out: _ProteinDataset
    """
    raise NotImplementedError("TODO")
