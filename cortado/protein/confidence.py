from typing import (
    Literal as _Literal,
    Union as _Union,
)

from pyspark.sql import (
    Column as _Column,
)

from wheely.mammoth.proteins import (
    ProteinDataset as _ProteinDataset,
    ProteinConfidenceDataset as _ProteinConfidenceDataset,
)


def assign_protein_confidence(
    dset: _ProteinDataset,
    score_column: _Union[str, _Column],
    desc: bool = False,
    method: _Literal["tdc", "mixmax"] = "tdc",
) -> _ProteinConfidenceDataset:
    """
    Assigns confidence scores to a protein dataset.

    Parameters
    ----------
    dset: ProteinDataset
    score_column: str|pyspark.sql.Column
    desc: bool (optional)
        If lower scores are better
    method: str (optional)
        The approach to use for estimating _q_-values. Default: "tdc"
        Note: this method does NOT perform any competition between targets and decoys when "tdc" is used.
    Returns
    -------
    ProteinConfidenceDataset
    """
    raise NotImplementedError("TODO")
