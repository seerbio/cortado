import logging as _logging
from typing import (
    Literal as _Literal,
    Union as _Union,
)

from crema.qvalues import (
    tdc as _tdc,
)
from pyspark.sql import (
    Column as _Column,
    functions as _fns,
)

from wheely.mammoth.proteins import (
    ProteinDataset as _ProteinDataset,
    ProteinConfidenceDataset as _ProteinConfidenceDataset,
    ProteinConfidenceDataset,
)

_logger = _logging.getLogger(__name__)


def assign_protein_confidence(
    dset: _ProteinDataset,
    score_column: _Union[str, _Column],
    desc: bool = False,
    method: _Literal["tdc", "mixmax"] = "tdc",
) -> _ProteinConfidenceDataset:
    """
    Assigns confidence scores to a protein dataset.
    Uses `crema` as an optimized local _q_-value estimation implementation, under the assumption that the
    protein list will be short (at most tens or hundreds of thousands of rows).

    Parameters
    ----------
    dset: ProteinDataset
    score_column: str|pyspark.sql.Column
    desc: bool (optional)
        If lower scores are better
    method: str (optional)
        The approach to use for estimating _q_-values. One of "tdc" or "mixmax". Default: "tdc"
        Note: this method does NOT perform any competition between targets and decoys when "tdc" is used.
    Returns
    -------
    ProteinConfidenceDataset
    """

    data = dset.data.select(
        dset.proteins,
        _fns.col(score_column).alias("__score"),
        dset.targets.alias("__target"),
    ).toPandas()

    if method == "tdc":
        qvalues = _tdc(
            data["__score"],
            data["__target"],
            desc=not desc,  # weirdly, the sense of this is inverted in crema
        )
    elif method == "mixmax":
        # TODO
        raise NotImplementedError("TODO")
    else:
        raise ValueError(f"Unsupported method {method}")

    data["q-value"] = qvalues

    return ProteinConfidenceDataset(
        dset.data.join(
            dset.data.sparkSession.createDataFrame(
                data[[dset.protein_column, "q-value"]]
            ),
            on=dset.protein_column,
        ),
        protein_column=dset.protein_column,
        target_column=dset.target_column,
        score_columns=[
            "q-value",
            score_column,
            *(c for c in dset.score_columns if c != score_column),
        ],
        protein_delim=dset.protein_delim,
        qvalue_column="q-value",
        errprob_column=None,
        pi0=None,
    )
