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
        _fns.col(score_column).alias("__score"),
        dset.targets.alias("__target"),
    ).toPandas()

    if method == "tdc":
        qvalues = _tdc(
            data["__score"],
            data["__target"],
            desc=desc,
        )
    elif method == "mixmax":
        # TODO
        raise NotImplementedError("TODO")
    else:
        raise ValueError(f"Unsupported method {method}")

    _logger.debug("Got qvalues: %s", qvalues)

    # TODO
    raise NotImplementedError("TODO")
