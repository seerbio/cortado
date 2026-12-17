"""
`cortado.proteins.confidence` -- methods for protein confidence estimation
"""

import logging as _logging
from typing import (
    Literal as _Literal,
    Union as _Union,
)

from crema.qvalues import (
    mixmax as _mixmax,
    tdc as _tdc,
)
from pyspark.sql import (
    Column as _Column,
    functions as _fns,
    types as _types,
)

from wheely.mammoth.proteins import (
    ProteinDataset as _ProteinDataset,
    ProteinConfidenceDataset as _ProteinConfidenceDataset,
    ProteinConfidenceDataset,
)
from wheely.mammoth.semantics import (
    PROTEIN_GROUP_QVALUE as _PROTEIN_GROUP_QVALUE,
)

_logger = _logging.getLogger(__name__)


def assign_protein_confidence(
    dset: _ProteinDataset,
    score_column: _Union[str, _Column],
    desc: bool = False,
    method: _Literal["tdc", "mixmax"] = "tdc",  # noqa: F821
) -> _ProteinConfidenceDataset:
    """
    Assigns confidence scores to a protein dataset

    Uses ``crema`` as an optimized local *q*-value estimation implementation, under the assumption that the
    protein list will be short (at most tens or hundreds of thousands of rows).

    Parameters
    ----------
    dset : ProteinDataset
        Dataset to assign confidence scores to.
    score_column : str | pyspark.sql.Column
        The column containing protein scores.
    desc : bool (optional)
        If lower scores are better
    method : str (optional)
        The approach to use for estimating *q*-values. One of ``{"tdc", "mixmax"}``.

        Default: ``"tdc"``

        Note: this method does NOT perform any competition between targets and decoys when ``method="tdc"`` is used.

    Returns
    -------
    out : ProteinConfidenceDataset
        A dataset with confidence estimates
    """

    if not isinstance(score_column, _Column):
        score_column = _fns.col(score_column)

    data = dset.data.select(
        dset.proteins,
        score_column.alias("__score"),
        dset.targets.alias("__target"),
    ).toPandas()

    if method == "tdc":
        qvalues = _tdc(
            data["__score"],
            data["__target"],
            desc=not desc,  # weirdly, the sense of this is inverted in crema
        )
        pi0 = None
    elif method == "mixmax":
        # Sort worst-to-best
        data = data.sort_values(
            "__score",
            ascending=not desc,
        )

        # These must be sorted best-to-worst, so we reverse them
        score = data["__score"].to_numpy()[::-1]
        tgt = data["__target"].astype(bool)[::-1]

        # qvalues.py::calculate_mixmax_qval expects target scores
        # and decoy scores to be sorted from worst to best
        tgt_scores = data[tgt]["__score"].to_numpy()
        dec_scores = data[~tgt]["__score"].to_numpy()

        # The returned q-values are sorted from worst to best
        pi0, qvalues = _mixmax(tgt_scores, dec_scores, score, tgt.to_numpy())

        # We only get results for targets
        assert (
            len(qvalues) == tgt.sum()
        ), f"Got unexpected number of q-values: {len(qvalues)} (expected: {tgt.sum()})"

        data = data[data["__target"]]
    else:
        raise ValueError(f"Unsupported method {method}")

    data["q-value"] = qvalues

    score_col_name = dset.data.select(score_column).columns[0]

    prot_schema = _types.StructType(
        [
            _types.StructField(dset.protein_column, _types.StringType()),
            _types.StructField("q-value", _types.DoubleType()),
        ]
    )

    qvals = data[[dset.protein_column, "q-value"]]
    qvals_spark = dset.data.sparkSession.createDataFrame(
        qvals, schema=prot_schema, verifySchema=False
    )
    if (
        qvals.memory_usage(index=False, deep=True).sum() <= 64 * 1024 * 1024
    ):  # 64 MiB
        qvals_spark = _fns.broadcast(qvals_spark)

    return ProteinConfidenceDataset(
        dset.data.join(
            qvals_spark,
            on=dset.protein_column,
            how="inner",  # if not all rows get q-values, exclude them
        ),
        protein_column=dset.protein_column,
        target_column=dset.target_column,
        score_columns=[
            "q-value",
            score_col_name,
            *(c for c in dset.score_columns if c != score_col_name),
        ],
        protein_delim=dset.protein_delim,
        qvalue_column="q-value",
        errprob_column=None,
        pi0=pi0,
        semantics={
            "q-value": _PROTEIN_GROUP_QVALUE,
        },
    )
