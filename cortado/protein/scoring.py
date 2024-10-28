"""
`cortado.proteins.confidence` -- methods for protein scoring
"""

import logging as _logging
from typing import (
    Literal as _Literal,
    Union as _Union,
)

from pyspark.sql import (
    functions as _fns,
    Column as _Column,
)

from wheely.mammoth import (
    PsmDataset as _PsmDataset,
    ConfidenceDataset as _ConfidenceDataset,
)
from wheely.mammoth.proteins import (
    ProteinDataset as _ProteinDataset,
    ProteinConfidenceDataset as _ProteinConfidenceDataset,
)

from ..utils import reduce_to_level as _reduce_to_level

_logger = _logging.getLogger(__name__)


def score_proteins(
    dset: _PsmDataset,
    rollup_level: _Literal["peptide", "precursor"],  # noqa: F821
    score_column: _Union[str, _Column] = None,
    desc: bool = None,
) -> _ProteinDataset:
    """
    Assign scores to proteins using the provided dataset of PSMs.

    Parameters
    ----------
    dset : PsmDataset
        A PSM dataset. IMPORTANT: the contents of the dataset's `protein_column` determines the
        semantics of this function! In typical usage, protein inference/grouping should be applied,
        and each peptide assigned to one (or more) protein groups; the `protein_column` should contain
        unique identifiers for each group.
    rollup_level:
        Before aggregating protein scores, take the best-scoring PSM for each
        peptide or precursor, as specified. This primarily affects the `nsp` score.
    score_column: str|pyspark.sql.Column
        The column used to sort PSMs. Default: `dset.qvalue_column`
        Required if `dset` is not a `ProteinConfidenceDataset`.
    desc: bool
        True if lower values in `score_column` are better. Required if `score_column` is specified, otherwise ignored.

    Returns
    -------
    out: _ProteinDataset
    """
    if dset.protein_column is None:
        raise ValueError("`protein_column` must be specified.")

    if score_column is None:
        if not isinstance(dset, _ConfidenceDataset):
            raise ValueError("`score_column` must be specified")
        score_column = dset.qvalues
        desc = True
    elif desc is None:
        raise ValueError("`desc` must be specified")

    if not isinstance(score_column, _Column):
        score_column = _fns.col(score_column)

    peps = _reduce_to_level(
        dset,
        level=f"{rollup_level}-only",
        score_column=score_column,
        desc=desc,
    )

    _logger.debug(
        "Reduced dataset to %d %s(s)", peps.data.count(), rollup_level
    )

    assert peps.protein_column is not None, "Did not get a protein_column!"

    # Generate aggregations, and collect the resulting column names
    aggs = []
    scores = []

    # PG is target if _any_ PSM is
    aggs.append(
        _fns.max(peps.targets).alias("target"),
    )

    # Get the column names
    score_name = peps.data.select(score_column).columns[0]
    assert score_name is not None

    qvalue_column = getattr(dset, "qvalue_column", None)
    errprob_column = getattr(dset, "errprob_column", None)

    # Include score column max/min if it wouldn't be otherwise
    if score_name not in {qvalue_column, errprob_column}:
        agg_score_name = f"{'min' if desc else 'max'}_{score_name}"

        aggs.append(
            (_fns.min if desc else _fns.max)(score_column).alias(
                agg_score_name
            )
        )
        scores.append(agg_score_name)

    # Include min qvalue if available
    if qvalue_column is not None:
        aggs.append(
            _fns.min(qvalue_column).alias("min_qvalue"),
        )
        scores.append("min_qvalue")

    # Include min errprob and NSP if available
    if errprob_column is not None:
        aggs += [
            _fns.min(errprob_column).alias("min_errprob"),
            _fns.sum(1.0 - _fns.col(errprob_column)).alias("nsp"),
        ]
        scores += [
            "min_errprob",
            "nsp",
        ]

    aggs.append(_fns.count_distinct(peps.peptide_column).alias("num_peptides"))
    scores.append("num_peptides")

    # Include precursor count if we haven't rolled up to a higher level already
    if (
        charge_column := dset.charge_column
    ) is not None and rollup_level == "precursor":
        aggs.append(
            _fns.count_distinct(
                _fns.concat(
                    peps.peptides, _fns.lit("+"), _fns.col(charge_column)
                )
            ).alias("num_precursors")
        )
        scores.append("num_precursors")

    # Reduce to protein level
    prots = peps.data.groupBy(peps.proteins).agg(*aggs)

    return _ProteinDataset(
        data=prots,
        protein_column=peps.protein_column,
        protein_delim=peps.protein_delim,
        target_column="target",
        score_columns=scores,
    )
