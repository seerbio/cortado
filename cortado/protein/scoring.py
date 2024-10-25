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
    rollup_level: _Literal["peptide", "precursor"],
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

    # Get the score column's name
    score_name = peps.data.select(score_column).columns[0]

    # Reduce to protein level
    prots = peps.data.groupBy(peps.proteins).agg(
        _fns.max(peps.targets).alias("target"),  # PG is target if _any_ PSM is
        # Include score column max/min if it wouldn't be otherwise
        *(
            (_fns.min if desc else _fns.max)(c).alias(c)
            for c in [score_name]
            if c
            not in [
                n
                for a in ["qvalue_column", "errprob_column"]
                if (n := getattr(dset, a, None)) is not None
            ]
        ),
        # Include min qvalue/errprob if available
        *(
            _fns.min(c).alias(n)
            for a, n in [
                ("qvalue_column", "q-value"),
                ("errprob_column", "errprob"),
            ]
            if (c := getattr(dset, a, None)) is not None
        ),
        # Include NSP if available
        *(
            _fns.sum(1 - _fns.col(c)).alias("nsp")
            for a in ["errprob_column"]
            if (c := getattr(dset, a, None)) is not None
        ),
        _fns.count_distinct(peps.peptide_column).alias("num_peptides"),
        # Include precursor count if we haven't rolled up to a higher level already
        *(
            _fns.count_distinct(
                _fns.concat(peps.peptides, _fns.lit("+"), c)
            ).alias("num_precursors")
            for a in ["charge_column"]
            if (c := getattr(peps, a, None)) is not None
            and rollup_level == "precursor"
        ),
    )

    return _ProteinDataset(
        data=prots,
        protein_column=peps.protein_column,
        protein_delim=peps.protein_delim,
        target_column="target",
        score_columns=[
            *(
                c
                for c in [score_name]
                if c
                not in [
                    n
                    for a in ["qvalue_column", "errprob_column"]
                    if (n := getattr(dset, a, None)) is not None
                ]
            ),
            *(
                n
                for n in ["q-value"]
                if getattr(dset, "qvalue_column", None) is not None
            ),
            *(
                n
                for n in ["errprob", "nsp"]
                if getattr(dset, "errprob_column", None) is not None
            ),
            "num_peptides",
            *(
                n
                for n in ["num_precursors"]
                if getattr(dset, "charge_column", None) is not None
                and rollup_level == "precursor"
            ),
        ],
    )
