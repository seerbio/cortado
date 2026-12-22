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
from .confidence import assign_protein_confidence as _assign_confidence

_logger = _logging.getLogger(__name__)


def score_proteins(
    dset: _PsmDataset,
    rollup_level: _Literal["peptide", "precursor"],  # noqa: F821
    score_column: _Union[str, _Column] = None,
    desc: bool = None,
    filter_column: _Union[str, _Column] = None,
    assign_confidence: bool = True,
    confidence_kwargs: dict = None,
) -> _ProteinDataset:
    """
    Assign scores to proteins using the provided dataset of PSMs

    Parameters
    ----------
    dset : PsmDataset
        A PSM dataset.

        IMPORTANT: the contents of the dataset's ``protein_column`` determines the semantics of this function!
        In typical usage, protein inference/grouping should be applied, and each peptide assigned to one (or more)
        protein groups; the ``protein_column`` should contain unique identifiers for each group.
    rollup_level : str
        Before aggregating protein scores, take the best-scoring PSM for each
        peptide or precursor, as specified. This primarily affects the ``nsp`` score.

        Allowed values: ``{"peptide", "precursor"}``
    score_column : str | pyspark.sql.Column
        The column used to sort PSMs.
        Required if ``dset`` is not a ``ConfidenceDataset``.

        Default: ``dset.qvalue_column``
    desc : bool
        True if lower values in ``score_column`` are better.
        Required if ``score_column`` is specified, otherwise ignored.
    filter_column : str | pyspark.sql.Column
        If specified, use only rows of ``dset`` for which the specified column's value is ``True``.
    assign_confidence : bool
        If ``False``, do not assign confidence estimates to protein groups.

        When ``True`` the returned dataset will be a ``ProteinConfidenceDataset``.
        You can specify a ``score_column`` in ``confidence_kwargs`` to choose the protein
        ranking method, or a suitable default will be employed.
    confidence_kwargs : dict
        Keyword arguments to pass to :py:func:`assign_protein_confidence`.

    Returns
    -------
    out : ProteinDataset
        The returned dataset will give a list of computed score columns in its ``score_columns`` attribute.

        If ``assign_confidence`` is true, the returned dataset will be a ``ProteinConfidenceDataset``;
        see :py:func:`assign_protein_confidence`.

        The following scores will be included when appropriate:

        * ``[min|max]_{score_column}`` -- The maximum (when ``desc=False``) or minimum (when ``desc=True``)
          value of ``score_column`` within the protein group.
          Not included if ``score_column`` is equal to the dataset's ``qvalue_column`` or ``errprob_column``.
        * ``min_qvalue`` -- The minimum PSM *q*-value within the protein group.
          Not included if the dataset is not a ``ConfidenceDataset``.
        * ``min_errprob`` -- The minimum PSM PEP within the protein group.
          Included only if the dataset is a ``ConfidenceDataset`` for which ``errprob_column is not None``.
        * ``nsp`` -- The sum of ``1 - PEP`` over ``rollup_level``. Included only if the dataset is a
          ``ConfidenceDataset`` for which ``errprob_column is not None``.
        * ``num_peptides`` -- The number of peptides assigned to the protein group.
        * ``num_precursors`` -- The number of precursors assigned to the protein group. Included only if the
          dataset's ``charge_column`` is not ``None``.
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

    if filter_column is not None:
        dset = dset.with_data(
            dset.data.filter(filter_column),
        )

    score_name = dset.data.select(score_column).columns[0]
    assert score_name is not None

    qvalue_column = getattr(dset, "qvalue_column", None)
    errprob_column = getattr(dset, "errprob_column", None)

    extra_meta_cols = [
        *(getattr(dset, "spectrum_columns", None) or ()),
        *(
            c
            for attr in (
                "mz_column",
                "rt_column",
                "peaklist_column",
                "ion_mobility_column",
            )
            if (c := getattr(dset, attr, None)) is not None
        ),
    ]
    structural_cols = list(
        dict.fromkeys(
            [
                dset.protein_column,
                dset.peptide_column,
                *(c for c in [dset.charge_column] if c is not None),
                dset.target_column,
                *(c for c in extra_meta_cols if c in dset.data.columns),
            ]
        )
    )
    confidence_cols = list(
        dict.fromkeys(
            c for c in [qvalue_column, errprob_column] if c is not None
        )
    )
    base_cols = list(dict.fromkeys([*structural_cols, *confidence_cols]))

    if score_name in structural_cols:
        raise ValueError(
            f"score_column alias {score_name!r} collides with structural column"
        )

    # Preserve structural and confidence columns intact. When a score
    # expression shares a name with qvalue/errprob (including the default
    # ConfidenceDataset path where score_column is dset.qvalues), project the
    # score expression under a distinct collision-free internal name so the
    # original confidence column is never duplicated or overwritten.
    if score_name in confidence_cols:
        rank_score_name = "__cortado_rank_score"
        suffix = 0
        while rank_score_name in base_cols:
            suffix += 1
            rank_score_name = f"__cortado_rank_score_{suffix}"
    else:
        rank_score_name = score_name

    proj_exprs = [
        *(_fns.col(c) for c in base_cols),
        score_column.alias(rank_score_name),
    ]
    narrow_dset = dset.with_data(
        dset.data.select(*proj_exprs),
        score_columns=[rank_score_name],
    )

    score_ref = _fns.col(f"`{rank_score_name.replace('`', '``')}`")
    peps = _reduce_to_level(
        narrow_dset,
        level=f"{rollup_level}-only",
        score_column=score_ref,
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

    # Include score column max/min if it wouldn't be otherwise
    agg_score_name = None
    if score_name not in {qvalue_column, errprob_column}:
        agg_score_name = f"{'min' if desc else 'max'}_{score_name}"

        aggs.append(
            (_fns.min if desc else _fns.max)(score_ref).alias(agg_score_name)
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

    result = _ProteinDataset(
        data=prots,
        protein_column=peps.protein_column,
        protein_delim=peps.protein_delim,
        target_column="target",
        score_columns=scores,
    )

    if not assign_confidence:
        assert (
            not confidence_kwargs
        ), "confidence_kwargs was provided but assign_confidence was False!"
    else:
        if confidence_kwargs is None:
            confidence_kwargs = dict()

        if "score_column" not in confidence_kwargs:
            conf_score = None
            conf_desc = None
            for s, d in [
                ("nsp", False),
                ("min_qvalue", True),
                (agg_score_name, desc),
                ("num_peptides", False),
            ]:
                if s in result.score_columns:
                    conf_score, conf_desc = s, d
                    _logger.info(
                        "Will assign protein confidence using score: %s (%s)",
                        conf_score,
                        "descending" if conf_desc else "ascending",
                    )
                    break

            if conf_score is None:
                raise ValueError(
                    "No protein score for confidence assignment! Please specify score_column and desc"
                )

            confidence_kwargs = dict(
                **confidence_kwargs,
                score_column=_fns.col(f"`{conf_score.replace('`', '``')}`"),
                desc=conf_desc,
            )

        result = _assign_confidence(
            result,
            **confidence_kwargs,
        )

    return result
