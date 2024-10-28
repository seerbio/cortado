import logging

from pyspark.sql import functions as fns
import pytest

from wheely.mammoth import ConfidenceDataset
from wheely.mammoth.proteins import ProteinConfidenceDataset

from cortado.protein import score_proteins

from .test_confidence import assert_valid_confidence

logger = logging.getLogger(__name__)


@pytest.fixture(params=["peptide", "precursor"])
def rollup_level(request):
    return request.param


def test_protein_score(dataset_info, rollup_level):
    _do_test(dataset_info, rollup_level)


@pytest.mark.parametrize(
    "conf",
    [
        dict(assign_confidence=False),
        dict(assign_confidence=False, confidence_kwargs=dict()),
        dict(assign_confidence=True),
        dict(assign_confidence=True, confidence_kwargs=dict()),
        dict(
            assign_confidence=True,
            confidence_kwargs=dict(score_column="num_peptides"),
        ),
    ],
)
def test_protein_score_confidence(dataset_info, rollup_level, conf):
    dset, kws = dataset_info

    kws = dict(kws, **conf)

    _do_test((dset, kws), rollup_level)


def test_protein_score_default(dataset_info, rollup_level):
    dset, kws = dataset_info

    # Remove score spec from kws, if present
    kws = kws.copy()
    score_col = kws.pop("score_column", None)
    desc = kws.pop("desc", None)

    if not isinstance(dset, ConfidenceDataset):
        if score_col is None or desc is None:
            pytest.skip("Can't proceed without q-values or score_column")

        assert score_col is not None and desc is not None

        # Synthesize q-values
        dset = ConfidenceDataset(
            dset.data.withColumns(
                {
                    # Good enough 🤷
                    "__qvalue": (1.0 / fns.col(c))
                    for c in [score_col]
                    if not desc
                }
            ),
            target_column=dset.target_column,
            peptide_column=dset.peptide_column,
            spectrum_columns=dset.spectrum_columns,
            score_columns=dset.score_columns,
            charge_column=dset.charge_column,
            protein_column=dset.protein_column,
            protein_delim=dset.protein_delim,
            qvalue_column=(score_col if desc else "__qvalue"),
            errprob_column=(score_col if desc else "__qvalue"),
        )

    _do_test((dset, kws), rollup_level)


def _do_test(dataset_info, rollup_level):
    dset, kws = dataset_info

    if dset.protein_column is None:
        pytest.skip("Can't run scoring without protein_column")

    if (
        rollup_level == "precursor"
        and getattr(dataset_info, "charge_column", None) is None
    ):
        pytest.skip("Can't roll up to precursor level without charge_column")

    res = score_proteins(dset, rollup_level=rollup_level, **kws)

    logger.info(
        "Got result for %d protein(s):\n%s",
        res.data.count(),
        res.data.toPandas(),
    )

    for c in res.columns:
        assert c in res.data.columns, f"Column {c} was missing from DataFrame!"

    for c in res.score_columns:
        assert c in res.columns

    if getattr(dset, "qvalue_column", None) is not None:
        cs = {"min_qvalue"}
        assert all(
            c in res.score_columns for c in cs
        ), f"Missing score columns: {cs - set(res.score_columns)}"

    if getattr(dset, "errprob_column", None) is not None:
        cs = {"min_errprob", "nsp"}
        assert all(
            c in res.score_columns for c in cs
        ), f"Missing score columns: {cs - set(res.score_columns)}"

    if kws.get("assign_confidence", False):
        assert isinstance(res, ProteinConfidenceDataset)

        assert_valid_confidence(res)

    # TODO: additional assertions
