import logging

import pytest

from cortado.protein import score_proteins

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("rollup_level", ["peptide", "precursor"])
def test_protein_score(dataset_info, rollup_level):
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

    # TODO: assertions
