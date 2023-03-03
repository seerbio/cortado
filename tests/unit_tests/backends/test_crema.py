"""
test_crema: specific tests for crema backend
"""

import pytest

from wheely.mammoth import PsmDataset

from cortado.backends.crema import run_crema


@pytest.mark.parametrize(
    "field",
    [
        "score_columns",
        "spectrum_columns",
        "target_column",
        "peptide_column",
        "protein_column",
    ],
)
def test_crema_dupe_cols(simple_psms: PsmDataset, field):
    """
    Test that the crema backend handles a score column name
    that's also in various dataset fields.
    """
    score_column = getattr(simple_psms, field)

    try:
        assert not isinstance(score_column, str)
        score_column = next(iter(score_column))
    except (AssertionError, TypeError):
        pass

    run_crema(
        simple_psms,
        score_column=score_column,
    )
