"""
These tests verify the confidence implementations function as expected
"""
import pytest

from cortado import PsmDataset, assign_confidence

from .test_dataset import simple_df


@pytest.fixture
def simple_psms(simple_df):
    return PsmDataset(
        psms=simple_df,
        target_column="target",
        spectrum_columns=["scan", "spectrum precursor m/z"],
        score_columns=["combined p-value", "x"],
        peptide_column="sequence",
        protein_column="protein id",
        protein_delim=",",
    )


def test_confidence(simple_psms: PsmDataset):
    """Test that we can compute confidence with `TdcConfidence`"""
    conf = assign_confidence(
        simple_psms,
        score_column="x",
    )

    assert conf is not None
    # TODO: assertions
