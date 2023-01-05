"""
These tests verify the confidence implementations function as expected
"""
import logging

import pytest

from cortado import PsmDataset, assign_confidence


_logger = logging.getLogger(__name__)


def test_confidence(simple_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level"""
    conf = assign_confidence(
        simple_psms,
        score_column="x",
        desc=True,
        pep_fdr_type="psm-only",  # no filtering/competition
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in conf[1])
    assert pi0 != 0 or all(
        q == 0 for q in conf[1]
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in conf[1]
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


@pytest.mark.xfail(reason="TODO: peptide-only FDR")
def test_confidence_peptide_only(simple_psms: PsmDataset):
    """Test that we can compute confidence at the peptide level"""
    conf = assign_confidence(
        simple_psms,
        score_column="x",
        desc=True,
        pep_fdr_type="peptide-only",
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in conf[1])
    assert pi0 != 0 or all(
        q == 0 for q in conf[1]
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in conf[1]
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


def test_confidence_real(real_spark_df):
    """Test that we can compute confidence on a more real-world dataset"""
    dataset = PsmDataset(
        real_spark_df,
        target_column="target",
        spectrum_columns=["id"],
        score_columns=["primary"],
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )

    conf = assign_confidence(
        dataset,
        score_column="primary",
        desc=True,
        pep_fdr_type="psm-only",  # no filtering/competition
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in conf[1])
    assert pi0 != 0 or all(
        q == 0 for q in conf[1]
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in conf[1]
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


@pytest.mark.xfail(reason="TODO: peptide-only FDR")
def test_confidence_peptide_only_real(real_spark_df):
    """Test that we can compute confidence at the peptide level on a more real-world dataset"""
    dataset = PsmDataset(
        real_spark_df,
        target_column="target",
        spectrum_columns=["id"],
        score_columns=["primary"],
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )

    conf = assign_confidence(
        dataset,
        score_column="primary",
        desc=True,
        pep_fdr_type="peptide-only",
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in conf[1])
    assert pi0 != 0 or all(
        q == 0 for q in conf[1]
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in conf[1]
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions
