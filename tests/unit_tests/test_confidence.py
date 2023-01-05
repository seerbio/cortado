"""
These tests verify the confidence implementations function as expected
"""
import logging

import numpy as np
import pandas as pd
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

    qvals = conf[1]["q-value"].values

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals), qvals
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


@pytest.fixture
def multifile_crux_df(basic_crux_df):
    """Synthesize a dataset with multiple files"""

    file2_df = basic_crux_df.copy()
    file2_df["file"] = "f2"

    # Shuffle the scores for the second file
    rand = np.random.RandomState(0)  # use deterministic seed
    file2_df["x"] = rand.permutation(basic_crux_df["x"].values)

    return pd.concat(
        [basic_crux_df, file2_df],
        axis="index",
    )


@pytest.fixture
def multifile_psms(spark_session, multifile_crux_df):
    """PsmDataset containing multiple files"""
    df = multifile_crux_df
    df["target"] = df["target/decoy"].replace({"target": True, "decoy": False})
    df = df.drop(columns="target/decoy")

    return PsmDataset(
        psms=spark_session.createDataFrame(df),
        target_column="target",
        spectrum_columns=["scan", "spectrum precursor m/z"],
        score_columns=["combined p-value", "x"],
        peptide_column="sequence",
        protein_column="protein id",
        protein_delim=",",
    )


def test_confidence_peptide_only(multifile_psms: PsmDataset):
    """Test that we can compute confidence at the peptide level"""
    conf = assign_confidence(
        multifile_psms,
        score_column="x",
        desc=True,
        pep_fdr_type="peptide-only",
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf[1]["q-value"]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we only get one q-value per peptide
    assert conf[1][multifile_psms.peptide_column].nunique() == len(conf[1])

    # TODO: other assertions


def test_confidence_psm_only_multifile(multifile_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level across multiple files"""
    conf = assign_confidence(
        multifile_psms,
        score_column="x",
        desc=True,
        pep_fdr_type="psm-only",
        method="mixmax",
        backend="crema",
    )

    assert conf is not None

    pi0 = conf[0]
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf[1]["q-value"]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we only get multiple q-values for at least some peptides
    assert conf[1][multifile_psms.peptide_column].nunique() < len(conf[1])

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

    qvals = conf[1]["q-value"]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


@pytest.mark.skip(reason="Test dataset not yet available")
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

    qvals = conf[1]["q-value"]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions
