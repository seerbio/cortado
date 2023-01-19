"""
These tests verify the confidence implementations function as expected
"""
import logging

import pytest

import pandas as pd
import pyspark.sql.functions

import cortado.backends
from cortado import assign_confidence
from wheely.mammoth import PsmDataset, ConfidenceDataset

_logger = logging.getLogger(__name__)


def test_custom_backend(simple_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level"""

    def custom_backend(dataset: PsmDataset, score_column, desc):
        """Custom impl"""
        assert score_column == "x", f"Unexpected {score_column=}"
        assert desc == False, f"Unexpected {desc=}"

        return ConfidenceDataset(
            dataset.data.filter(dataset.targets).select(
                "*", pyspark.sql.functions.lit(0.5).alias("q-value")
            ),
            target_column=dataset.target_column,
            spectrum_columns=dataset.spectrum_columns,
            score_columns=dataset.score_columns,
            peptide_column=dataset.peptide_column,
            protein_column=dataset.protein_column,
            protein_delim=dataset.protein_delim,
            qvalue_column="q-value",
            pi0=1.0,
        )

    conf = assign_confidence(
        simple_psms,
        score_column="x",
        desc=False,
        pep_fdr_type="psm-only",  # no filtering/competition
        backend=custom_backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    qvals = conf.data.toPandas()[conf.qvalue_column].values

    assert all(q == 0.5 for q in qvals), qvals


######
# Tests below use the `backend` fixture to run once for each backend in the registry
######


@pytest.fixture(params=cortado.backends.registry._backends.keys())
def backend(request):
    return request.param


def test_confidence(backend, simple_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level"""
    conf = assign_confidence(
        simple_psms,
        score_column="x",
        desc=False,
        pep_fdr_type="psm-only",  # no filtering/competition
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf.data.toPandas()[conf.qvalue_column].values

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals), qvals
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


def test_confidence_peptide_only(backend, multifile_psms: PsmDataset):
    """Test that we can compute confidence at the peptide level"""
    conf = assign_confidence(
        multifile_psms,
        score_column="x",
        desc=False,
        pep_fdr_type="peptide-only",
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    df = conf.data.toPandas()
    qvals = df[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we only get one q-value per peptide
    assert df[multifile_psms.peptide_column].nunique() == len(df)

    # TODO: other assertions


def test_confidence_psm_only_multifile(backend, multifile_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level across multiple files"""
    conf = assign_confidence(
        multifile_psms,
        score_column="x",
        desc=False,
        pep_fdr_type="psm-only",
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    df = conf.data.toPandas()
    qvals = df[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we get multiple q-values for at least some peptides
    assert df[multifile_psms.peptide_column].nunique() < len(df)

    # TODO: other assertions


def test_confidence_real(backend, real_spark_df):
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
        desc=False,
        pep_fdr_type="psm-only",  # no filtering/competition
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf.data.toPandas()[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # TODO: other assertions


def test_confidence_peptide_only_real(backend, real_spark_df: PsmDataset):
    """Test that we can compute confidence at the peptide level"""
    dset = PsmDataset(
        real_spark_df,
        target_column="target",
        spectrum_columns=["id"],
        score_columns=["primary"],
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )

    conf = assign_confidence(
        dset,
        score_column="primary",
        desc=False,
        pep_fdr_type="peptide-only",
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    df = conf.data.toPandas()
    qvals = df[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we only get one q-value per peptide
    assert df[dset.peptide_column].nunique() == len(df)

    # TODO: other assertions


def test_confidence_peptide_only_multifile_real(
    backend,
    multifile_real_psms: PsmDataset,
):
    """Test that we can compute confidence at the PSM level across multiple files"""
    conf = assign_confidence(
        multifile_real_psms,
        score_column="primary",
        desc=False,
        pep_fdr_type="peptide-only",
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    df = conf.data.toPandas()
    qvals = df[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we only get one q-value per peptide
    with pd.option_context(
        "display.max_columns", None, "display.max_colwidth", None
    ):
        df = df
        print(
            df[
                df.duplicated(
                    subset=[multifile_real_psms.peptide_column], keep=False
                )
            ]
        )
    assert df[multifile_real_psms.peptide_column].nunique() == len(df)

    # TODO: other assertions


def test_confidence_psm_only_multifile_real(
    backend, multifile_real_psms: PsmDataset
):
    """Test that we can compute confidence at the PSM level across multiple files"""
    conf = assign_confidence(
        multifile_real_psms,
        score_column="primary",
        desc=False,
        pep_fdr_type="psm-only",
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    df = conf.data.toPandas()
    qvals = df[conf.qvalue_column]

    assert pi0 >= 0 and pi0 <= 1
    assert all(q >= 0 and q <= 1 for q in qvals)
    assert pi0 != 0 or all(
        q == 0 for q in qvals
    )  # if pi0 is 0, all q-values should be 0
    assert pi0 != 1 or all(
        q == 1 for q in qvals
    )  # if pi0 is 1, all q-values should be 1

    # Assert we get multiple q-values for at least some peptides
    assert df[multifile_real_psms.peptide_column].nunique() < len(df)

    # TODO: other assertions


def test_confidence_ascending(backend, asc_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level"""
    conf = assign_confidence(
        asc_psms,
        score_column="score",
        desc=False,
        pep_fdr_type="psm-only",  # no filtering/competition
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf.data.toPandas()[conf.qvalue_column].values

    assert pi0 >= 0 and pi0 < 1  # open ended; disallow 1 (wrong direction?)
    assert all(q >= 0 and q <= 1 for q in qvals), qvals
    assert any(q < 1 for q in qvals)

    # TODO: other assertions


def test_confidence_descending(backend, desc_psms: PsmDataset):
    """Test that we can compute confidence at the PSM level"""
    conf = assign_confidence(
        desc_psms,
        score_column="score",
        desc=True,
        pep_fdr_type="psm-only",  # no filtering/competition
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)

    qvals = conf.data.toPandas()[conf.qvalue_column].values

    assert pi0 >= 0 and pi0 < 1  # open ended; disallow 1 (wrong direction?)
    assert all(q >= 0 and q <= 1 for q in qvals), qvals
    assert any(q < 1 for q in qvals)

    # TODO: other assertions
