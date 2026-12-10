"""
These tests verify the confidence implementations function as expected
"""

import logging

import numpy as np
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
            charge_column=dataset.charge_column,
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
# Test below use parameterized fixtures to run the same code for many combinations of
# possible arguments.
######


@pytest.fixture(params=cortado.backends.registry._backends.keys())
def backend(request):
    return request.param


@pytest.fixture(
    params=[
        "psm-only",
        "precursor-only",
        "peptide-only",
        "psm-precursor",
        "psm-peptide",
    ]
)
def pep_fdr_type(request):
    return request.param


def test_confidence(backend, dataset_info, pep_fdr_type):
    """Test that we can compute confidence at the PSM level"""
    dataset, dataset_kws = dataset_info

    if backend == "none" and not isinstance(dataset, ConfidenceDataset):
        pytest.skip(
            'Can\'t test "none" backend without confidence result as input!'
        )

    if "precursor" in pep_fdr_type:
        if (
            not hasattr(dataset, "charge_column")
            or dataset.charge_column is None
        ):
            pytest.skip("Unable to test precursor FDR without charge column!")
        else:
            assert dataset.charge_column in dataset.data.columns

    conf = assign_confidence(
        dataset,
        **dataset_kws,
        pep_fdr_type=pep_fdr_type,
        backend=backend,
    )

    assert conf is not None
    assert isinstance(conf, ConfidenceDataset)

    pi0 = conf.pi0
    if pi0 is not None and not np.isnan(pi0):
        _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)
        assert pi0 >= 0 and pi0 <= 1

    if pep_fdr_type in {
        "psm-only",
        "precursor-only",
        "peptide-only",
    }:
        score = pyspark.sql.functions.col(dataset_kws["score_column"])
        qvals = (
            conf.data.orderBy(
                (
                    score.asc_nulls_last()
                    if dataset_kws["desc"]
                    else score.desc_nulls_last()
                ),
                conf.targets.asc(),
                conf.qvalues.asc(),
            )
            .select(conf.qvalues)
            .toPandas()[conf.qvalue_column]
            .to_numpy()
        )
        assert np.all(np.diff(qvals) >= 0), qvals

    n_psm = conf.data.count()
    n_valid = conf.data.filter(
        (conf.qvalues >= 0.0) & (conf.qvalues <= 1.0)
    ).count()
    n_nil = conf.data.filter(conf.qvalues == 0.0).count()
    n_one = conf.data.filter(conf.qvalues == 1.0).count()

    assert n_valid == n_psm
    if pi0 == 0.0:
        # if pi0 is 0, all q-values should be 0
        assert n_nil == n_psm

    if pi0 == 1.0:
        # if pi0 is 1, all q-values should be 1
        assert n_one == n_psm

    if getattr(conf, "errprob_column", None) is not None:
        n_valid = conf.data.filter(
            (conf.errprobs >= 0.0) & (conf.errprobs <= 1.0)
        ).count()
        n_nil = conf.data.filter(conf.errprobs == 0.0).count()
        n_one = conf.data.filter(conf.errprobs == 1.0).count()

        assert n_valid == n_psm
        if pi0 == 0.0:
            # if pi0 is 0, all q-values should be 0
            assert n_nil == n_psm

        if pi0 == 1.0:
            # if pi0 is 1, all q-values should be 1
            assert n_one == n_psm

    if pep_fdr_type == "peptide-only":
        # Assert we only get one q-value per peptide
        assert (
            conf.data.select(conf.peptides).dropDuplicates().count() == n_psm
        )
    elif pep_fdr_type == "precursor-only":
        # Assert we only get one q-value per peptide
        assert (
            conf.data.select(conf.peptides, conf.charges)
            .dropDuplicates()
            .count()
            == n_psm
        )
    elif pep_fdr_type == "psm-only":
        n_inp_pep = (
            dataset.data.select(dataset.peptides).dropDuplicates().count()
        )
        if n_inp_pep == dataset.data.count():
            # No duplicate peptides in input
            assert (
                conf.data.select(conf.peptides).dropDuplicates().count()
                == n_psm
            )
        else:
            # Some peptides were duplicated in input
            # Assert we get multiple q-values for at least some peptides
            assert (
                conf.data.select(conf.peptides).dropDuplicates().count()
                < n_psm
            )
    else:
        assert pep_fdr_type in {"psm-precursor", "psm-peptide"}

        assert conf.data.count() <= dataset.data.count()

    # TODO: other assertions
