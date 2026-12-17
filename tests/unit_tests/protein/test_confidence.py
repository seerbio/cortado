"""
These tests verify the confidence implementations function as expected
"""

import logging
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from pyspark.sql import functions as fns

from cortado.protein import assign_protein_confidence
from wheely.mammoth.proteins import *

_logger = logging.getLogger(__name__)


@pytest.fixture(params=["protein_dataset_info1"])
def protein_dataset_info(request, spark_session):
    return request.getfixturevalue(request.param)


@pytest.fixture
def protein_dataset_info1(spark_session):
    rand = np.random.default_rng(0)

    n = rand.integers(10, 20)

    tgts = rand.choice([True, False], size=n, p=[0.5, 0.5]).astype(bool)

    dset = ProteinDataset(
        data=spark_session.createDataFrame(
            pl.from_records(
                [
                    [f"protein{i}" for i in range(n)],
                    tgts,
                    rand.random(n, dtype=np.float64)
                    - (rand.random(n, dtype=np.float64) * (~tgts).astype(int)),
                ],
                orient="col",
                schema=["protein_group", "target", "score"],
            ).to_pandas()
        ),
        protein_column="protein_group",
        target_column="target",
        score_columns=["score"],
    )

    kws = dict(score_column="score", desc=False)
    return (dset, kws)


@pytest.fixture(params=["tdc", "mixmax"])
def method(request):
    return request.param


@pytest.mark.parametrize("score_col_type", [str, fns.col])
def test_confidence(protein_dataset_info, score_col_type, method):
    """Test that we can compute confidence at the PSM level"""
    dataset, dataset_kws = protein_dataset_info

    score_column = dataset_kws.pop("score_column")

    conf = assign_protein_confidence(
        dataset,
        score_column=score_col_type(score_column),
        method=method,
        **dataset_kws,
    )

    _logger.info(
        "Got result: %s",
        conf.data.sort(
            score_column
            if dataset_kws["desc"]
            else fns.col(score_column).desc()
        ).toPandas(),
    )

    assert conf is not None
    assert isinstance(conf, ProteinConfidenceDataset)

    for c in conf.columns:
        assert (
            c in conf.data.columns
        ), f"Column {c} was missing from DataFrame!"

    for c in conf.score_columns:
        assert c in conf.columns

    assert_valid_confidence(conf)

    # TODO: other assertions


def assert_valid_confidence(conf):
    pi0 = conf.pi0
    if pi0 is not None and not np.isnan(pi0):
        _logger.info("Got confidence results with pi0 = %.01f%%", 100 * pi0)
        assert pi0 >= 0 and pi0 <= 1

    n_rows = conf.data.count()
    n_valid = conf.data.filter(
        (conf.qvalues >= 0.0) & (conf.qvalues <= 1.0)
    ).count()
    n_nil = conf.data.filter(conf.qvalues == 0.0).count()
    n_one = conf.data.filter(conf.qvalues == 1.0).count()

    assert n_valid == n_rows
    if pi0 == 0.0:
        # if pi0 is 0, all q-values should be 0
        assert n_nil == n_rows

    if pi0 == 1.0:
        # if pi0 is 1, all q-values should be 1
        assert n_one == n_rows

    if getattr(conf, "errprob_column", None) is not None:
        n_valid = conf.data.filter(
            (conf.errprobs >= 0.0) & (conf.errprobs <= 1.0)
        ).count()
        n_nil = conf.data.filter(conf.errprobs == 0.0).count()
        n_one = conf.data.filter(conf.errprobs == 1.0).count()

        assert n_valid == n_rows
        if pi0 == 0.0:
            # if pi0 is 0, all q-values should be 0
            assert n_nil == n_rows

        if pi0 == 1.0:
            # if pi0 is 1, all q-values should be 1
            assert n_one == n_rows


def test_decimal_protein_ids(spark_session):
    # These keys would collide if the join compared them as doubles.
    ids = [Decimal(2**53 + i) for i in range(4)]
    dataset = ProteinDataset(
        data=spark_session.createDataFrame(
            [(key, i % 2 == 0, float(i)) for i, key in enumerate(ids)],
            "protein_id decimal(20,0), target boolean, score double",
        ),
        protein_column="protein_id",
        target_column="target",
        score_columns=["score"],
    )

    conf = assign_protein_confidence(
        dataset, score_column="score", method="tdc"
    )

    assert (
        sorted(
            row.protein_id for row in conf.data.select("protein_id").collect()
        )
        == ids
    )
