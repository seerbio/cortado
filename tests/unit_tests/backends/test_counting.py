import logging
import numpy.testing
import polars as pl

import pytest

from pyspark.sql import functions as fns

from cortado.backends.counting import run_counting


def test_counting_decoy_ratio(dataset_info):
    """
    Test that varying the decoy ratio behaves as expected
    """
    dataset, dataset_kws = dataset_info

    ratio = 2.0

    ref_res = run_counting(dataset, **dataset_kws)

    ratio_res = run_counting(
        ref_res.with_data(
            ref_res.data.withColumnRenamed(
                ref_res.qvalue_column,
                "ref_qvalue",
            )
        ),
        **dataset_kws,
        decoy_ratio=ratio,
    )

    assert (n := ref_res.data.count()) == ratio_res.data.count()

    check_df = ratio_res.data.withColumnRenamed(
        ratio_res.qvalue_column,
        "ratio_qvalue",
    ).toPandas()

    assert len(check_df) == n

    logging.info(check_df)

    numpy.testing.assert_equal(
        check_df["ref_qvalue"].to_numpy(),
        ratio * check_df["ratio_qvalue"].to_numpy(),
    )
