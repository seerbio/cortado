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

    ratio_res = run_counting(dataset, **dataset_kws, decoy_ratio=ratio)

    check_df = pl.from_pandas(
        ref_res.data.select(
            dataset.peptide_column,
            dataset_kws["score_column"],
            ref_res.targets.alias("ref_tgt"),
            ref_res.qvalues.alias("ref_qvalue"),
        )
        .join(
            ratio_res.data.select(
                dataset.peptide_column,
                dataset_kws["score_column"],
                ratio_res.targets.alias("ratio_tgt"),
                ratio_res.qvalues.alias("ratio_qvalue"),
            ),
            on=[
                dataset.peptide_column,
                dataset_kws["score_column"],
            ],  # should be good enough
        )
        .toPandas()
    )

    logging.info(check_df)

    numpy.testing.assert_equal(
        check_df.get_column("ref_qvalue").to_numpy(),
        ratio * check_df.get_column("ratio_qvalue").to_numpy(),
    )
