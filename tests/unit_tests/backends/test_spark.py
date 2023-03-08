"""
`test_spark`: test native Spark impl.
"""

import numpy as np
import pandas as pd
import pyspark.sql
import pytest

from cortado.backends.crema import run_crema
from cortado.backends.spark import (
    compute_mixmax_fdr_spark_blocking,
    compute_mixmax_spark_blocking_local,
    fdr_bounds_to_qvalues,
)


_ns = [2, 8, 128, 2048]


@pytest.fixture(params=_ns)
def num_blocks(request):
    return request.param


@pytest.fixture(
    params=[
        compute_mixmax_fdr_spark_blocking,
        compute_mixmax_spark_blocking_local,
    ]
)
def fn(request):
    return request.param


def test_spark_blocking_mixmax(request, dataset_info, num_blocks, fn):
    """
    Test that Spark mixmax impl is consistent with `crema`.
    Does NOT test pi0 estimation!!
    """
    dataset, dataset_kws = dataset_info
    N = dataset.data.count()
    if num_blocks > N and num_blocks != min(filter(lambda n: n > N, _ns)):
        pytest.skip(
            f"Skipping num_blocks = {num_blocks} for {request.node.name}"
            "because it will be the same as a smaller setting."
        )

    _test_spark_blocking_mixmax(dataset, num_blocks, fn, **dataset_kws)


def test_spark_blocking_mixmax_bad_tgts(request, bad_tgts, num_blocks, fn):
    """
    Test spark-blocking impls with a dataset that violates assumptions
    by having some very-low-scoring targets; this checks a corner case
    that lead to occasional crashes during development.
    """
    dataset = bad_tgts

    N = dataset.data.count()
    if num_blocks > N and num_blocks != min(filter(lambda n: n > N, _ns)):
        pytest.skip(
            f"Skipping num_blocks = {num_blocks} for {request.node.name}"
            "because it will be the same as a smaller setting."
        )

    _test_spark_blocking_mixmax(
        dataset,
        num_blocks,
        fn,
        score_column=dataset.score_columns[0],
        desc=False,
    )


def _test_spark_blocking_mixmax(dataset, num_blocks, fn, **dataset_kws):
    """
    Actually perform the test of a blocking mixmax backend
    """

    score_col = dataset_kws["score_column"]
    desc = dataset_kws["desc"]

    target_column = dataset.target_column

    exp = run_crema(dataset, score_col, desc, method="mixmax")
    exp_df = exp.data.toPandas()

    crema_pi0 = exp.pi0

    # Run underlying FDR algorithm with crema's pi0 estimate
    print(f"Running Spark mixmax with pi0 == {crema_pi0 :.03f}")
    qvals: pyspark.sql.DataFrame = fn(
        dataset=dataset,
        **dataset_kws,
        pi0=crema_pi0,
        num_blocks=num_blocks,
    )

    qvals.explain(mode="formatted")

    with pd.option_context("display.max_columns", None):
        print(qvals.toPandas().sort_values(score_col, ascending=desc))

    assert "q-value" in qvals.columns

    qvals = (
        qvals.filter(getattr(qvals, target_column))
        .sort(
            # non-descending score best to worst
            getattr(qvals, score_col)
            if desc
            else getattr(qvals, score_col).desc()
        )
        .toPandas()
    )

    print(
        pd.concat(
            [
                exp_df[[score_col, "q-value"]].reset_index(drop=True),
                qvals[[score_col, "q-value_lwr", "q-value"]].reset_index(
                    drop=True
                ),
            ],
            axis="columns",
        )[
            ~(
                (
                    (exp_df["q-value"] >= qvals["q-value_lwr"])
                    | np.isclose(
                        exp_df["q-value"], qvals["q-value_lwr"], atol=0.00015
                    )
                )
                & (
                    (exp_df["q-value"] <= qvals["q-value"])
                    | np.isclose(
                        exp_df["q-value"], qvals["q-value"], atol=0.00015
                    )
                )
            )
        ]
    )

    # Sanity check
    assert all(
        np.isfinite(qvals["q-value"])
        & (0 <= qvals["q-value"])
        & (qvals["q-value"] <= 1)
    ), "Invalid q-value!"
    assert all(
        np.isfinite(qvals["q-value_lwr"])
        & (0 <= qvals["q-value_lwr"])
        & (qvals["q-value_lwr"] <= 1)
    ), "Invalid q-value_lwr!"

    # Assert our estimates give proper lower/upper bounds
    assert all(
        qvals["q-value_lwr"] <= qvals["q-value"]
    ), "Spark impl. returned bounds on the wrong side!"

    # Sanity check before comparing with crema
    np.testing.assert_allclose(
        exp_df[score_col],
        qvals[score_col],
        rtol=0.0005,  # 0.05% tolerance
        err_msg="Score arrays differed",
    )

    # Assert our estimates bound crema's, but allowing an 0.01% FDR absolute error at the endpoints
    assert all(
        (
            (exp_df["q-value"] >= qvals["q-value_lwr"])
            | np.isclose(exp_df["q-value"], qvals["q-value_lwr"], atol=0.00015)
        )
        & (
            (exp_df["q-value"] <= qvals["q-value"])
            | np.isclose(exp_df["q-value"], qvals["q-value"], atol=0.00015)
        )
    ), "Spark impl. returned q-value conf. interval that doesn't cover crema's result!"
