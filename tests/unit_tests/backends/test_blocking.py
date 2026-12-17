"""
`test_spark`: test native Spark impl.
"""

import numpy as np
import pandas as pd
import pyspark.sql
import pytest
from crema.qvalues import calculate_mixmax_qval

from cortado.backends.crema import run_crema
from cortado.backends.blocking import (
    _calculate_mixmax_qval_blocked,
    compute_mixmax_spark_blocking_local,
)

_ns = [2, 8, 128, 2048]


@pytest.fixture(params=_ns)
def num_blocks(request):
    return request.param


@pytest.fixture(
    params=[[(4, 1), (2, 0)], [(4, 2), (1, 0)], [(3, 0), (0, 2), (4, 1)]]
)
def blocks(request):
    """Target and decoy counts per block, best to worst."""
    return np.array(request.param).T


@pytest.mark.parametrize("pi0", [0.1, 0.5, 0.9])
def test_mixmax_extreme_orderings(blocks, pi0):
    tgts, decs = blocks
    scores = np.arange(len(tgts), 0, -1)
    _, (upper, lower) = _calculate_mixmax_qval_blocked(scores, tgts, decs, pi0)

    # Crema expects scores and returns target q-values worst to best.
    # Upper: distinct decoys above all targets in each block.
    ranks = np.arange((tgts + decs).sum(), dtype=float)
    target = np.concatenate(
        [np.arange(t + d) < t for t, d in zip(tgts[::-1], decs[::-1])]
    )
    expected = calculate_mixmax_qval(ranks[target], ranks[~target], pi0)
    np.testing.assert_allclose(np.repeat(upper, tgts), expected[::-1])

    # Lower: all decoys tied below the targets in their block.
    targets = np.repeat(2 * scores, tgts)[::-1].astype(float)
    decoys = np.repeat(2 * scores - 1, decs)[::-1].astype(float)
    expected = calculate_mixmax_qval(targets, decoys, pi0)
    np.testing.assert_allclose(np.repeat(lower, tgts), expected[::-1])


def test_spark_blocking_mixmax(request, dataset_info, num_blocks):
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

    _test_spark_blocking_mixmax(dataset, num_blocks, **dataset_kws)


def test_spark_blocking_mixmax_bad_tgts(request, bad_tgts, num_blocks):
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
        score_column=dataset.score_columns[0],
        desc=False,
    )


def _test_spark_blocking_mixmax(dataset, num_blocks, **dataset_kws):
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
    qvals: pyspark.sql.DataFrame = compute_mixmax_spark_blocking_local(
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

    joined = qvals[[score_col, target_column, "q-value_lwr", "q-value"]].merge(
        exp_df[[score_col, target_column, "q-value"]].rename(
            {"q-value": "exp_q-value"}, axis="columns"
        ),
        on=[score_col, target_column],
    )

    print(
        joined[
            ~(
                (
                    (joined["exp_q-value"] >= joined["q-value_lwr"])
                    | np.isclose(
                        joined["exp_q-value"],
                        joined["q-value_lwr"],
                        atol=0.00015,
                    )
                )
                & (
                    (joined["exp_q-value"] <= joined["q-value"])
                    | np.isclose(
                        joined["exp_q-value"], joined["q-value"], atol=0.00015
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

    # Assert our estimates bound crema's, but allowing an 0.015% FDR absolute error at the endpoints
    assert all(
        (
            (joined["exp_q-value"] >= joined["q-value_lwr"])
            | np.isclose(
                joined["exp_q-value"], joined["q-value_lwr"], atol=0.00015
            )
        )
        & (
            (joined["exp_q-value"] <= joined["q-value"])
            | np.isclose(
                joined["exp_q-value"], joined["q-value"], atol=0.00015
            )
        )
    ), "Spark impl. returned q-value conf. interval that doesn't cover crema's result!"
