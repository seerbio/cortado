"""
Unit tests for `cortado.utils`.
"""

import logging

import numpy as np
import numpy.random
import pandas as pd
import pytest

from cortado.backends.crema import run_crema
import cortado.utils
from cortado.utils import (
    sample,
    estimate_pi0,
    select_fdr_from_qvalue_sorted,
    select_fdr_from_qvalue_unsorted,
)

_logger = logging.getLogger(__name__)


@pytest.mark.parametrize("size", [None, 0, -1, 0.1, 1e-2, -1e2, ""])
def test_subset_size_fallback(real_psms, size, caplog):
    """
    Test that subset size being specified as None or out of bounds
    results in returning the entire set. Note that all falsey values
    (e.g. `""`) will be treated the same as None/zero.
    """
    caplog.set_level(logging.INFO, cortado.utils.__name__)

    res = sample(
        real_psms,
        subset_size=size,
        seed=0,  # force deterministic sampling for unit test
    )

    assert res.data.count() == real_psms.data.count()

    assert any(
        m.startswith("Using full") for m in caplog.messages
    ), "Didn't get expected log message!"


@pytest.mark.parametrize("size", ["empty"])
def test_subset_size_invalid(real_psms, size, caplog):
    """
    Test that subset size being specified as None or out of bounds
    results in training on the entire set.
    """
    with pytest.raises(TypeError):
        sample(
            real_psms,
            subset_size=size,
            seed=0,  # force deterministic sampling for unit test
        )


def test_estimate_pi0(dataset_info):
    """
    Check that pi0 estimation is at least plausible in various cases.
    """
    dataset, dataset_kws = dataset_info

    score_col = dataset_kws["score_column"]
    desc = dataset_kws["desc"]

    seed = 0
    numpy.random.seed(seed)  # seed for crema

    # We could be more efficient and just run the pi0 method, but this
    # wrapper does all the heavy lifting to invoke crema correctly
    crema_pi0 = run_crema(dataset, score_col, desc, method="mixmax").pi0

    pi0 = estimate_pi0(dataset, score_column=score_col, desc=desc, seed=seed)

    np.testing.assert_allclose(
        pi0,
        crema_pi0,
        atol=0.0015,
        rtol=0.01,
        err_msg=f"Got {pi0:.03f}, expected {crema_pi0:.03f}",
    )


@pytest.mark.parametrize(
    ["subset_size_ratio"],
    [
        (0.99,),
        (0.90,),
        (0.80,),
        (0.75,),
        (0.67,),
        (0.50,),
        (0.33,),
        (0.25,),
        (0.10,),
        (0.05,),
        (0.01,),
    ],
)
def test_estimate_pi0_subset(dataset_info, subset_size_ratio):
    """
    Check that pi0 estimation is at least plausible at various subset sizes.
    """
    dataset, dataset_kws = dataset_info

    score_col = dataset_kws["score_column"]
    desc = dataset_kws["desc"]

    n = dataset.data.count()
    subset_size = int(subset_size_ratio * n)

    _logger.info("Dataset has %d PSMs", n)

    if subset_size >= n:
        pytest.skip(
            f"Subset size is too big: {subset_size} ({subset_size_ratio=})"
        )
    if subset_size < 20:
        pytest.skip(
            f"Subset size is too small: {subset_size} ({subset_size_ratio=})"
        )

    _logger.info("Using subset_size=%d", subset_size)

    seed = 0
    numpy.random.seed(seed)  # seed for crema

    # We could be more efficient and just run the pi0 method, but this
    # wrapper does all the heavy lifting to invoke crema correctly
    # Note: this on the WHOLE DATASET!
    crema_pi0 = run_crema(dataset, score_col, desc, method="mixmax").pi0

    # Compute an absolute error bound based on the ratio. The worst case
    # is biased sampling where we exclude only correct targets and nothing
    # else; assert we have (at most) 20% of the worst case; note that this
    # relies on the subset_size condition above, as estimates get significantly
    # noisier at small subset sizes.
    atol = (1 - subset_size_ratio) / 5
    _logger.info("Error bound for this size and ratio is +/- %.03f", atol)

    pi0 = estimate_pi0(
        dataset,
        subset_size=subset_size,
        score_column=score_col,
        desc=desc,
        seed=seed,
    )

    np.testing.assert_allclose(
        pi0,
        crema_pi0,
        atol=atol,
        rtol=0.01,  # rtol is added to atol; this allows 1% rounding error near the endpoint
        err_msg=f"Estimated {pi0:.03f} but expected {crema_pi0:.03f} to match Crema!",
    )


def assert_qvalue_properties(qvals):
    """Assumes sorted best-to-worst"""
    qvals = np.array(qvals)

    # q-values should be non-decreasing
    np.testing.assert_array_equal(qvals, np.sort(qvals))

    assert all(qvals >= 0)
    assert all(qvals <= 1)


def test_fdr_to_qvalue(spark_session):
    """Test convex hull method."""

    # Test convex propagation of all-zeroes
    fdrs = np.concatenate([np.full(15, 1.0), np.array([0.0])])
    df = spark_session.createDataFrame(pd.DataFrame(fdrs, columns=["fdr"]))
    res = select_fdr_from_qvalue_sorted(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    assert all(qvals == 0.0)
    assert_qvalue_properties(qvals)

    # Test all zeroes
    fdrs = np.zeros(16)
    df = spark_session.createDataFrame(pd.DataFrame(fdrs, columns=["fdr"]))
    res = select_fdr_from_qvalue_sorted(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    assert all(qvals == 0.0)
    assert_qvalue_properties(qvals)

    # Test step-up
    fdrs = np.concatenate([np.zeros(8), np.full(8, 1.0)])
    df = spark_session.createDataFrame(pd.DataFrame(fdrs, columns=["fdr"]))
    res = select_fdr_from_qvalue_sorted(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    np.testing.assert_array_equal(fdrs, qvals)
    assert_qvalue_properties(qvals)


def test_fdr_to_qvalue_unsorted(spark_session):
    """Test convex hull method."""

    # Test convex propagation of all-zeroes
    fdrs = np.concatenate([np.full(15, 1.0), np.array([0.0])])
    exp = np.zeros(16)
    frame = pd.DataFrame(
        np.array([fdrs, exp, -np.arange(0, len(fdrs))]).T,
        columns=["fdr", "exp", "score"],
    )
    frame = frame.sample(frac=1).reset_index(drop=True)
    print(frame)
    df = spark_session.createDataFrame(frame)
    res = select_fdr_from_qvalue_unsorted(
        df, fdr_col="fdr", score_col="score"
    ).toPandas()
    qvals = res["q-value"]
    assert_qvalue_properties(qvals)
    np.testing.assert_array_equal(qvals, res["exp"])

    # Test all zeroes
    fdrs = np.zeros(16)
    exp = np.zeros(16)
    frame = pd.DataFrame(
        np.array([fdrs, exp, -np.arange(0, len(fdrs))]).T,
        columns=["fdr", "exp", "score"],
    )
    frame = frame.sample(frac=1).reset_index(drop=True)
    df = spark_session.createDataFrame(frame)
    res = select_fdr_from_qvalue_unsorted(
        df, fdr_col="fdr", score_col="score"
    ).toPandas()
    qvals = res["q-value"]
    assert_qvalue_properties(qvals)
    np.testing.assert_array_equal(qvals, res["exp"])

    # Test step-up
    fdrs = np.concatenate([np.zeros(8), np.full(8, 1.0)])
    exp = fdrs
    frame = pd.DataFrame(
        np.array([fdrs, exp, -np.arange(0, len(fdrs))]).T,
        columns=["fdr", "exp", "score"],
    )
    frame = frame.sample(frac=1).reset_index(drop=True)
    df = spark_session.createDataFrame(frame)
    res = select_fdr_from_qvalue_unsorted(
        df, fdr_col="fdr", score_col="score"
    ).toPandas()
    qvals = res["q-value"]
    assert_qvalue_properties(qvals)
    np.testing.assert_array_equal(qvals, res["exp"])
