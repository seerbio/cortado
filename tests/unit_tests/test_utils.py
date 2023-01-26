"""
Unit tests for `cortado.utils`.
"""

import numpy as np
import pandas as pd

from cortado.utils import fdr_to_qvalue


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
    res = fdr_to_qvalue(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    assert all(qvals == 0.0)
    assert_qvalue_properties(qvals)

    # Test all zeroes
    fdrs = np.zeros(16)
    df = spark_session.createDataFrame(pd.DataFrame(fdrs, columns=["fdr"]))
    res = fdr_to_qvalue(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    assert all(qvals == 0.0)
    assert_qvalue_properties(qvals)

    # Test step-up
    fdrs = np.concatenate([np.zeros(8), np.full(8, 1.0)])
    df = spark_session.createDataFrame(pd.DataFrame(fdrs, columns=["fdr"]))
    res = fdr_to_qvalue(df, fdr_col="fdr")
    qvals = res.toPandas()["q-value"]
    np.testing.assert_array_equal(fdrs, qvals)
    assert_qvalue_properties(qvals)
