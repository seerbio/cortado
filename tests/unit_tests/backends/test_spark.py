"""
`test_spark`: test native Spark impl.
"""

import numpy as np
import pandas as pd
import pytest

from cortado.backends.crema import run_crema
from cortado.backends.spark import compute_mixmax_fdr
from cortado.utils import fdr_to_qvalue


# TODO: test pi0 estimation


@pytest.mark.parametrize(
    ["data_fixture", "score_col"],
    [
        ("simple_psms", "x"),
        ("asc_psms", "score"),
        ("real_psms", "primary"),
    ],
)
def test_spark_mixmax(request, data_fixture, score_col):
    """
    Test that Spark mixmax impl is consistent with `crema`.
    Does NOT test pi0 estimation!!
    """
    data = request.getfixturevalue(data_fixture)

    exp = run_crema(data, score_col, False, method="mixmax")
    crema_pi0 = exp[0]

    # Run underlying FDR algorithm with crema's pi0 estimate
    print(f"Running Spark mixmax with pi0 == {crema_pi0 :.03f}")
    fdrs = compute_mixmax_fdr(data, score_col, False, crema_pi0, num_blocks=8)

    fdrs.explain(mode="formatted")

    with pd.option_context("display.max_columns", None):
        print(fdrs.toPandas())

    # Compute convex hull
    qvals = fdr_to_qvalue(
        fdrs.filter(fdrs[data.target_column]), "fdr"
    ).toPandas()

    print(
        pd.concat(
            [
                exp[1][[score_col, "q-value"]].reset_index(),
                qvals[[score_col, "q-value"]].reset_index(),
            ],
            axis="columns",
            ignore_index=True,
        )
    )

    np.testing.assert_allclose(
        exp[1][score_col],
        qvals[score_col],
        atol=0.0005,  # 0.05% absolute tolerance
        err_msg="Score arrays differed",
    )
    np.testing.assert_allclose(
        exp[1]["q-value"],
        qvals["q-value"],
        atol=0.0005,  # 0.05% absolute tolerance
        err_msg="q-value arrays differed",
    )
