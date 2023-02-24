"""
`test_spark`: test native Spark impl.
"""

import numpy as np
import pandas as pd
import pyspark.sql
import pytest

from crema.qvalues import _fdr2qvalue

from cortado.backends.crema import run_crema
from cortado.backends.spark import (
    compute_mixmax_fdr_spark_blocking,
    compute_mixmax_spark_blocking_local,
    fdr_bounds_to_qvalues,
)


# TODO: test pi0 estimation


@pytest.mark.parametrize(
    ["data_fixture", "score_col"],
    [
        ("simple_psms", "x"),
    ],
)
def test_crema_mixmax_reference(request, data_fixture, score_col):
    """
    Test that `crema` as a "reference" implementation in one specific
    case that gives issues with both our "blocking" implementations.

    This test primarily consists of a hand-written, vectorized (but inefficient)
    Pandas implementation of MixMax which is compared with Crema.
    """
    data = request.getfixturevalue(data_fixture)

    # score is _increasing_
    data_df = data.data.toPandas().sort_values(score_col, ascending=False)

    exp = run_crema(data, score_col, False, method="mixmax")
    pi0 = exp.pi0
    print(f"crema gave {pi0=}")

    data_df = data_df.assign(
        **{
            "n_w_ge": data_df[score_col].apply(
                lambda s: data_df.loc[
                    data_df[score_col] >= s, data.target_column
                ].sum()
            ),
            "n_z_ge": data_df[score_col].apply(
                lambda s: (
                    ~data_df.loc[data_df[score_col] >= s, data.target_column]
                ).sum()
            ),
            "n_w_le": data_df[score_col].apply(
                lambda s: data_df.loc[
                    data_df[score_col] <= s, data.target_column
                ].sum()
            ),
            "n_z_le": data_df[score_col].apply(
                lambda s: (
                    ~data_df.loc[data_df[score_col] <= s, data.target_column]
                ).sum()
            ),
        }
    )
    data_df = data_df.assign(
        **{
            "p_hat": (~data_df[data.target_column])
            * np.maximum(
                0.0,
                np.minimum(
                    1.0,
                    (data_df["n_w_le"] - pi0 * data_df["n_z_le"])
                    / ((1 - pi0) * data_df["n_z_le"]),
                ),
            ),
        }
    )
    data_df = data_df.assign(
        **{
            "e1_cum": (data_df["p_hat"] * (1 - pi0)).cumsum(),
        }
    )
    data_df = data_df.assign(
        **{
            "fdr": (pi0 * data_df["n_z_ge"] + data_df["e1_cum"])
            / data_df["n_w_ge"],
        }
    )
    print(data_df)

    exp_df = exp.data.toPandas().assign(**{})
    print(exp_df)

    np.testing.assert_allclose(
        exp_df["q-value"],
        _fdr2qvalue(
            *[
                data_df.loc[data_df[data.target_column], c].to_numpy()[::-1]
                for c in [score_col, "fdr"]
            ]
        )[::-1],
        atol=0.0001,
    )


@pytest.mark.parametrize(
    ["data_fixture", "score_col"],
    [
        ("simple_psms", "x"),
        ("asc_psms", "score"),
        ("real_psms", "primary"),
    ],
)
@pytest.mark.parametrize(
    ["num_blocks"],
    [(x,) for x in [2, 8, 128, 2048]],
)
@pytest.mark.parametrize(
    ["fn"],
    [
        (compute_mixmax_fdr_spark_blocking,),
        (compute_mixmax_spark_blocking_local,),
    ],
)
def test_spark_blocking_mixmax(
    request, data_fixture, score_col, num_blocks, fn
):
    """
    Test that Spark mixmax impl is consistent with `crema`.
    Does NOT test pi0 estimation!!
    """
    data = request.getfixturevalue(data_fixture)

    exp = run_crema(data, score_col, False, method="mixmax")
    exp_df = exp.data.toPandas()

    crema_pi0 = exp.pi0

    # Run underlying FDR algorithm with crema's pi0 estimate
    print(f"Running Spark mixmax with pi0 == {crema_pi0 :.03f}")
    fdrs: pyspark.sql.DataFrame = fn(
        dataset=data,
        score_column=score_col,
        desc=False,
        pi0=crema_pi0,
        num_blocks=num_blocks,
    )

    fdrs.explain(mode="formatted")

    with pd.option_context("display.max_columns", None):
        print(fdrs.toPandas())

    if "q-value" not in fdrs.columns:
        # Compute convex hulls
        qvals = fdr_bounds_to_qvalues(
            fdrs, score_column=score_col, target_column=data.target_column
        ).toPandas()
    else:
        qvals = (
            fdrs.filter(getattr(fdrs, data.target_column))
            .sort(
                # non-descending score best to worst
                getattr(fdrs, score_col).desc()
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
                        exp_df["q-value"], qvals["q-value_lwr"], atol=0.0001
                    )
                )
                & (
                    (exp_df["q-value"] <= qvals["q-value"])
                    | np.isclose(
                        exp_df["q-value"], qvals["q-value"], atol=0.0001
                    )
                )
            )
        ]
    )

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
            | np.isclose(exp_df["q-value"], qvals["q-value_lwr"], atol=0.0001)
        )
        & (
            (exp_df["q-value"] <= qvals["q-value"])
            | np.isclose(exp_df["q-value"], qvals["q-value"], atol=0.0001)
        )
    ), "Spark impl. returned q-value conf. interval that doesn't cover crema's result!"
