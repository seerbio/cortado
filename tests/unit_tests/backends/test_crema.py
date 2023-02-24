"""
Tests for the `crema` backend
"""

import pytest

import numpy as np
from wheely.mammoth import ConfidenceDataset

from crema.qvalues import _fdr2qvalue

from cortado.backends.crema import run_crema


@pytest.mark.parametrize(
    ["data_fixture", "score_col", "desc"],
    [
        ("simple_psms", "x", False),
    ],
)
def test_crema_mixmax_reference(request, data_fixture, score_col, desc):
    """
    Test that `crema` as a "reference" implementation.

    This test primarily consists of a hand-written, vectorized (but inefficient)
    Pandas implementation of MixMax which is compared with Crema. The implementation
    is loosely related to reference pseudocode in the paper, but draws from crema's
    approach and the pure-spark implementation, with the goal of being simple to
    verify and understand. NOTE: this uses the Spark implementation's approach of
    sorting best-to-worst, rather than the pseudocode/crema convention (worst-to-best).
    """
    data = request.getfixturevalue(data_fixture)

    # Sort best-to-worst
    data_df = data.data.toPandas().sort_values(score_col, ascending=desc)

    exp = run_crema(data, score_col, desc, method="mixmax")
    pi0 = exp.pi0
    print(f"crema gave {pi0=}")

    data_df = data_df.assign(
        **{
            "n_w_ge": data_df[score_col].apply(
                lambda s: (
                    (data_df[score_col] >= s) & data_df[data.target_column]
                ).sum()
            ),
            "n_z_ge": data_df[score_col].apply(
                lambda s: (
                    (data_df[score_col] >= s) & ~data_df[data.target_column]
                ).sum()
            ),
            "n_w_le": data_df[score_col].apply(
                lambda s: (
                    (data_df[score_col] <= s) & data_df[data.target_column]
                ).sum()
            ),
            "n_z_le": data_df[score_col].apply(
                lambda s: (
                    (data_df[score_col] <= s) & ~data_df[data.target_column]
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
