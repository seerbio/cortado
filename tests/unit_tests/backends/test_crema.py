"""
test_crema: specific tests for crema backend
"""

import numpy as np
import pytest
from pyspark.sql import functions as fns

from cortado.backends.crema import run_crema
from crema.qvalues import _fdr2qvalue
from wheely.mammoth import PsmDataset


def test_crema_duplicate_rows(simple_psms):
    data = simple_psms.data
    duplicate = (
        data.filter(simple_psms.targets).orderBy(simple_psms.peptides).limit(1)
    )
    dataset = simple_psms.with_data(data.unionByName(duplicate))

    result = run_crema(dataset, score_column="x").data
    expected = dataset.data.filter(dataset.targets)
    actual = result.select(*data.columns)

    assert actual.exceptAll(expected).count() == 0
    assert expected.exceptAll(actual).count() == 0
    assert result.filter(fns.col("q-value").isNull()).count() == 0


def test_crema_mixmax_reference(dataset_info):
    """
    Test that `crema` can serve reliably as a "reference" implementation.

    This test primarily consists of a hand-written, vectorized (but inefficient)
    Pandas implementation of MixMax which is compared with crema. The implementation
    is loosely related to reference pseudocode in the paper, but draws from crema's
    approach and the pure-spark implementation, with the goal of being simple to
    verify and understand. NOTE: this uses the Spark implementation's approach of
    sorting best-to-worst, rather than the pseudocode/crema convention (worst-to-best).
    """
    dataset, dataset_kws = dataset_info

    score_col = dataset_kws["score_column"]
    desc = dataset_kws["desc"]

    target_column = dataset.target_column

    crema_res = run_crema(dataset, method="mixmax", **dataset_kws)
    pi0 = crema_res.pi0
    print(f"crema gave {pi0=}")

    assert 0 < pi0 < 1, f"Invalid pi0 from crema: {pi0}"

    # Sort best-to-worst, decoys first. Ensuring decoys are visited first is
    # important to correctly handle tied scores!
    data_df = dataset.data.toPandas().sort_values(
        [score_col, target_column], ascending=[desc, True]
    )

    score_vec = -data_df[score_col] if desc else data_df[score_col]

    data_df = data_df.assign(
        **{
            "n_w_ge": score_vec.apply(
                lambda s: ((score_vec >= s) & data_df[target_column]).sum()
            ),
            "n_z_ge": score_vec.apply(
                lambda s: ((score_vec >= s) & ~data_df[target_column]).sum()
            ),
            "n_w_le": score_vec.apply(
                lambda s: ((score_vec <= s) & data_df[target_column]).sum()
            ),
            "n_z_le": score_vec.apply(
                lambda s: ((score_vec <= s) & ~data_df[target_column]).sum()
            ),
        }
    )
    data_df = data_df.assign(
        **{
            "p_hat": (~data_df[target_column])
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
            "fdr": np.maximum(
                0.0,
                np.minimum(
                    1.0,
                    (pi0 * data_df["n_z_ge"] + data_df["e1_cum"])
                    / data_df["n_w_ge"],
                ),
            ),
        }
    )

    print("\nReference results:")
    print(data_df)

    res_df = crema_res.data.toPandas().sort_values(
        [score_col, target_column], ascending=[desc, True]
    )

    res_df = res_df.loc[res_df[target_column]].assign(
        **{
            "expected q-value": _fdr2qvalue(
                *[
                    data_df.loc[data_df[target_column], c].to_numpy()[::-1]
                    for c in [score_col, "fdr"]
                ]
            )[::-1]
        }
    )
    print("\nCrema results:")
    print(res_df)

    np.testing.assert_allclose(
        res_df["q-value"],
        res_df["expected q-value"],
        atol=0.0001,
    )


@pytest.mark.parametrize(
    "field",
    [
        "score_columns",
        "spectrum_columns",
        "target_column",
        "peptide_column",
        "protein_column",
    ],
)
def test_crema_dupe_cols(simple_psms: PsmDataset, field):
    """
    Test that the crema backend handles a score column name
    that's also in various dataset fields.
    """
    score_column = getattr(simple_psms, field)

    try:
        assert not isinstance(score_column, str)
        score_column = next(iter(score_column))
    except (AssertionError, TypeError):
        pass

    run_crema(
        simple_psms,
        score_column=score_column,
    )
