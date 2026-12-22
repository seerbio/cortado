import logging
import unittest

import numpy as np
from pyspark.sql import SparkSession, functions as fns
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)
from wheely.mammoth import ConfidenceDataset, PsmDataset
from wheely.mammoth.semantics import PEPTIDE_QVALUE, PSM_QVALUE

from cortado.backends.blocking import _harmonic_sum, _sigma_p_hat_range
from cortado.confidence import join_confidence_levels
from cortado.protein.scoring import score_proteins


def _reference_sigma_p_hat(
    a: int, n_z: int, n_w_le_z: float, pi0_v: float, pi1_v: float
) -> float:
    ks = np.arange(a + 1, a + n_z + 1, dtype=np.float64)
    est = (n_w_le_z - pi0_v * ks) / (pi1_v * ks)
    return float(np.clip(est, 0.0, 1.0).sum())


class TestCortado55Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("test-cortado-55")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        logging.getLogger("py4j").setLevel(logging.WARN)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_large_interval_harmonic_approximation_matches_exact(self):
        # Crosses the 1,000,000-term threshold and both clamp transitions (est >= 1 and est <= 0)
        pi0 = 0.6
        pi1 = 0.4
        n_w_le_z = 1_200_000.0
        # k_one_hi = 1,200,000; k_pos_hi = 2,000,000; span a+1..a+n_z = 1,000,001..2,500,000
        # Unclamped terms: 1,200,001..2,000,000? Make >1,000,000 unclamped terms:
        a = 1_000_000
        n_w_le_z = 1_500_000.0  # k_one_hi = 1,500,000; k_pos_hi = 2,500,000 -> 1,000,000 terms
        n_w_le_z = 1_800_000.0  # k_one_hi = 1,800,000; k_pos_hi = 3,000,000 -> 1,200,000 unclamped terms
        n_z = 2_400_000  # hi = 3,400,000 (covers below k_one_hi, full mid, above k_pos_hi)

        got = _sigma_p_hat_range(a, n_z, n_w_le_z, pi0, pi1)
        ref = _reference_sigma_p_hat(a, n_z, n_w_le_z, pi0, pi1)
        self.assertAlmostEqual(got, ref, delta=1e-6)

        # Boundary test starting right inside the unclamped region (no est>=1 clamp)
        got2 = _sigma_p_hat_range(1_900_000, 1_050_000, n_w_le_z, pi0, pi1)
        ref2 = _reference_sigma_p_hat(1_900_000, 1_050_000, n_w_le_z, pi0, pi1)
        self.assertAlmostEqual(got2, ref2, delta=1e-6)

        # Direct check on _harmonic_sum against numpy exact partial sum delta
        ks = np.arange(1_000_001, 2_050_001, dtype=np.float64)
        exact_diff = float((1.0 / ks).sum())
        approx_diff = _harmonic_sum(2_050_000) - _harmonic_sum(1_000_000)
        self.assertAlmostEqual(approx_diff, exact_diff, delta=1e-11)

    def test_join_confidence_levels_does_not_force_broadcast_by_default(self):
        psm_df = self.spark.createDataFrame(
            [("pepA", True, 0.01), ("pepB", True, 0.05)],
            schema=["peptide", "target", "qval"],
        )
        pep_df = self.spark.createDataFrame(
            [("pepA", True, 0.02), ("pepB", True, 0.03)],
            schema=["peptide", "target", "qval"],
        )
        psm_conf = ConfidenceDataset(
            psm_df,
            peptide_column="peptide",
            target_column="target",
            qvalue_column="qval",
            score_columns=[],
            spectrum_columns=[],
            semantics={"qval": PSM_QVALUE},
        )
        pep_conf = ConfidenceDataset(
            pep_df,
            peptide_column="peptide",
            target_column="target",
            qvalue_column="qval",
            score_columns=[],
            spectrum_columns=[],
            semantics={"qval": PEPTIDE_QVALUE},
        )

        # Default: no ResolvedHint(broadcast) in analyzed plan
        default_res = join_confidence_levels(
            [psm_conf, pep_conf], ["psm", "peptide"]
        )
        default_plan = (
            default_res.data._jdf.queryExecution().analyzed().toString()
        )
        self.assertNotIn("ResolvedHint", default_plan)

        # Opt-in: explicit broadcast hint applied
        bcast_res = join_confidence_levels(
            [psm_conf, pep_conf], ["psm", "peptide"], broadcast_pep_conf=True
        )
        bcast_plan = bcast_res.data._jdf.queryExecution().analyzed().toString()
        self.assertIn("ResolvedHint", bcast_plan)

        rows = {
            r["peptide"]: r["combined-qvalue"]
            for r in default_res.data.collect()
        }
        self.assertAlmostEqual(rows["pepA"], 0.02)
        self.assertAlmostEqual(rows["pepB"], 0.05)

    def test_score_proteins_preserves_computed_score_expression(self):
        schema = StructType(
            [
                StructField("protein", StringType(), True),
                StructField("peptide", StringType(), True),
                StructField("charge", IntegerType(), True),
                StructField("target", BooleanType(), True),
                StructField("score", DoubleType(), True),
            ]
        )
        df = self.spark.createDataFrame(
            [
                ("P1", "pepA", 2, True, 2.0),
                ("P1", "pepB", 2, True, 4.0),
                ("P2", "pepC", 2, False, 1.0),
            ],
            schema=schema,
        )
        dset = PsmDataset(
            df,
            protein_column="protein",
            protein_delim=";",
            peptide_column="peptide",
            charge_column="charge",
            target_column="target",
            score_columns=["score"],
            spectrum_columns=[],
        )

        expr = fns.col("score") + fns.lit(1.0)
        res = score_proteins(
            dset, rollup_level="peptide", score_column=expr, desc=False
        )
        rows = {r["protein"]: r.asDict() for r in res.data.collect()}
        expected_col = f"max_{df.select(expr).columns[0]}"
        self.assertIn(expected_col, rows["P1"])
        self.assertAlmostEqual(rows["P1"][expected_col], 5.0)
        self.assertAlmostEqual(rows["P2"][expected_col], 2.0)

        # Also test aliased expression overriding an existing column name
        aliased = (fns.col("score") * fns.lit(2.0)).alias("score")
        res2 = score_proteins(
            dset, rollup_level="peptide", score_column=aliased, desc=False
        )
        rows2 = {r["protein"]: r.asDict() for r in res2.data.collect()}
        self.assertAlmostEqual(rows2["P1"]["max_score"], 8.0)

        # Colliding alias with structural metadata column must raise ValueError
        for bad_alias in ("protein", "peptide", "charge", "target"):
            with self.assertRaises(ValueError):
                score_proteins(
                    dset,
                    rollup_level="peptide",
                    score_column=fns.col("score").alias(bad_alias),
                    desc=False,
                )

    def test_score_proteins_allows_confidence_columns_and_default_path(self):
        schema = StructType(
            [
                StructField("protein", StringType(), True),
                StructField("peptide", StringType(), True),
                StructField("charge", IntegerType(), True),
                StructField("target", BooleanType(), True),
                StructField("qval", DoubleType(), True),
                StructField("errprob", DoubleType(), True),
            ]
        )
        df = self.spark.createDataFrame(
            [
                ("P1", "pepA", 2, True, 0.01, 0.05),
                ("P1", "pepA", 2, True, 0.20, 0.50),
                ("P2", "pepB", 2, False, 0.40, 0.80),
            ],
            schema=schema,
        )
        cdset = ConfidenceDataset(
            df,
            protein_column="protein",
            protein_delim=";",
            peptide_column="peptide",
            charge_column="charge",
            target_column="target",
            qvalue_column="qval",
            errprob_column="errprob",
            score_columns=[],
            spectrum_columns=[],
        )

        # Default ConfidenceDataset path (score_column=None -> dset.qvalues)
        res_def = score_proteins(cdset, rollup_level="peptide")
        rows_def = {r["protein"]: r.asDict() for r in res_def.data.collect()}
        self.assertAlmostEqual(rows_def["P1"]["min_qvalue"], 0.01)
        self.assertAlmostEqual(rows_def["P1"]["min_errprob"], 0.05)

        # Explicit errprob ranking
        res_err = score_proteins(
            cdset, rollup_level="peptide", score_column="errprob", desc=True
        )
        rows_err = {r["protein"]: r.asDict() for r in res_err.data.collect()}
        self.assertAlmostEqual(rows_err["P1"]["min_errprob"], 0.05)

        # Computed expression aliased to qval must not overwrite original qval
        res_alias = score_proteins(
            cdset,
            rollup_level="peptide",
            score_column=(fns.lit(1.0) - fns.col("qval")).alias("qval"),
            desc=False,
        )
        rows_alias = {
            r["protein"]: r.asDict() for r in res_alias.data.collect()
        }
        self.assertAlmostEqual(rows_alias["P1"]["min_qvalue"], 0.01)

    def test_harmonic_sum_exact_for_small_endpoints(self):
        # Verify exactness for small n where asymptotic Euler-Maclaurin has >1e-5 error
        for n in (1, 2, 5, 10, 50, 999):
            expected = float(
                np.sum(1.0 / np.arange(1, n + 1, dtype=np.float64))
            )
            self.assertAlmostEqual(_harmonic_sum(n), expected, delta=1e-14)

    def test_small_pi1_avoids_cancellation_and_matches_exact(self):
        # Small pi1_v would cancel two large terms in the harmonic shortcut;
        # verify exact-loop fallback matches numpy and never goes negative.
        pi0 = 0.9999
        pi1 = 1.0 - pi0
        n_w_le_z = 2_000_000.0
        a = 2_000_000
        n_z = 1_200_000
        got = _sigma_p_hat_range(a, n_z, n_w_le_z, pi0, pi1)
        ref = _reference_sigma_p_hat(a, n_z, n_w_le_z, pi0, pi1)
        self.assertGreaterEqual(got, 0.0)
        self.assertAlmostEqual(got, ref, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
