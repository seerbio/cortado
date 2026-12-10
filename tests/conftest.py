"""Fixtures that are used in multiple tests"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession, functions as fns

from wheely.mammoth import PsmDataset
from wheely.mammoth.spectra import PrecursorDatasetBase


def quiet_py4j():
    """Suppress spark logging for the test context."""
    logger = logging.getLogger("py4j")
    logger.setLevel(logging.WARN)


@pytest.fixture(
    scope="session",
    params=[
        pytest.param(("local[2]", True), id="local"),
        pytest.param(("local-cluster[2,1,512]", True), id="cluster-aqe"),
        pytest.param(("local-cluster[2,1,512]", False), id="cluster-no-aqe"),
    ],
)
def spark_session(request):
    """Fixture for creating a spark context."""

    master, aqe = request.param
    spark = (
        SparkSession.builder.master(master)
        # .config('spark.jars.packages', 'com.databricks:spark-avro_2.11:3.0.1')
        .appName("pytest-pyspark-local-testing")
        .config("spark.executor.memory", "512m")
        .config("spark.executor.cores", "1")
        .config("spark.cores.max", "2")
        .config("spark.sql.adaptive.enabled", str(aqe).lower())
        # .enableHiveSupport()
        .getOrCreate()
    )
    request.addfinalizer(lambda: spark.stop())

    quiet_py4j()
    return spark


@pytest.fixture(
    params=[
        ("simple_psms", dict(score_column="x", desc=False)),
        ("multifile_psms", dict(score_column="x", desc=False)),
        ("real_psms", dict(score_column="xCorrModel", desc=False)),
        ("multifile_real_psms", dict(score_column="xCorrModel", desc=False)),
        (
            "multifile_real_psms_precursors",
            dict(score_column="xCorrModel", desc=False),
        ),
        ("noprotein_real_psms", dict(score_column="xCorrModel", desc=False)),
        ("asc_psms", dict(desc=False)),
        ("desc_psms", dict(desc=True)),
    ]
)
def dataset_info(request, spark_session):
    fixture, kwargs = request.param
    dataset = request.getfixturevalue(fixture)

    if "score_column" not in kwargs:
        kwargs["score_column"] = dataset.score_columns[0]
    else:
        score_column = kwargs["score_column"]
        assert (
            score_column in dataset.score_columns
        ), f"No {score_column=} in {dataset.score_columns}"

    return dataset, kwargs


@pytest.fixture
def basic_crux_df():
    """A simple crux-like dataframe"""
    df = pd.DataFrame(
        [
            ["f1", 1, 10, 0.7, "APPLE", "target", 0.7, "p1", "APPLE"],
            ["f1", 2, 20, 0.4, "ANANAB", "decoy", 0.1, "p2", "BANANA"],
            ["f1", 3, 30, 0.1, "CHERRY", "target", 0.2, "p3", "CHERRY"],
            ["f1", 4, 40, 0.55, "DURIAN", "target", 0.8, "p4", "DURIAN"],
            ["f1", 5, 50, 0.25, "EGGPLANT", "target", 0.25, "p5", "EGGPLANT"],
            ["f1", 1, 10, 0.6, "FIG", "target", 0.6, "p6", "FIG"],
            ["f1", 2, 20, 0.2, "GARPE", "decoy", 0.2, "p7", "GRAPE"],
            ["f1", 3, 30, 0.7, "HEONDEYW", "decoy", 0.4, "p8", "HONEYDEW"],
            ["f1", 4, 40, 0.56, "ICE", "target", 0.56, "p9", "ICE"],
            ["f1", 5, 50, 0.3, "JMA", "decoy", 0.3, "p10", "JAM"],
        ],
        columns=[
            "file",
            "scan",
            "spectrum precursor m/z",
            "combined p-value",
            "sequence",
            "target/decoy",
            "x",
            "protein id",
            "original target sequence",
        ],
    )
    return df


@pytest.fixture
def multifile_crux_df(basic_crux_df):
    """Synthesize a dataset with multiple files"""

    file2_df = basic_crux_df.copy()
    file2_df["file"] = "f2"

    # Shuffle the scores for the second file
    rand = np.random.RandomState(0)  # use deterministic seed
    file2_df["x"] = rand.permutation(basic_crux_df["x"].values)

    # This shuffle really messes up the target-decoy stats, so
    # to restore the balance we just slightly penalize the decoys.
    # This totally messes up the distributions between the files
    # but that's not critical for testing.
    file2_df["x"] = file2_df["x"] - (0.25 + rand.randn(len(file2_df))) * (
        file2_df["target/decoy"] == "decoy"
    )

    return pd.concat(
        [basic_crux_df, file2_df],
        axis="index",
    )


@pytest.fixture
def basic_crux_spark_df(spark_session, basic_crux_df):
    """A simple Spark dataframe of PSMs"""
    df = basic_crux_df
    df["target"] = df["target/decoy"].replace({"target": True, "decoy": False})
    df = df.drop(columns="target/decoy")

    return spark_session.createDataFrame(df)


@pytest.fixture
def simple_psms(basic_crux_spark_df):
    return PsmDataset(
        psms=basic_crux_spark_df,
        target_column="target",
        spectrum_columns=["scan", "spectrum precursor m/z"],
        score_columns=["combined p-value", "x"],
        peptide_column="sequence",
        protein_column="protein id",
        protein_delim=",",
    )


@pytest.fixture
def multifile_psms(spark_session, multifile_crux_df):
    """PsmDataset containing multiple files"""
    df = multifile_crux_df
    df["target"] = df["target/decoy"].replace({"target": True, "decoy": False})
    df = df.drop(columns="target/decoy")

    return PsmDataset(
        psms=spark_session.createDataFrame(df),
        target_column="target",
        spectrum_columns=["file", "scan", "spectrum precursor m/z"],
        score_columns=["combined p-value", "x"],
        peptide_column="sequence",
        protein_column="protein id",
        protein_delim=",",
    )


@pytest.fixture
def real_tsv():
    """Return a PSM table from EncyclopeDIA"""
    return Path("data/2017dec27_overlap_dia_6b_rep1_604to616.dia.features.txt")


@pytest.fixture
def real_spark_df(spark_session, real_tsv):
    """Return a PSM table from EncyclopeDIA as a Spark dataframe"""
    # Read data with Spark
    df = spark_session.read.format("csv").load(
        str(real_tsv), sep="\t", header=True, inferSchema=True
    )

    # Compute decoy flag as boolean
    return df.withColumn("target", df.TD == 1)


@pytest.fixture
def real_psms(real_spark_df):
    """PsmDataset containing real data from a single file"""
    return PsmDataset(
        real_spark_df,
        target_column="target",
        spectrum_columns=["id"],
        score_columns=(
            "primary	xCorrLib	xCorrModel	LogDotProduct	logWeightedDotProduct	sumOfSquaredErrors	weightedSumOfSquaredErrors	numberOfMatchingPeaks	numberOfMatchingPeaksAboveThreshold	averageAbsFragmentDeltaMass	averageFragmentDeltaMasses	isotopeDotProduct	averageAbsParentDeltaMass	averageParentDeltaMass	eValue	deltaRT	numMissedCleavage".split(
                "\t"
            )
        ),
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )


@pytest.fixture
def multifile_real_df(spark_session, real_spark_df):
    """Synthesize a dataset with multiple files from real EncyclopeDIA results"""
    file1_df = real_spark_df.toPandas()
    file2_df = file1_df.copy()
    file2_df["id"] = "DUPE_" + file1_df["id"]

    # Shuffle the scores for the second file.
    # This probably nukes all target-decoy separation but that's OK
    # for testing so long as there's enough separation in the other
    # file's data to avoid the singular (pi0=1.0) case.
    rand = np.random.RandomState(0)  # use deterministic seed
    file2_df["primary"] = rand.permutation(file1_df["primary"].values)

    pdf = pd.concat(
        [file1_df, file2_df],
        axis="index",
    )
    return spark_session.createDataFrame(pdf)


@pytest.fixture
def multifile_real_psms(multifile_real_df):
    """PsmDataset containing "real" data from multiple files"""
    return PsmDataset(
        multifile_real_df,
        target_column="target",
        spectrum_columns=["id"],
        score_columns=(
            "primary	xCorrLib	xCorrModel	LogDotProduct	logWeightedDotProduct	sumOfSquaredErrors	weightedSumOfSquaredErrors	numberOfMatchingPeaks	numberOfMatchingPeaksAboveThreshold	averageAbsFragmentDeltaMass	averageFragmentDeltaMasses	isotopeDotProduct	averageAbsParentDeltaMass	averageParentDeltaMass	eValue	deltaRT	numMissedCleavage".split(
                "\t"
            )
        ),
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )


@pytest.fixture
def multifile_real_psms_precursors(multifile_real_df):
    """PrecursorDataset containing "real" data from multiple files"""

    class PrecursorDataset(PrecursorDatasetBase, PsmDataset):
        def __init__(
            self,
            psms,
            mz_column,
            rt_column,
            charge_column,
            target_column,
            spectrum_columns,
            score_columns,
            peptide_column,
            protein_column=None,
            protein_delim=None,
            **kwargs,
        ):
            PrecursorDatasetBase.__init__(
                self,
                psms,
                spectrum_columns=spectrum_columns,
                mz_column=mz_column,
                rt_column=rt_column,
                charge_column=charge_column,
            )
            PsmDataset.__init__(
                self,
                psms,
                target_column=target_column,
                spectrum_columns=spectrum_columns,
                score_columns=score_columns,
                peptide_column=peptide_column,
                charge_column=charge_column,
                protein_column=protein_column,
                protein_delim=protein_delim,
                **kwargs,
            )

        def with_data(self, psms, **kwargs):
            return PrecursorDataset(
                psms,
                **dict(
                    dict(
                        mz_column=self.mz_column,
                        rt_column=self.rt_column,
                        charge_column=self.charge_column,
                        target_column=self.target_column,
                        spectrum_columns=self.spectrum_columns,
                        score_columns=self.score_columns,
                        peptide_column=self.peptide_column,
                        protein_column=self.protein_column,
                        protein_delim=self.protein_delim,
                    ),
                    **kwargs,
                ),
            )

    return PrecursorDataset(
        multifile_real_df.withColumns(
            {
                "charge": fns.regexp_extract("id", r"\+(\d+)$", 1).astype(
                    "int"
                ),
            }
        ),
        mz_column="precursorMz",
        rt_column="RTinMin",
        charge_column="charge",
        target_column="target",
        spectrum_columns=["id"],
        score_columns=(
            "primary	xCorrLib	xCorrModel	LogDotProduct	logWeightedDotProduct	sumOfSquaredErrors	weightedSumOfSquaredErrors	numberOfMatchingPeaks	numberOfMatchingPeaksAboveThreshold	averageAbsFragmentDeltaMass	averageFragmentDeltaMasses	isotopeDotProduct	averageAbsParentDeltaMass	averageParentDeltaMass	eValue	deltaRT	numMissedCleavage".split(
                "\t"
            )
        ),
        peptide_column="sequence",
        protein_column="protein",
        protein_delim=";",
    )


@pytest.fixture
def noprotein_real_psms(real_psms):
    """PsmDataset containing real data but no protein info"""
    return real_psms.with_data(
        real_psms.data.drop(real_psms.protein_column),
        protein_column=None,
        protein_delim=None,
    )


@pytest.fixture
def asc_scores():
    """Array of (score, target) pairs where target scores are, on average, higher"""
    rand = np.random.RandomState(0)

    return [(s, True) for s in rand.randn(16)] + [
        (s, False) for s in (rand.randn(16) - 1)
    ]


@pytest.fixture
def asc_psms(asc_scores, spark_session) -> PsmDataset:
    """PsmDataset where targets have higher scores than decoys"""
    df = pd.DataFrame(
        [
            {"score": s, "tgt": t, "spec": i, "pep": i, "prot": ""}
            for (i, (s, t)) in enumerate(asc_scores)
        ]
    )

    assert (
        df[df["tgt"]]["score"].mean() > df[~df["tgt"]]["score"].mean()
    ), "Scores are not ascending!!"

    return PsmDataset(
        spark_session.createDataFrame(df),
        target_column="tgt",
        spectrum_columns="spec",
        score_columns="score",
        peptide_column="pep",
        protein_column="prot",
        protein_delim=";",
    )


@pytest.fixture
def desc_psms(asc_scores, spark_session) -> PsmDataset:
    """PsmDataset where targets have lower scores than decoys"""
    df = pd.DataFrame(
        [
            {"score": -s, "tgt": t, "spec": i, "pep": i, "prot": ""}
            for (i, (s, t)) in enumerate(asc_scores)
        ]
    )

    assert (
        df[df["tgt"]]["score"].mean() < df[~df["tgt"]]["score"].mean()
    ), "Scores are not descending!!"

    return PsmDataset(
        spark_session.createDataFrame(df),
        target_column="tgt",
        spectrum_columns="spec",
        score_columns="score",
        peptide_column="pep",
        protein_column="prot",
        protein_delim=";",
    )


@pytest.fixture
def bad_tgts(spark_session) -> PsmDataset:
    """
    PsmDataset (ascending score) with some very bad targets.

    This can trigger some corner cases but violates assumptions
    of some FDR methods, as it's assumed that incorrect targets
    should have the same distribution of scores as decoys.
    """
    rand = np.random.RandomState(0)

    scores = (
        [(s, True) for s in rand.randn(16)]
        + [(s, False) for s in (rand.randn(32) - 2)]
        + [(s, True) for s in (rand.randn(16) - 4)]
    )

    df = pd.DataFrame(
        [
            {"score": s, "tgt": t, "spec": i, "pep": i, "prot": ""}
            for (i, (s, t)) in enumerate(scores)
        ]
    )

    assert (
        df[df["tgt"]]["score"].mean() > df[~df["tgt"]]["score"].mean()
    ), "Scores are not ascending!!"

    return PsmDataset(
        spark_session.createDataFrame(df),
        target_column="tgt",
        spectrum_columns="spec",
        score_columns="score",
        peptide_column="pep",
        protein_column="prot",
        protein_delim=";",
    )
