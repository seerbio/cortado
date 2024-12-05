"""
Estimate FDR by collecting results on a single node and running `crema <https://github.com/Noble-Lab/crema>`_.
"""

import logging as _logging

import pandas as _pd
from pyspark.sql.functions import col as _col

from crema.qvalues import mixmax as _mixmax
from wheely.mammoth import ConfidenceDataset as _ConfidenceDataset
from wheely.mammoth import PsmDataset as _PsmDataset

_logger = _logging.getLogger(__name__)


def run_crema(
    dataset: _PsmDataset, score_column: str, desc=False, **kwargs
) -> _ConfidenceDataset:
    """
    Estimate FDR by collecting results on a single node and running ``crema``

    To use this backend for FDR estimation, use::

        backend = "crema"

    For more information see `crema <https://github.com/Noble-Lab/crema>`_.

    Parameters
    ----------
    dataset : PsmDataset
        The set of PSMs whose confidence will be estimated.
    score_column : str
        The column that will be used to order PSMs.
    desc : bool, optional
        True if lower scores indicate higher-quality PSMs.
    method : One of ``{"mixmax"}``, optional
        The Crema implementation used to estimate FDR. Currently only ``mixmax`` is supported.

    Returns
    -------
    out : wheely.mammoth.ConfidenceDataset
        A dataset with ``qvalue_column`` and ``pi0`` estimates
    """
    method = kwargs.pop("method", "mixmax")

    assert (
        not kwargs.keys()
    ), f"Got unexpected keyword argument(s): {list(kwargs.keys())}"

    if method != "mixmax":
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "mixmax" method is supported!'
        )

    data = dataset.data

    rows = data.count()
    if rows > 1000000:
        _logger.warning(
            "Attempting to process %d rows with `crema`; this is not recommended!",
            rows,
        )
    tgt_column = dataset.target_column

    join_columns = list(
        set(
            [
                tgt_column,
                dataset.peptide_column,
                *dataset.spectrum_columns,
                *(c for c in [dataset.charge_column] if c is not None),
            ]
        )
    )

    columns = {
        *join_columns,
        score_column,
    }
    assert (
        "__score" not in columns
    ), 'Dataset used reserved column name "__score"!'

    # Frame of sorted (score, target) pairs.
    # qvalues.py::mixmax expected combined_sorted scores
    # to be sorted from best to worst, but requires descending
    # scores to be transformed; it's easiest to do that here.
    score_tgt = data.select(
        [
            *columns,
            (_col(score_column) if not desc else (-_col(score_column))).alias(
                "__score"
            ),
        ]
    ).sort("__score", ascending=False)

    # Now collect the data into a local frame, which will be entirely stored in _driver memory_!
    score_tgt_df = score_tgt.toPandas()

    # Build transformed arrays that will be passed to the backend

    score = score_tgt_df["__score"].to_numpy()
    tgt = score_tgt_df[tgt_column].astype(bool)

    # qvalues.py::calculate_mixmax_qval expects target scores
    # and decoy scores to be sorted from worst to best
    tgt_scores = score_tgt_df[tgt]["__score"].to_numpy()[::-1]
    dec_scores = score_tgt_df[~tgt]["__score"].to_numpy()[::-1]

    pi0, qvals = _mixmax(tgt_scores, dec_scores, score, tgt.to_numpy())

    assert (
        len(qvals) == tgt.sum()
    ), f"Got unexpected number of q-values: {len(qvals)} (expected: {tgt.sum()})"

    # Zip together target PSM info with q-value array. The returned q-values are
    # sorted from worst to best, so they must be reversed to match the frame.
    # Ideally we could instead join these results to the already-distributed
    # `score_tgt` frame, but we've already collected that entire frame into driver
    # memory, so this is much easier.
    result_df = score_tgt_df[tgt].reset_index()
    result_df["q-value"] = _pd.Series(qvals[::-1])
    result_df.drop(
        [
            c
            for c in [
                "__score",
                score_column,
            ]
            if c not in join_columns
        ],
        axis="columns",
        inplace=True,
    )

    assert "q-value" in result_df.columns

    assert not any(
        result_df.columns.duplicated()
    ), "Got duplicate columns! Columns=" + str(result_df.columns)

    result_spark_df = score_tgt.sparkSession.createDataFrame(
        result_df, verifySchema=False
    )

    result = _ConfidenceDataset(
        dataset.data.filter(dataset.targets).join(
            result_spark_df,
            on=join_columns,
            how="inner",
        ),
        target_column=dataset.target_column,
        score_columns=list(set([score_column, *dataset.score_columns])),
        spectrum_columns=dataset.spectrum_columns,
        peptide_column=dataset.peptide_column,
        charge_column=dataset.charge_column,
        protein_column=dataset.protein_column,
        protein_delim=dataset.protein_delim,
        qvalue_column="q-value",
        pi0=pi0,
    )

    for c in result.columns:
        assert (
            c in result.data.columns
        ), f"Missing column after q-value estimation! {c} not found in {result.data.columns}"

    return result
