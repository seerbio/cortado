from typing import Union as _Union

from pyspark.sql import (
    functions as _fns,
    Column as _Column,
    Window as _Window,
)

from wheely.mammoth import (
    ConfidenceDataset as _ConfidenceDataset,
    PsmDataset as _PsmDataset,
)


def run_counting(
    dset: _PsmDataset,
    score_column: _Union[str, _Column],
    desc: bool = False,
    decoy_ratio: float = 1.0,
) -> _ConfidenceDataset:
    """
    Compute "counting" FDR, which is the proportion of decoys found among the list, multiplied by `decoy_ratio`

    To use this backend for FDR estimation, use::

        backend = "counting"

    Use of this method is discouraged, as it relies on correctly setting the `decoy_ratio` parameter to match the
    search space.

    Parameters
    ----------
    dset : PsmDataset
        A ``wheely-mammoth`` dataset
    score_column : str
        The column by which matches should be sorted
    desc : bool
        ``True`` if lower scores are better.

        Default: ``False``
    decoy_ratio : float
        Ratio of decoys to targets in the process that generated the dataset. For example, if two decoys were
        generated for each target, this factor should be set to ``2.0``.

        Default: ``1.0``


    Returns
    -------
    out : ConfidenceDataset
        A dataset with a `qvalue_column`
    """
    _score_col = (
        score_column
        if isinstance(score_column, _Column)
        else _fns.col(score_column)
    )

    qval_df = (
        dset.data.sort(
            (
                _score_col.asc_nulls_last()
                if desc
                else _score_col.desc_nulls_last()
            ),
            dset.targets.asc(),  # conservatively handle ties by making decoys "better"
        )
        .select(
            "*",
            _fns.sum(dset.targets.cast("integer"))
            .over(_Window.rowsBetween(_Window.unboundedPreceding, 0))
            .alias("__cum_tgts"),
            _fns.sum((~dset.targets).cast("integer"))
            .over(_Window.rowsBetween(_Window.unboundedPreceding, 0))
            .alias("__cum_decs"),
        )
        .withColumn(
            "q-value",
            _fns.min(
                _fns.col("__cum_decs")
                / _fns.col("__cum_tgts")
                / _fns.lit(decoy_ratio)
            ).over(_Window.rowsBetween(0, _Window.unboundedFollowing)),
        )
        .drop(
            "__cum_tgts",
            "__cum_decs",
        )
    )

    return _ConfidenceDataset(
        qval_df,
        qvalue_column="q-value",
        errprob_column=None,
        pi0=None,
        target_column=dset.target_column,
        spectrum_columns=dset.spectrum_columns,
        score_columns=dset.score_columns,
        peptide_column=dset.peptide_column,
        charge_column=dset.charge_column,
        protein_column=dset.protein_column,
        protein_delim=dset.protein_delim,
    )
