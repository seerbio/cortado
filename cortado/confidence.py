"""
`confidence` contains the entry point for assigning confidence to dataset:

Example usage:

.. code:: pycon

    >>> from cortado import assign_confidence
    >>> from wheely.mammoth.parsers import read_encyclopedia_features
    >>> ds = read_encyclopedia_features("data/*.features.txt")
    >>> conf = assign_confidence(ds, "primary", desc=False)
    >>> print(f"pi0={100*conf.pi0:.2f}%")
    pi0=36.74%
    >>> conf.data.toPandas()[["primary", "sequence", "q-value"]]
           primary                                           sequence   q-value
    0    43.783160                             -.LSLEGDHSTPPSAYGSVK.-  0.000000
    1    41.212322                           -.NGPLEVAGAAVSAGHGLPAK.-  0.000000
    2    36.081665                               -.IMDPNIVGSEHYDVAR.-  0.000000
    3    34.730186                  -.TTHYTPLAC[+57.0214635]GSNPLKR.-  0.000000
    4    34.666630                             -.SGPKPFSAPKPQTSPSPK.-  0.000000
    ..         ...                                                ...       ...
    827   8.150498                                     -.FGVEQDRMDK.-  0.414025
    828   8.065474                                     -.QYYYSADGSR.-  0.416572
    829   8.028464                                     -.APHDFQFVQK.-  0.416572
    830   7.946067                                     -.KLYEDAQMAR.-  0.417337
    831   7.632076  -.LTC[+57.0214635]PC[+57.0214635]C[+57.0214635...  0.420368

    [832 rows x 3 columns]
"""

import logging
from typing import Iterable as _Iterable, Union as _Union

import pyspark.sql

from crema.utils import listify
from wheely.mammoth import PsmDataset, ConfidenceDataset as _ConfidenceDataset
from wheely.mammoth.semantics import (
    PSM_QVALUE as _PSM_QVALUE,
    PRECURSOR_QVALUE as _PRECURSOR_QVALUE,
    PEPTIDE_QVALUE as _PEPTIDE_QVALUE,
    PSM_PRECURSOR_QVALUE as _PSM_PRECURSOR_QVALUE,
    PSM_PEPTIDE_QVALUE as _PSM_PEPTIDE_QVALUE,
    PSM_ERRPROB as _PSM_ERRPROB,
    PRECURSOR_ERRPROB as _PRECURSOR_ERRPROB,
    PEPTIDE_ERRPROB as _PEPTIDE_ERRPROB,
)

from .backends import get_backend as _get_backend
from .utils import reduce_to_level as _reduce_to_level

LOGGER = logging.getLogger(__name__)

__all__ = ["assign_confidence"]


def assign_confidence(
    psms,
    score_column,
    desc,
    pep_fdr_type="peptide-only",
    backend="crema",
    **backend_kwargs,
) -> _Union[_ConfidenceDataset, _Iterable[_ConfidenceDataset]]:
    """
    Assign confidence estimates to one or more collections of peptide-spectrum matches

    Parameters
    ----------
    psms : PsmDataset or list of PsmDataset objects
        The collections of PSMs
    score_column : str
        The score by which to rank the PSMs for confidence estimation.
    desc: bool
        ``False`` if higher scores are better, ``True`` if lower scores are better.
    pep_fdr_type : str, optional
        The method to use when calculating peptide level confidence estimates. One of:
        ``{"psm-only", "precursor-only", "peptide-only", "psm-and-peptide", "psm-and-precursor"}``
    backend : str, optional
        The underlying implementation, either a function taking ``(psm_dataset, score_column, desc)``
        parameters, or a named implementation or plugin.

        A list of built-in backends can be found in :py:mod:`cortado.backends`.
    kwargs :
        Any extra keyword arguments to this `assign_confidence` will be passed to the ``backend`` function.

    Returns
    -------
    out : ConfidenceDataset
        A dataset with confidence estimates as computed by the given ``backend``.

        When multiple datasets are provided `out` will be a list of `ConfidenceDataset`.
    """
    psms = listify(psms)
    confs = []
    for dset in psms:
        conf = _assign_confidence(
            dset,
            score_column=score_column,
            desc=desc,
            pep_fdr_type=pep_fdr_type,
            backend=backend,
            **backend_kwargs,
        )
        confs.append(conf)

    if len(confs) == 1:
        return confs[0]

    return confs


def _assign_confidence(
    dset: PsmDataset,
    score_column,
    desc,
    pep_fdr_type,
    backend,
    **backend_kwargs,
) -> _ConfidenceDataset:
    """
    Compute confidence estimates for a single dataset by querying appropriate data,
    then invoking the backend implementation.
    """
    if desc is None:
        raise ValueError("`desc` must be specified!")
    desc = bool(desc)

    data = None

    if pep_fdr_type in {"psm-precursor", "psm-peptide"}:
        return _assign_confidence_mult_lvl(
            dset,
            score_column,
            desc,
            pep_fdr_type,
            backend,
            **backend_kwargs,
        )

    if pep_fdr_type == "psm-only":
        # No filtering performed; this will only work for small datasets (for some backends)!
        data = dset
    else:
        data = _reduce_to_level(
            dset,
            level=pep_fdr_type,
            score_column=score_column,
            desc=desc,
        )

    assert data is not None

    if not hasattr(backend, "__call__"):
        backend = _get_backend(backend)

    result = backend(
        data, score_column=score_column, desc=desc, **backend_kwargs
    )

    return result.with_data(
        result.data,
        semantics=dict(
            dset.semantics or {},
            **{
                result.qvalue_column: {
                    "psm-only": _PSM_QVALUE,
                    "precursor-only": _PRECURSOR_QVALUE,
                    "peptide-only": _PEPTIDE_QVALUE,
                }[pep_fdr_type],
            },
            **{
                k: v
                for k, v in [
                    (
                        result.errprob_column,
                        {
                            "psm-only": _PSM_ERRPROB,
                            "precursor-only": _PRECURSOR_ERRPROB,
                            "peptide-only": _PEPTIDE_ERRPROB,
                        }[pep_fdr_type],
                    )
                ]
                if k
            },
        ),
    )


def _assign_confidence_mult_lvl(
    dset: PsmDataset,
    score_column,
    desc,
    pep_fdr_type,
    backend,
    **backend_kwargs,
) -> _ConfidenceDataset:
    """
    Compute confidence estimates for a single dataset by querying appropriate data,
    then invoking the backend implementation.
    """
    if pep_fdr_type not in {"psm-precursor", "psm-peptide"}:
        raise ValueError(f"Unsupported multi-level type: {pep_fdr_type}")

    levels = pep_fdr_type.split("-", 1)

    assert levels[0] == "psm"
    assert levels[1] in {"precursor", "peptide"}

    psm_conf = _assign_confidence(
        dset,
        score_column=score_column,
        desc=desc,
        pep_fdr_type="psm-only",
        backend=backend,
        **backend_kwargs,
    )

    score_col_name = (
        score_column
        if isinstance(score_column, str)
        else dset.data.select(score_column).columns[0]
    )
    minimal_cols = list(
        dict.fromkeys(
            [
                dset.target_column,
                dset.peptide_column,
                *dset.spectrum_columns,
                *(c for c in [dset.charge_column] if c is not None),
                score_col_name,
            ]
        )
    )
    narrow_dset = dset.with_data(
        dset.data.select(*minimal_cols),
        score_columns=[score_col_name],
        protein_column=None,
    )

    pep_conf = _assign_confidence(
        narrow_dset,
        score_column=score_column,
        desc=desc,
        pep_fdr_type=f"{levels[1]}-only",
        backend=backend,
        **backend_kwargs,
    )

    return join_confidence_levels([psm_conf, pep_conf], levels)


def join_confidence_levels(
    confs: _Iterable[_ConfidenceDataset], levels: _Iterable[str]
) -> _ConfidenceDataset:
    """
    Given 2 datasets with q-values estimated at different levels, join them to give a single
    dataset with _q_-values that require each PSM be accepted at _all_ levels to be accepted.

    Parameters
    ----------
    confs: the list of datasets
    levels: the confidence level of each dataset, of the form `["psm", "precursor" | "peptide"]`

    Returns
    -------
    A `ConfidenceDataset` with separate columns for each level of confidence estimates (named
    `{level}-qvalue`), and a `qvalue_column` giving _q_-values that require each PSM be accepted
    at _all_ levels to be accepted.
    """
    confs = list(confs)
    levels = list(levels)

    if len(confs) != len(levels):
        raise ValueError("Wrong number of levels!")

    if len(confs) != 2:
        raise ValueError("Can't handle more than two levels!")

    psm_conf, pep_conf = confs

    if levels[0] != "psm":
        raise ValueError('Lowest level must be "psm"!')

    if levels[1] == "precursor":
        assert (
            psm_conf.peptide_column in psm_conf.data.columns
        ), "Peptide column missing from PSM results!"
        assert (
            pep_conf.peptide_column in pep_conf.data.columns
        ), "Peptide column missing from prec/pep results!"
        assert (
            psm_conf.charge_column in psm_conf.data.columns
        ), "Charge column missing from PSM results!"
        assert (
            pep_conf.charge_column in pep_conf.data.columns
        ), "Charge column missing from prec/pep results!"
        join_keys = {
            "left": [psm_conf.peptide_column, psm_conf.charge_column],
            "right": [pep_conf.peptide_column, pep_conf.charge_column],
        }
    elif levels[1] == "peptide":
        assert (
            psm_conf.peptide_column in psm_conf.data.columns
        ), "Peptide column missing from PSM results!"
        assert (
            pep_conf.peptide_column in pep_conf.data.columns
        ), "Peptide column missing from prec/pep results!"
        join_keys = {
            "left": [psm_conf.peptide_column],
            "right": [pep_conf.peptide_column],
        }
    else:
        raise ValueError(f"Invalid level: {levels[1]}")

    for col in join_keys["left"]:
        assert (
            col in psm_conf.data.columns
        ), f"Did not find {col} in {psm_conf.data.columns}"

    for col in join_keys["right"]:
        assert (
            col in pep_conf.data.columns
        ), f"Did not find {col} in {pep_conf.data.columns}"

    cond: pyspark.sql.Column = pyspark.sql.functions.lit(True)
    for l, r in zip(join_keys["left"], join_keys["right"]):
        cond = cond & (
            pyspark.sql.functions.col(l) == pyspark.sql.functions.col(f"__{r}")
        )

    psm_qvalue_semantic = psm_conf.semantics.get(
        psm_conf.qvalue_column, _PSM_QVALUE
    )
    if psm_qvalue_semantic != _PSM_QVALUE:
        LOGGER.warning(
            "Did not get expected PSM-level _q_-value semantic; got %s",
            psm_qvalue_semantic,
        )

    pep_qvalue_semantic = pep_conf.semantics.get(pep_conf.qvalue_column, None)
    if pep_qvalue_semantic != (
        {
            "precursor": _PRECURSOR_QVALUE,
            "peptide": _PEPTIDE_QVALUE,
        }[levels[1]]
    ):
        LOGGER.warning(
            "Did not get expected %s-level _q_-value semantic; got %s",
            levels[1],
            pep_qvalue_semantic,
        )

    psm_errprob_semantic = None
    if psm_conf.errprob_column:
        psm_errprob_semantic = psm_conf.semantics.get(
            psm_conf.errprob_column, _PSM_ERRPROB
        )
        if psm_errprob_semantic != _PSM_ERRPROB:
            LOGGER.warning(
                "Did not get expected PSM-level errprob semantic; got %s",
                psm_errprob_semantic,
            )

    pep_errprob_semantic = None
    if pep_conf.errprob_column:
        expected_pep_errprob_semantic = {
            "precursor": _PRECURSOR_ERRPROB,
            "peptide": _PEPTIDE_ERRPROB,
        }[levels[1]]
        pep_errprob_semantic = pep_conf.semantics.get(
            pep_conf.errprob_column,
            expected_pep_errprob_semantic,
        )
        if pep_errprob_semantic != expected_pep_errprob_semantic:
            LOGGER.warning(
                "Unexpected %s-level errprob semantic; got '%s' (expected '%s')",
                levels[1],
                pep_errprob_semantic,
                expected_pep_errprob_semantic,
            )

    result = psm_conf.with_data(
        psm_conf.data.withColumnRenamed(psm_conf.qvalue_column, "psm-qvalue")
        .join(
            pep_conf.data.select(
                *[
                    pyspark.sql.functions.col(c).alias(f"__{c}")
                    for c in join_keys["right"]
                ],
                pep_conf.qvalues.alias(f"{levels[1]}-qvalue"),
                *[
                    pyspark.sql.functions.col(c).alias(f"{levels[1]}-errprob")
                    for c in [pep_conf.errprob_column]
                    if c is not None
                ],
            ),
            on=cond,
            how="leftouter",
        )
        .withColumn(
            "combined-qvalue",
            # Filtering on the _greater_ q-value is equivalent to filtering to PSMs
            # with q-value less than a threshold in BOTH levels.
            pyspark.sql.functions.greatest(
                "psm-qvalue", f"{levels[1]}-qvalue"
            ),
        ),
        qvalue_column="combined-qvalue",
        # These semantics will be merged with those from psm_conf
        semantics={
            psm_conf.qvalue_column: None,  # hacky way to override semantic for renamed column
            "psm-qvalue": psm_qvalue_semantic,
            f"{levels[1]}-qvalue": pep_qvalue_semantic,
            "combined-qvalue": (
                _PSM_PRECURSOR_QVALUE
                if levels[1] == "precursor"
                else _PSM_PEPTIDE_QVALUE
            ),
            **{
                k: v
                for k, v in [
                    (psm_conf.errprob_column, psm_errprob_semantic),
                ]
                if k
            },
            **{
                k: v
                for k, v in [
                    (
                        f"{levels[1]}-errprob",
                        pep_errprob_semantic,
                    )
                ]
                if k
            },
        },
    )

    return result
