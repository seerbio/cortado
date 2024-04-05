"""
`confidence` contains the entry point for assigning confidence to dataset:

Example usage:
```pycon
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
```
"""

import logging
from typing import Iterable as _Iterable, Union as _Union

import pyspark.sql

from crema.utils import listify
from wheely.mammoth import PsmDataset, ConfidenceDataset as _ConfidenceDataset

from .backends import get_backend as _get_backend

LOGGER = logging.getLogger(__name__)


def assign_confidence(
    psms,
    score_column,
    desc,
    pep_fdr_type="peptide-only",
    backend="crema",
    **backend_kwargs,
) -> _Union[_ConfidenceDataset, _Iterable[_ConfidenceDataset]]:
    """Assign confidence estimates to one or more collections of peptide-spectrum matches.

    Parameters
    ----------
    psms : PsmDataset or list of PsmDataset objects
        The collections of PSMs
    score_column : str
        The score by which to rank the PSMs for confidence estimation.
    desc: bool
        False if higher scores are better, True if lower scores are better.
    pep_fdr_type : {"psm-only", "precursor-only", "peptide-only"}, optional
        The method to use when calculating peptide level confidence estimates.
    backend : {"crema"}, optional
        The underlying implementation, either a function taking `(psm_dataset, score_column, desc)`
        parameters, or a named implementation (see `cortado.backends.registry`). All extra keyword
        arguments to this method will be passed to the backend function.

    Returns
    -------
    :py:class:`wheely.mammoth.ConfidenceDataset`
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

    if pep_fdr_type == "psm-only":
        # No filtering performed; this will only work for small datasets (for some backends)!
        data = dset
    else:
        # Compute best scoring PSM for each peptide

        if pep_fdr_type == "peptide-only":
            group_by = [dset.peptides]
        elif pep_fdr_type == "precursor-only":
            if hasattr(dset, "charges") and dset.charges is not None:
                charges = dset.charges
            elif hasattr(dset, "charge_column") and dset.charge_column:
                charges = pyspark.sql.functions.col(dset.charge_column)
            else:
                raise ValueError(
                    f"Can't apply precursor-only FDR! Dataset does not have a charge_column!"
                )

            group_by = [dset.peptides, charges]
        else:
            raise NotImplementedError(
                f'Unsupported FDR type: {pep_fdr_type}. Only "peptide-only", "precursor-only" and "psm-only" are supported!'
            )

        scores = getattr(dset.data, score_column)
        window = (
            pyspark.sql.Window.partitionBy(*group_by)
            # best first; we will take rank 1
            .orderBy(scores if desc else scores.desc())
        )

        data = dset.with_data(
            dset.data.select(
                "*",
                # Note: we use row_number() instead of rank() to (arbitrarily) resolve ties
                pyspark.sql.functions.row_number().over(window).alias("rank"),
            )
            .filter(pyspark.sql.functions.col("rank") == 1)
            .drop("rank")
        )

    assert data is not None

    if not hasattr(backend, "__call__"):
        backend = _get_backend(backend)

    return backend(
        data, score_column=score_column, desc=desc, **backend_kwargs
    )
