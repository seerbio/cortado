"""TODO: describe `confidence`"""
import logging
import numpy as np

from cortado import PsmDataset
from crema.qvalues import mixmax
from crema.utils import listify

LOGGER = logging.getLogger(__name__)


def assign_confidence(
    psms,
    score_column=None,
    desc=None,
    eval_fdr=0.01,
    method="mixmax",
    pep_fdr_type="peptide-only",
    backend="crema",
):
    """Assign confidence estimates to one or more collections of peptide-spectrum matches.

    Parameters
    ----------
    psms : PsmDataset or list of PsmDataset objects
        The collections of PSMs
    score_column : str, optional
        The score by which to rank the PSMs for confidence estimation. If
        :code:`None`, the score that yields the most PSMs at the specified
        false discovery rate threshold (`eval_fdr`), will be used.
    desc : bool, optional
        True if higher scores better, False if lower scores are better.
        If None, crema will try both and use the
        choice that yields the most PSMs at the specified false discovery
        rate threshold (`eval_fdr`). If `score_column` is :code:`None`,
        this parameter is ignored.
    eval_fdr : float, optional
        The false discovery rate threshold used to evaluate the best
        `score_column` and `desc` to choose. This should range from 0 to 1.
    method : {"mixmax","tdc"}, optional
        The method to use when calculating the confidence estimates.
    pep_fdr_type : {"psm-only","peptide-only",psm-peptide"}, optional
        The method to use when calculating peptide level confidence estimates.
    backend : {"crema"}, optional
        The underlying implementation

    Returns
    -------
    Confidence object or List of Confidence objects
        The confidence estimates for each PsmDataset.
    """
    psms = listify(psms)
    confs = []
    for dset in psms:
        conf = _assign_confidence(
            dset,
            score_column=score_column,
            desc=desc,
            eval_fdr=eval_fdr,
            method=method,
            pep_fdr_type=pep_fdr_type,
            backend=backend,
        )
        confs.append(conf)

    if len(confs) == 1:
        return confs[0]

    return confs


def _assign_confidence(
    dset: PsmDataset,
    score_column,
    desc,
    eval_fdr,
    method,
    pep_fdr_type,
    backend,
):
    """
    Compute confidence estimates for a single dataset by querying appropriate data,
    then invoking the backend implementation.
    """
    if method != "mixmax":
        raise NotImplementedError(
            f'Unsupported method: {method}. Only the "mixmax" method is supported!'
        )

    if pep_fdr_type == "peptide-only":
        # Compute best scoring PSM for each peptide
        # TODO
        raise NotImplementedError(
            "TODO: IMPORTANT! Implement peptide-only FDR "
        )
    elif pep_fdr_type == "psm-only":
        # No filtering performed; this will only work for smaller datasets!
        pass
    else:
        raise NotImplementedError(
            f'Unsupported FDR type: {pep_fdr_type}. Only "peptide-only" and "psm-only" are supported!'
        )

    if backend == "crema":
        tgt_column = dset.targets.columns[0]  # TODO: ugly

        # Frame of sorted (score, target) pairs.
        # qvalues.py::mixmax expected combined_sorted scores
        # to be sorted from best to worst
        score_tgt = dset.data.select(score_column, tgt_column).sort(
            score_column, ascending=not desc
        )

        # Now collect the data into a local frame, which will be entirely stored in _driver memory_!
        score_tgt_df = score_tgt.toPandas()

        # Build transformed arrays that will be passed to the backend
        score = score_tgt_df[score_column].to_numpy()
        tgt = score_tgt_df[tgt_column]

        tgt_scores = score_tgt_df[tgt][score_column].to_numpy()[::-1]
        dec_scores = score_tgt_df[~tgt][score_column].to_numpy()[::-1]

        return mixmax(tgt_scores, dec_scores, score, tgt.to_numpy())

    raise NotImplementedError(
        f'Unsupported backend: {backend}. Only the "crema" backend is supported!'
    )
