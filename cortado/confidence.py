"""
`confidence` contains the entry point for assigning confidence to dataset:

Example usage:
```python
>>> from cortado import PsmDataset, assign_confidence
>>> import pandas as pd
>>> import pyspark
>>> spark = pyspark.sql.SparkSession.builder.getOrCreate()
Setting default log level to "WARN".
To adjust logging level use sc.setLogLevel(newLevel). For SparkR, use setLogLevel(newLevel).
23/01/06 11:55:18 WARN NativeCodeLoader: Unable to load native-hadoop library for your platform... using builtin-java classes where applicable
>>> dset = PsmDataset(spark.createDataFrame(pd.DataFrame([{'spec': i, 'score': s, 'pep': i, 'tgt': t, 'prot':''} for (i, (s, t)) in enumerate([(s,True) for s in randn(16)]+[(s,False) for s in randn(16)-1])])), 'tgt', ['spec'], ['score'], 'pep', 'prot', ';')
>>> res = assign_confidence(dset, "score", desc=False)
>>> type(res)
<class 'tuple'>
>>> f'pi0={100*res[0]:.2f}%'
'pi0=35.51%'
>>> res[1]
    index     score   tgt  pep  spec   q-value
0       0  1.719589  True    3     3  0.000000
1       1  1.519995  True    2     2  0.000000
2       2  0.943046  True   10    10  0.000000
3       3  0.929505  True    4     4  0.000000
..    ...       ...   ...  ...   ...       ...
12     17 -0.569312  True   12    12  0.190144
13     26 -1.416906  True   15    15  0.413993
14     29 -2.094603  True    6     6  0.480838
15     31 -2.739677  True   11    11  0.513285

[16 rows x 6 columns]
```
"""
import logging

import pandas as pd
import pyspark.sql

from cortado import PsmDataset
from crema.qvalues import mixmax
from crema.utils import listify

LOGGER = logging.getLogger(__name__)


def assign_confidence(
    psms,
    score_column,
    desc,
    method="mixmax",
    pep_fdr_type="peptide-only",
    backend="crema",
):
    """Assign confidence estimates to one or more collections of peptide-spectrum matches.

    Parameters
    ----------
    psms : PsmDataset or list of PsmDataset objects
        The collections of PSMs
    score_column : str
        The score by which to rank the PSMs for confidence estimation.
    desc : bool
        True if higher scores better, False if lower scores are better.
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

    data = None

    if pep_fdr_type == "psm-only":
        # No filtering performed; this will only work for smaller datasets!
        data = dset.data
    elif pep_fdr_type == "peptide-only":
        # Compute best scoring PSM for each peptide

        scores = getattr(dset.data, score_column)

        window = (
            pyspark.sql.Window.partitionBy(dset.peptides)
            # best first; we will take rank 1
            .orderBy(scores if desc else scores.desc())
        )

        data = (
            dset.data.select(
                "*",
                # Note: we use row_number() instead of rank() to (arbitrarily) resolve ties
                pyspark.sql.functions.row_number().over(window).alias("rank"),
            )
            .filter(pyspark.sql.functions.col("rank") == 1)
            .drop("rank")
        )
    else:
        raise NotImplementedError(
            f'Unsupported FDR type: {pep_fdr_type}. Only "peptide-only" and "psm-only" are supported!'
        )

    assert data is not None

    if backend == "crema":
        rows = data.count()
        if rows > 1000000:
            LOGGER.warning(
                "Attempting to process %d rows with `crema`; this is not recommended!",
                rows,
            )
        tgt_column = dset.target_column

        # Frame of sorted (score, target) pairs.
        # qvalues.py::mixmax expected combined_sorted scores
        # to be sorted from best to worst
        score_tgt = data.select(
            *sum(
                [
                    [
                        score_column,
                        tgt_column,
                        dset.peptide_column,
                    ],
                    dset.spectrum_columns,
                ],
                [],
            )
        ).sort(score_column, ascending=not desc)

        # Now collect the data into a local frame, which will be entirely stored in _driver memory_!
        score_tgt_df = score_tgt.toPandas()

        # Build transformed arrays that will be passed to the backend

        score = score_tgt_df[score_column].to_numpy()
        tgt = score_tgt_df[tgt_column]

        # qvalues.py::calculate_mixmax_qval expects target scores
        # and decoy scores to be sorted from worst to best
        tgt_scores = score_tgt_df[tgt][score_column].to_numpy()[::-1]
        dec_scores = score_tgt_df[~tgt][score_column].to_numpy()[::-1]

        pi0, qvals = mixmax(tgt_scores, dec_scores, score, tgt.to_numpy())

        assert (
            len(qvals) == tgt.sum()
        ), f"Got unexpected number of q-values: {len(qvals)} (expected: {tgt.sum()})"

        # Zip together target PSM info with q-value array. The returned q-values are
        # sorted from worst to best, so they must be reversed to match the frame.
        result_df = score_tgt_df[tgt].reset_index()
        result_df["q-value"] = pd.Series(qvals[::-1])

        assert "q-value" in result_df.columns

        return (pi0, result_df)

    raise NotImplementedError(
        f'Unsupported backend: {backend}. Only the "crema" backend is supported!'
    )
