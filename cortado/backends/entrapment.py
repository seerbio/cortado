"""
`entrapment.py` -- implementation for "entrapment" type FDR estimation, based on counting
the occurence of known-incorrect "entrapment" sequences in a sorted list.
This assumes that the ratio of incorrect non-entrapment to entrapment sequences is zero!
In practices there will be a nonzero number of incorrect non-entrapment sequences, making this
estimate of FDR a *lower bound*.
"""


def run_entrapment(
    dataset,
    score_column,
    desc,
    entrapment_column,
    output_column="entrapment_fdp",
):
    """
    Estimate the false discovery proportion from an "entrapment" search, sorting PSMs by `score_column`
    and counting rows where `entrapment_column` is `True`.

    Returns a dataset matching `dataset` with the addition of a column named after `output_column`.
    """
    raise NotImplementedError("TODO")  # TODO
