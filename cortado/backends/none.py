from wheely.mammoth import (
    ConfidenceDataset as _ConfidenceDataset,
)


def backend_none(
    dataset: _ConfidenceDataset,
    **kwargs,
) -> _ConfidenceDataset:
    """
    Skip re-estimation of FDR

    To use this backend, use::

        backend = "none"

    This backend is useful when confidence estimates are computed prior
    to running Cortado and you wish to preserve them.

    Returns
    -------
    dataset : ConfidenceDataset
        The input dataset, unmodified

    Raises
    ------
    ``TypeError``
        if ``dataset`` is not a :py:class:`~wheely.mammoth.ConfidenceDataset`
    """
    if not isinstance(dataset, _ConfidenceDataset):
        raise TypeError(
            "Dataset does not contain q-values; skipping FDR estimation is not possible!"
        )

    return dataset
