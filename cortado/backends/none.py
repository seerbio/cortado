from wheely.mammoth import (
    ConfidenceDataset as _ConfidenceDataset,
)


def backend_none(
    dataset: _ConfidenceDataset,
    **kwargs,
) -> _ConfidenceDataset:
    """
    Skip re-estimation of FDR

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
