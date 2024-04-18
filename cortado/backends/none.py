from wheely.mammoth import (
    ConfidenceDataset as _ConfidenceDataset,
)


def backend_none(
    dataset: _ConfidenceDataset,
    **kwargs,
) -> _ConfidenceDataset:
    """
    Skip re-estimation of FDR. Will raise `TypeError` if `dataset` is not a `PsmDataset`.
    """
    if not isinstance(dataset, _ConfidenceDataset):
        raise TypeError(
            "Dataset does not contain q-values; skipping FDR estimation is not possible!"
        )

    return dataset
