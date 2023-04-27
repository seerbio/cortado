"""
`cortado.backends.registry`: allows registering pluggable backends
"""

import logging as _logging

from .crema import run_crema as _run_crema
from .blocking import run_blocking_mixmax as _run_blocking_mixmax

_logger = _logging.getLogger(__name__)

_backends = {
    "crema": _run_crema,
    "blocking_mixmax": _run_blocking_mixmax,
}


def register_backend(name, backend, clobber=False):
    assert hasattr(backend, "__call__")

    if name in _backends:
        if not clobber:
            raise RuntimeError(
                f"Backend {name} is already registered and `clobber` is False"
            )

        _logger.warning(
            f"Replacing already-registered backend {name} with {backend}"
        )

    _backends[name] = backend


def get_backend(name):
    """Fetch a backend with the given name."""
    try:
        return _backends[name]
    except KeyError as e:
        raise KeyError(
            f"No such backend {name}. Only {str(set(_backends.keys()))} are supported"
        ) from e
