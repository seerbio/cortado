"""
`cortado.backends.registry`: allows registering pluggable backends
"""

import logging as _logging

from .crema import run_crema as _run_crema
from .blocking import run_blocking_mixmax as _run_blocking_mixmax
from .entrapment import run_entrapment as _run_entrapment

_logger = _logging.getLogger(__name__)

_backends = {
    "crema": _run_crema,
    "blocking_mixmax": _run_blocking_mixmax,
    "entrapment": _run_entrapment,
}


def register_backend(name, backend):
    assert hasattr(backend, "__call__")

    if name in _backends:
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
