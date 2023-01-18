"""
`cortado.backends.registry`: allows registering pluggable backends
"""

import logging as _logging

from .crema import CremaBackend as _CremaBackend

_logger = _logging.getLogger(__name__)

_backends = {
    "crema": _CremaBackend(),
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
