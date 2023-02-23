"""
`cortado.backends.registry`: allows registering pluggable backends
"""

import logging as _logging

from .crema import run_crema as _run_crema
from .spark import run_spark_blocking as _run_spark_blocking
from .spark import run_spark_blocking_local as _run_spark_blocking_local

_logger = _logging.getLogger(__name__)

_backends = {
    "crema": _run_crema,
    "spark_blocking": _run_spark_blocking,
    "spark_blocking_local": _run_spark_blocking_local,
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
