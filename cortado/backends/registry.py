"""
allows registering pluggable backends
"""

import logging as _logging

from .crema import run_crema as _run_crema
from .blocking import run_blocking_mixmax as _run_blocking_mixmax
from .counting import run_counting as _run_counting
from .none import backend_none as _backend_none

# Once the min supported version reaches 3.10, the standard library should
# be used like so -> from importlib.metadata import entry_points
from importlib_metadata import entry_points

_logger = _logging.getLogger(__name__)

_backends = {
    "crema": _run_crema,
    "blocking_mixmax": _run_blocking_mixmax,
    "counting": _run_counting,
    "none": _backend_none,
}
_plugins = None


def register_backend(name, backend, clobber=False):
    """
    Register a callable with the given name

    A backend can be easily implemented by defining a function with the signature::

        def my_backend(
            dset: _PsmDataset,
            score_column: _Union[str, _Column],
            desc: bool = False,
            **kwargs,
        ):
           ...

    This workflow can then be registered::

        cortado.backends.register_backend(my_backend)

    """
    assert callable(backend)

    if name in _backends:
        if not clobber:
            raise RuntimeError(
                f"Backend {name} is already registered and `clobber` is False"
            )

        _logger.warning(
            f"Replacing already-registered backend {name} with {backend}"
        )

    _backends[name] = backend


def _get_plugins():
    """Return a dict of all installed Plugins as {name: EntryPoint}."""

    plugins = entry_points(group="cortado.plugins")

    pluginmap = {}
    for plugin in plugins:
        pluginmap[plugin.name] = plugin

    for k, v in pluginmap.items():
        _logger.debug(f"loading {k}")
        pluginmap[k] = v.load()

    return pluginmap


def get_backend(name):
    """
    Fetch a backend with the given name.

    Backends are available from:

        * built-in backends
        * backends registered by calling :py:func:`register_backend`
        * installed plugins returned by ``importlib.metadata.entry_points(group="cortado.plugins")``
    """
    global _backends, _plugins
    try:
        return _backends[name]
    except KeyError as e:
        if _plugins is None:
            _plugins = _get_plugins()

        if _plugins is not None and name in _plugins:
            return _plugins[name]

        all_keys = set(_backends.keys())
        if _plugins is not None:
            all_keys = all_keys.union(_plugins.keys())

        raise KeyError(
            f"No such backend {name}. Only {str(all_keys)} are supported"
        ) from e
