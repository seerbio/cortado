"""
cortado: Confidence estimation for extreme-scale proteomics experiments

Exports:

- `PsmDataset`
- `assign_confidence`
"""

# Initialize the cortado package.
try:
    from importlib.metadata import version, PackageNotFoundError

    try:
        __version__ = version("cortado-ms")
    except PackageNotFoundError:
        pass

except ImportError:
    from pkg_resources import get_distribution, DistributionNotFound

    try:
        __version__ = get_distribution("cortado-ms").version
    except DistributionNotFound:
        pass

# Here is where we can export public functions and classes.
from cortado.dataset import PsmDataset
from cortado.confidence import assign_confidence
