"""
`cortado.backends`: back-end implementations of _q_-value estimation

This package provides pluggable implementations that might have different
performance or algorithmic features.
"""

from .blocking import run_blocking_mixmax as blocking_mixmax
from .crema import run_crema as crema
from .counting import run_counting as counting
from .none import backend_none as none

from .registry import register_backend
from .registry import get_backend
