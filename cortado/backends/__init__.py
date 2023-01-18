"""
`cortado.backends`: back-end implementations of _q_-value estimation

This package provides pluggable implementations that might have different
performance or algorithmic features.
"""

from .registry import register_backend
from .registry import get_backend
