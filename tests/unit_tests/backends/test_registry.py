import pytest

from cortado.backends import get_backend


def test_get_missing_key():
    """
    Test that a non-existent key returns the right error
    """
    with pytest.raises(KeyError):
        get_backend("__does_not_exist_key")
