"""Tests for module helpers."""

import numpy as np
import pytest

import pypermut.helpers as helpers


np.random.seed(17)


###############################################################################


@pytest.mark.parametrize("dtype", [int, float])
def test_center(dtype):
    x = 25 + 50 * np.random.randn(100)
    x = np.asarray(x, dtype=dtype)

    c = helpers.center(x)
    assert np.allclose(c.mean(axis=0), 0, atol=1e-9)
