
import warnings

import numpy as np
import pytest

import pypermut.helpers as helpers


np.random.seed(17)


###############################################################################


@pytest.mark.parametrize("tail, null_dist, p_expected", [
    ("right", [1, 3, 2, 3, 0, 1], 2 / 6),
    ("right", [1, 3, 2, 0], 1 / 4),
    ("right", [1, np.nan, 3, 3], 2 / 4),
    ("left", [1, 3, 0, 2, 0, 0], 3 / 6),
    ("left", [1, 3, 2, 0], 1 / 4),
])
def test_get_smallest_pvalue(tail, null_dist, p_expected):
    p_smallest = helpers.get_smallest_pvalue(null_dist, tail)
    assert p_smallest == pytest.approx(p_expected)


def test_get_smallest_pvalue_errors():
    assert np.isnan(helpers.get_smallest_pvalue([np.nan, np.nan]))
    with pytest.raises(ValueError):  # unknown tail
        helpers.get_smallest_pvalue([1, 2, 3], tail="abc")


def test_warn_smallest_pvalue():
    with pytest.warns(UserWarning, match="achievable p-value is 0.5"):
        helpers.warn_smallest_pvalue([1, 3, 2, 3], n_perms_max=4)
    with pytest.warns(UserWarning, match="greater than 0.4"):
        helpers.warn_smallest_pvalue([1, 3, 2, 3], n_perms_max=4, alpha=0.4)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # smallest p-value below or equal to alpha: no warning
        helpers.warn_smallest_pvalue(np.arange(20), n_perms_max=20)
        helpers.warn_smallest_pvalue(np.arange(100), n_perms_max=100)
        helpers.warn_smallest_pvalue([1, 3, 2, 3], n_perms_max=4, alpha=0.5)
        # Monte Carlo test: no warning
        helpers.warn_smallest_pvalue([1, 3, 2, 3], n_perms_max=10)
        # null distribution with only NaN: no warning
        helpers.warn_smallest_pvalue([np.nan] * 4, n_perms_max=4)


@pytest.mark.parametrize("dtype", [int, float])
def test_center(dtype):
    x = 25 + 50 * np.random.randn(100)
    x = np.asarray(x, dtype=dtype)

    c = helpers.center(x)
    assert np.allclose(c.mean(axis=0), 0, atol=1e-9)
