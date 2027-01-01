"""Helpers."""

from numbers import Integral
import sys
import warnings

import numpy as np


def check_array(X, X_name):
    """Check dimensions of a single sample.

    Parameters
    ----------
    X : array_like
        Sample to check.
    X_name : str
        Name of sample.

    Returns
    -------
    X : array_like, shape (n_meas, n_vars)
        Sample checked.
    """
    X = np.asarray(X)

    if X.ndim > 2:
        raise ValueError(
            f"Invalid number of dimensions ndim={X.ndim} for input {X_name}."
        )

    if X.ndim != 2:
        X = np.atleast_2d(X).T

    return X


def check_paired_arrays(X, Y):
    """Check dimensions of paired samples.

    Parameters
    ----------
    X : array_like
        First paired sample to check.
    Y : array_like
        Second paired sample to check.

    Returns
    -------
    X : array_like, shape (n_meas, n_vars)
        First paired sample checked.
    Y : array_like, shape (n_meas, n_vars)
        Second paired sample checked.
    """
    X = check_array(X, "X")
    Y = check_array(Y, "Y")

    if X.shape != Y.shape:
        raise ValueError(
            "Inputs X and Y do not have compatible dimensions: "
            f"X is of dimension {X.shape} while Y is {Y.shape}."
        )

    return X, Y


def paired_differences(X, Y):
    """Subtract paired observations without wrapping integer counts."""
    X, Y = np.asarray(X), np.asarray(Y)
    if X.dtype.kind not in "iu" or Y.dtype.kind not in "iu":
        return X - Y
    if max(X.itemsize, Y.itemsize) < 8:
        return np.subtract(X, Y, dtype=np.int64)

    # Subtract large integers exactly before converting. Casting the inputs
    # to float first can erase small differences above 2**53.
    diff = np.subtract(X, Y, dtype=object)
    if np.any(np.abs(diff) > np.iinfo(np.int64).max):
        return diff.astype(float)
    return diff.astype(np.int64)


def check_unpaired_arrays(X, Y):
    """Check the second dimension of unpaired samples.

    Parameters
    ----------
    X : array_like
        First unpaired sample to check.
    Y : array_like
        Second unpaired sample to check.

    Returns
    -------
    X : array_like, shape (n_meas_X, n_vars)
        First unpaired sample checked.
    Y : array_like, shape (n_meas_Y, n_vars)
        Second unpaired sample checked.
    """
    X = check_array(X, "X")
    Y = check_array(Y, "Y")

    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            "Inputs X and Y do not have the same number of variables: "
            f"X is of dimension {X.shape} while Y is {Y.shape}."
        )

    return X, Y


def check_groups(X, n_groups_min, check_n_meas=False):
    """Check groups.

    Parameters
    ----------
    X : array_like
        The samples for each group.
        For each sample, the first dimension represents the measurements, and
        the second dimension represents different variables.
    n_groups_min : int
        Minimum number of groups.
    check_n_meas : bool, default=False
        Choose if samples have the same number of measurements.

    Returns
    -------
    X : array_like
        Sample checked.
    """
    n_groups = len(X)
    if n_groups < n_groups_min:
        raise ValueError(
            f"Need at least {n_groups_min} groups, got {n_groups}."
        )

    # X = list(map(np.asarray, X))
    X = [check_array(x, "") for x in X]

    n_meas, n_vars = X[0].shape
    for i in range(1, n_groups):
        if check_n_meas and X[i].shape[0] != n_meas:
            raise ValueError(
                "Samples have not the same number of measurements."
            )
        if X[i].shape[1] != n_vars:
            raise ValueError("Samples have not the same number of variables.")

    return X


def get_list_meas(X):
    """Get the number of measurements for each sample.

    Parameters
    ----------
    X : list of array
        The different samples.
        For each sample, the first dimension represents the measurements
        (which can be different for each sample), and the second dimension
        represents different variables.

    Returns
    -------
    list_meas : list
        Number of measurements for each sample.
    """
    list_meas = np.asarray(list(map(len, X)))
    return list_meas


def get_list_ind_meas(list_meas):
    """Get the indices of each group after concatenation.

    Parameters
    ----------
    list_meas : list of int
        Number of measurements for each group.

    Returns
    -------
    list_ind_meas : list of int
        Indices of each group after concatenation.
    """
    list_ind_meas = np.insert(np.cumsum(list_meas), 0, 0)
    return list_ind_meas


def check_n_permutations(n_permutations):
    """Check the parameter n_permutations.

    Parameters
    ----------
    n_permutations : int
        Number of permutations for the permutation test.
    """
    if not isinstance(n_permutations, Integral):
        raise ValueError(
            "Parameter n_permutations must be an integer, "
            f"got {type(n_permutations)}."
        )
    if n_permutations < 1:
        raise ValueError("Parameter n_permutations must be at least 1.")


def get_exact_perms(n_perms_max):
    """Permutations for exact test, with all possible permutations"""
    perms = range(0, n_perms_max)  # from 0, to include null permutation
    n_perms = len(perms)
    with_replacement = False
    return perms, n_perms, with_replacement


def check_permutations(n_perms_requested, n_perms_max, with_replacement):
    """Check the requested permutations.

    Parameters
    ----------
    n_perms_requested : int | "all"
        Number of permutations requested for the test.
    n_perms_max : int
        Maximum number of possible permutations for the test.
    with_replacement : bool
        Boolean to choose the bootstrap strategy: with replacement, or without
        replacement. Unused if n_perms_requested is "all".

    Returns
    -------
    perms : array_like
        Permutations for the test.
    n_perms : int
        Number of permutations for the test.
    with_replacement : bool
        Boolean for the chosen bootstrap strategy: with replacement, or without
        replacement.
    """
    if n_perms_requested == "all":
        return get_exact_perms(n_perms_max)

    check_n_permutations(n_perms_requested)

    if n_perms_requested >= n_perms_max:
        # => switch to exact test
        warnings.warn(
            "Switch to exact test because the number of requested permutations"
            f" {n_perms_requested} is greater than maximum number of possible "
            f"permutations {n_perms_max} for this test."
        )
        return get_exact_perms(n_perms_max)

    else:
        if not with_replacement and n_perms_max < sys.maxsize:
            # => permutation test, using bootstrap without replacement
            # we uniformly sample a subset of all possible permutations
            perms = np.random.default_rng().choice(
                n_perms_max,
                size=n_perms_requested,
                replace=False,
            )
        else:
            # => permutation test, using bootstrap with replacement
            perms = []
            with_replacement = True

    return perms, n_perms_requested, with_replacement


def check_side(side):
    if side not in ["one", "two"]:
        raise ValueError(f"Invalid value for side={side}.")


def get_smallest_pvalue(null_dist, tail="right"):
    """Get the smallest achievable p-value of an exact permutation test.

    In an exact test, the null distribution is the same whatever the order of
    the data, and the observed statistic is one of its values.
    So, the smallest achievable p-value is obtained when the observed statistic
    is the most extreme value of the null distribution: it is the proportion
    of null values as extreme as this most extreme value.

    This proportion depends on the statistic, on the side of the test (already
    applied in the null distribution), and on the data (ties, sizes of groups).
    For example, for a two-sided paired t-test, it is 2 / n_perms_max, because
    flipping all signs gives the same absolute statistic.

    It is meaningless for a Monte Carlo test, where the p-value can be 0.

    Parameters
    ----------
    null_dist : array_like, shape (n_perms_max,)
        Exact null distribution, with all possible permutations.
    tail : {"right", "left"}, default="right"
        Tail of the test on the null distribution:

        * "right" when significance is obtained for high statistics,
        * "left" when significance is obtained for low statistics.

    Returns
    -------
    p_smallest : float
        Smallest achievable p-value. NaN if null distribution is only NaN.
    """
    null_dist = np.asarray(null_dist)
    if np.all(np.isnan(null_dist)):
        return np.nan

    if tail == "right":
        n_extreme = np.sum(null_dist >= np.nanmax(null_dist))
    elif tail == "left":
        n_extreme = np.sum(null_dist <= np.nanmin(null_dist))
    else:
        raise ValueError(f"Invalid value for tail={tail}.")

    return n_extreme / len(null_dist)


def warn_smallest_pvalue(null_dist, n_perms_max, tail="right", alpha=0.05):
    """Warn when the smallest achievable p-value of an exact test is too high.

    A warning is emitted only when the smallest achievable p-value is greater
    than alpha, ie when the exact test can never be significant at level alpha.
    Nothing is done for a Monte Carlo test, ie when the null distribution
    does not contain all possible permutations.

    Parameters
    ----------
    null_dist : array_like, shape (n_perms,)
        Null distribution.
    n_perms_max : int
        Maximum number of possible permutations for the test.
    tail : {"right", "left"}, default="right"
        Tail of the test on the null distribution.
    alpha : float, default=0.05
        Significance level.
    """
    if len(null_dist) != n_perms_max:
        return

    p_smallest = get_smallest_pvalue(null_dist, tail)
    if np.isnan(p_smallest) or p_smallest <= alpha:
        return
    warnings.warn(
        "Exact test with all possible permutations: the smallest achievable "
        f"p-value is {p_smallest:.4g}, greater than {alpha}, so this test can "
        "never be significant. Increase the number of measurements."
    )


def center(X, axis=0):
    """Center data along an axis, to improve numerical stability.

    Parameters
    ----------
    X : array_like
        Data.
    axis : int, default=0
        Axis along which data are centered.

    Returns
    -------
    X_centered : ndarray of float
        Centered data, with same shape as X.
    """
    X = np.asarray(X, dtype=float)
    return X - X.mean(axis=axis, keepdims=True)
