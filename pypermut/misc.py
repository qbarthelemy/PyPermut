"""Miscellaneous functions."""

import numpy as np


def val_to_pval(val, dist, side):
    """Transform a value into p-value, depending on the side of the test.

    Parameters
    ----------
    val : float
        Observed value.
    dist : array, shape (n,)
        Distribution.
    side : string
        Side of the test:

        * "left", "lower" or "less", for a left-sided test;
        * "two", "double" or "two-sided", for a two-sided test;
        * "right", "upper" or "greater", for a right-sided test.

    Returns
    -------
    pval : float
        The p-value associated to the value.
    """
    dist = np.asarray(dist)
    if side in ["left", "lower", "less"]:
        pval = np.mean(dist <= val)
    elif side in ["two", "double", "two-sided"]:
        pval = min(1., 2 * min(np.mean(dist <= val), np.mean(dist >= val)))
    elif side in ["right", "upper", "greater"]:
        pval = np.mean(dist >= val)
    else:
        raise ValueError(f"Invalid value for side={side}.")

    return pval


def pvals_to_stars(
    p_vals,
    *,
    p_thresholds=[0.001, 0.01, 0.05, 0.1, 1],
    p_notations=["***", "**", "*", "+", "", ""],
):
    """Transform p-values into the star-based notation.

    Parameters
    ----------
    p_vals : array, shape (n_vals,)
        The p-values.
    p_thresholds : list of float, default=[0.001, 0.01, 0.05, 0.1, 1]
        The p-value thresholds.
    p_notations : list of string, default=["***", "**", "*", "+", "", ""]
        Star-based notations, of length(p_thresholds) + 1.

    Returns
    -------
    stars : array of string, shape (n_vals,)
        Stars associated to p-values.
    """
    if len(p_thresholds) != len(p_notations) - 1:
        raise ValueError(
            "Input p_thresholds must have one element less than p_notations: "
            "p_thresholds is of length {} while p_notations is {}."
            .format(len(p_thresholds), len(p_notations))
        )

    notations = np.array(p_notations)
    stars = notations[np.digitize(p_vals, p_thresholds, right=True)]

    return stars


def print_results(results, r_labels, stat_label):
    """Print results of several tests: statistic value and the p-value.

    Parameters
    ----------
    results : list of list
        Test results, ie a list containing the statistic value and the p-value.
    r_labels : list of string
        Labels, one for each test.
    stat_label : string
        Statistic name.
    """
    if len(results) != len(r_labels):
        raise ValueError(
            "Inputs results and r_labels do not have compatible lengths: "
            "results is of length {} while r_labels is {}."
            .format(len(results), len(r_labels))
        )

    for r_label, res in zip(r_labels, results):
        print(" {} : {}={:.3f}, p={:.3e} ({})".format(
            r_label, stat_label, res[0], res[1], pvals_to_stars(res[1])
        ))


def print_pvals(pvals, r_labels):
    """Print p-values of several tests.

    Parameters
    ----------
    pvals : list of float
        The p-values.
    r_labels : list of string
        The labels, one for each test.
    """
    if len(pvals) != len(r_labels):
        raise ValueError(
            "Inputs pvals and r_labels do not have compatible lengths: "
            "pvals is of length {} while r_labels is {}."
            .format(len(pvals), len(r_labels))
        )

    for r_label, p in zip(r_labels, pvals):
        print(" {} : p={:.3e} ({})".format(r_label, p, pvals_to_stars(p)))


def plot_pairwise_results(ax, names, pvals):
    """Plot the significance of pairwise tests in a square matrix.

    Parameters
    ----------
    ax : matplotlib axes
        Axis of the figure.
    names : list of string, length (n_names)
        Names of tested pairs.
    pvals : list of float, length (n_names * (n_names - 1) / 2)
        The p-values for all pairwise tests.

    Returns
    -------
    ax : matplotlib axes
        Axis of the figure.
    """
    n_names, n_pvals = len(names), len(pvals)
    if n_pvals != n_names * (n_names - 1) // 2:
        raise ValueError(
            "Inputs names and pvals do not have compatible lengths: "
            f"names is of length {n_names} while pvals is {n_pvals}."
        )

    # prepare pairwise indices
    unravel_inds = []
    for i in np.arange(0, n_names - 1):
        for j in np.arange(i + 1, n_names):
            unravel_inds.append([i, j])

    # plot square matrix
    ax.matshow(np.zeros((n_names, n_names)), cmap="Blues")
    tick_marks = np.arange(n_names) + 0.5
    ax.set_xticks(tick_marks)
    ax.set_xticklabels([])
    ax.set_yticks(tick_marks)
    ax.set_yticklabels([])
    for i, name in enumerate(names):
        ax.text(i, i, name, horizontalalignment="center",
                verticalalignment="top")
    for i, pval in enumerate(pvals):
        ax.text(unravel_inds[i][0], unravel_inds[i][1], pvals_to_stars(pval),
                horizontalalignment="center", verticalalignment="top")

    return ax
