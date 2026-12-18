
from itertools import combinations

import numpy as np
import pytest

import pypermut.core as core
import pypermut.helpers as helpers
import pypermut.mstats as mstats


###############################################################################


@pytest.mark.parametrize("n_permutations", [5, 7, "all"])
@pytest.mark.parametrize("with_replacement", [True, False])
@pytest.mark.parametrize("stat_func", [mstats.pearsonr, mstats.spearmanr])
@pytest.mark.parametrize("var_func", [np.nanmin, np.nanmax])
@pytest.mark.parametrize("side", ["one", "two"])
def test_permute_measurements(
    n_permutations,
    with_replacement,
    stat_func,
    var_func,
    side,
    n_meas=5,
    n_vars=3
):
    """Test permutation test of two samples along measurement."""
    null_dist = core.permute_measurements(
        Y=np.random.random((n_meas, n_vars)),
        x=np.random.random((n_meas)),
        n_permutations=n_permutations,
        with_replacement=with_replacement,
        stat_func=stat_func,
        var_func=var_func,
        side=side,
    )

    if n_permutations == "all":
        n_permutations = core.count_permutation_measurements(n_meas)
    assert null_dist.shape == (n_permutations,)


@pytest.mark.parametrize("n_permutations", [5, 7, "all"])
@pytest.mark.parametrize("with_replacement", [True, False])
@pytest.mark.parametrize("stat_func", [mstats.studentt_rel, mstats.wilcoxon])
@pytest.mark.parametrize("var_func", [np.max, np.min])
@pytest.mark.parametrize("side", ["one", "two"])
def test_permute_2_paired_samples(
    n_permutations,
    with_replacement,
    stat_func,
    var_func,
    side,
    n_meas=5,
    n_vars=3
):
    """Test permutation test of two paired samples."""
    kwargs = {}
    if stat_func is mstats.wilcoxon:
        kwargs["zero_method"] = "wilcox"

    null_dist = core.permute_2_paired_samples(
        X=np.random.random((n_meas, n_vars)),
        Y=np.random.random((n_meas, n_vars)),
        n_permutations=n_permutations,
        with_replacement=with_replacement,
        stat_func=stat_func,
        var_func=var_func,
        side=side,
        **kwargs,
    )

    if n_permutations == "all":
        n_permutations = core.count_permutations_paired_samples(2, n_meas)
    assert null_dist.shape == (n_permutations,)


@pytest.mark.parametrize("n_permutations", [5, 7, "all"])
@pytest.mark.parametrize("with_replacement", [True, False])
@pytest.mark.parametrize("stat_func", [
    mstats.friedmanchisquare, mstats.page_trend_test
])
@pytest.mark.parametrize("var_func", [np.max, np.min])
def test_permute_paired_samples(
    n_permutations,
    with_replacement,
    stat_func,
    var_func,
    n_meas=2,
    n_groups=3,
    n_vars=3
):
    """Test permutation test of several paired samples."""
    kwargs = {}
    if stat_func is mstats.page_trend_test:
        kwargs["predicted_ranks"] = np.arange(1, n_groups+1)

    null_dist = core.permute_paired_samples(
        X=np.random.random((n_meas, n_groups, n_vars)),
        n_permutations=n_permutations,
        with_replacement=with_replacement,
        stat_func=stat_func,
        var_func=var_func,
        **kwargs,
    )

    if n_permutations == "all":
        n_permutations = core.count_permutations_paired_samples(
            n_groups, n_meas
        )
    assert null_dist.shape == (n_permutations,)


@pytest.mark.parametrize("n_permutations", [3, 4, "all"])
@pytest.mark.parametrize("with_replacement", [True, False])
@pytest.mark.parametrize("stat_func", [
    mstats.studentt_ind,
    mstats.welcht_ind,
    mstats.mannwhitneyu,
    mstats.f_oneway,
    mstats.kruskal
])
@pytest.mark.parametrize("var_func", [np.max, np.min])
@pytest.mark.parametrize("side", ["one", "two"])
@pytest.mark.parametrize("n_samples", [2, 3])
def test_permute_unpaired_samples(
    n_permutations,
    with_replacement,
    stat_func,
    var_func,
    side,
    n_samples,
    n_meas=3,
    n_vars=2
):
    """Test permutation test of unpaired samples."""
    X = [np.random.random((n_meas, n_vars)) for _ in range(n_samples)]

    null_dist = core.permute_unpaired_samples(
        X,
        n_permutations=n_permutations,
        with_replacement=with_replacement,
        stat_func=stat_func,
        var_func=var_func,
        side=side,
    )

    if n_permutations == "all":
        n_permutations = core.count_permutations_unpaired_samples(
            helpers.get_list_meas(X)
        )
    assert null_dist.shape == (n_permutations,)


@pytest.mark.parametrize("stat_func", [mstats.f_oneway, mstats.kruskal])
@pytest.mark.parametrize("list_meas", [[2, 2, 2], [1, 2, 3]])
def test_permute_unpaired_samples_exact(stat_func, list_meas, n_vars=2):
    """Test exact permutation test of more than two unpaired samples.

    When the number of requested permutations exceeds the number of possible
    permutations, all permutations must be tested, whatever the number of
    samples.
    """
    X = [np.random.random((n_meas, n_vars)) for n_meas in list_meas]
    n_perms_max = core.count_permutations_unpaired_samples(list_meas)

    null_dist = core.permute_unpaired_samples(
        X,
        n_permutations=10 * n_perms_max,
        with_replacement=True,
        stat_func=stat_func,
        var_func=np.max,
        side="one",
    )
    assert null_dist.shape == (n_perms_max,)

    # first permutation is the null permutation
    stat_obs = np.max(stat_func(np.concatenate(X, axis=0), list_meas))
    assert null_dist[0] == pytest.approx(stat_obs)


###############################################################################


@pytest.mark.parametrize("n", range(2, 9))
def test_get_permutation_measurements(n):
    """Test permutations along measurements.

    Parameter
    ---------
    n : int
        Length of samples that will be tested. Do not use values over 8, since
        it would take too long to permute completely.
    """
    max_perms = core.count_permutation_measurements(n)
    # get all permutations
    perms = []
    for p in range(max_perms):
        perm = core.get_permutation_measurements(n, p)
        perms.append(perm)

    # uniqueness: there should be exactly max_perms permutations,
    # and using a set will help determine if there are repeated results
    permutations = set(tuple(perm) for perm in perms)
    assert len(permutations) == max_perms, (
        "Generated permutations are not unique."
    )

    # null and reverse permutations
    inds = list(range(n))
    assert perms[0] == inds, "First permutation is not the null permutation."
    assert perms[-1] == list(reversed(inds)), (
        "Last permutation is not the reverse permutation."
    )


@pytest.mark.parametrize("n", range(2, 15))
def test_get_permutation_2_paired_samples(n):
    """Test permutations for two paired samples.

    Parameter
    ---------
    n : int
        Length of samples that will be tested.
    """
    max_perms = core.count_permutations_paired_samples(2, n)
    # get all permutations
    perms = []
    for p in range(max_perms):
        perm = core.get_permutation_2_paired_samples(n, p)
        perms.append(perm)

    # uniqueness: there should be exactly max_perms permutations,
    # and using a set will help determine if there are repeated results
    permutations = set(tuple(map(tuple, perm)) for perm in perms)
    assert len(permutations) == max_perms, (
        "Generated permutations are not unique."
    )

    # null and full permutations
    assert all(v == 1 for v in perms[0]), (
        "First permutation is not the null permutation."
    )
    assert all(v == -1 for v in perms[-1]), (
        "Last permutation is not the full permutation."
    )


@pytest.mark.parametrize("n1", range(2, 14))
@pytest.mark.parametrize("n2", range(2, 10))
def test_get_permutation_unpaired_samples(n1, n2):
    """Test permutations for unpaired samples.

    Parameters
    ----------
    n1 : int
        Length of first sample that will be tested.
    n2 : int
        Length of second sample that will be tested.
    """
    max_perms = core.count_permutations_unpaired_samples([n1, n2])
    # get all combinations
    combs = list(combinations(range(n1 + n2), n1))
    # get all permutations
    perms = []
    for p in range(max_perms):
        perm = core.get_permutation_unpaired_samples([n1, n2], p)
        perms.append(perm)

    # order: permutations follow the order of itertools.combinations
    for perm, comb in zip(perms, combs):
        assert perm[:n1] == list(comb)
        assert perm[n1:] == [i for i in range(n1 + n2) if i not in comb]

    # uniqueness: there should be exactly max_perms permutations,
    # and using a set will help determine if there are repeated results
    permutations = set(tuple(perm) for perm in perms)
    assert len(permutations) == max_perms, (
        "Generated permutations are not unique."
    )

    # null permutation
    assert perms[0] == list(range(n1 + n2)), (
        "First permutation is not the null permutation."
    )


@pytest.mark.parametrize("list_meas", [
    [2, 2, 2],
    [1, 2, 3],
    [3, 1, 2, 2],
    [2, 2, 2, 2],
])
def test_get_permutation_unpaired_samples_multi(list_meas):
    """Test permutations for more than two unpaired samples."""
    n_meas = sum(list_meas)
    max_perms = core.count_permutations_unpaired_samples(list_meas)
    splits = np.cumsum(list_meas)[:-1]

    perms, partitions = [], set()
    for p in range(max_perms):
        perm = core.get_permutation_unpaired_samples(list_meas, p)
        perms.append(perm)

        # each permutation must be a permutation of all indices
        assert sorted(perm) == list(range(n_meas))
        # partition into samples, ignoring order inside each sample
        partitions.add(tuple(
            tuple(sorted(sample)) for sample in np.split(perm, splits)
        ))

    # uniqueness: there should be exactly max_perms partitions
    assert len(partitions) == max_perms, (
        "Generated permutations are not unique."
    )

    # null permutation
    assert perms[0] == list(range(n_meas)), (
        "First permutation is not the null permutation."
    )


@pytest.mark.parametrize("perm_number", [-1, 20])
def test_get_permutation_unpaired_samples_errors(perm_number):
    """Test out-of-range permutation numbers."""
    with pytest.raises(IndexError):
        core.get_permutation_unpaired_samples([3, 3], perm_number)
