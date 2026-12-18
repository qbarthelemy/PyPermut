# P*y*&#43004;*ermut*

[![Code PythonVersion](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![Tests](https://github.com/qbarthelemy/PyPermut/actions/workflows/testing.yml/badge.svg?branch=main&event=push)](https://github.com/qbarthelemy/pypermut/actions)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green)](https://img.shields.io/badge/license-BSD--3--Clause-green)
[![Country](https://img.shields.io/badge/made%20in-France-blue)](https://img.shields.io/badge/made%20in-France-blue)

PyPermut is a Python package implementing permutation tests, for statistics and
machine learning.

PyPermut is distributed under the open source 3-clause BSD license.

## Description

In a nutshell, this package extends some parametric and non-parametric
[statistical tests of SciPy](https://docs.scipy.org/doc/scipy/reference/stats.html#hypothesis-tests-and-related-functions)
into permutation tests for multivariate samples, allowing the computation of
exact p-values and the correction for multiple tests.

Furthermore, this package offers several functions for machine learning, like a
generic permutation test for any metric based on the predictions of a model
(for eg, AUROC, AUPR, negative log-likelihood, etc).

#### Statistical tests

[Statistical hypothesis tests](https://en.wikipedia.org/wiki/Statistical_hypothesis_test)
are methods of statistical inference used to decide whether the data provide
sufficient evidence to reject a particular hypothesis.

Correlation tests:
- [Pearson product-moment correlation r test](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient),
- [Spearman rank-order correlation &#961; test](https://en.wikipedia.org/wiki/Spearman's_rank_correlation_coefficient).

Ordinal and numerical [location tests](https://en.wikipedia.org/wiki/Location_test):
- [Student's t-test for related samples](https://en.wikipedia.org/wiki/Student's_t-test#Dependent_t-test_for_paired_samples),
- [Student's t-test for independent samples](https://en.wikipedia.org/wiki/Student's_t-test#Independent_two-sample_t-test)
(and its adaptation into [Welch's unequal variances t-test](https://en.wikipedia.org/wiki/Welch's_t-test)),
- [Wilcoxon (signed-rank) T test](https://en.wikipedia.org/wiki/Wilcoxon_signed-rank_test),
- [Mann-Whitney U test](https://en.wikipedia.org/wiki/Mann-Whitney_U_test),
- [one-way ANOVA for independent samples](https://en.wikipedia.org/wiki/One-way_analysis_of_variance),
- [Kruskal-Wallis H test](https://en.wikipedia.org/wiki/Kruskal-Wallis_one-way_analysis_of_variance),
- [Friedman &#967;&#178; test](https://en.wikipedia.org/wiki/Friedman_test).

Trend analysis:
- [Page's trend test](https://en.wikipedia.org/wiki/Page%27s_trend_test).

#### Decision tree for statistical tests

![](/doc/fig_tree_statistical_tests.svg)

#### Permutations for statistical tests

This package implements several
[permutation tests](https://en.wikipedia.org/wiki/Permutation_tests)
(also called randomization tests).

In permutation tests, the null distribution is sampled by random permutations
of measurements. Making no hypothesis on the statistic distribution, the
p-value is defined as the proportion of the null distribution with test
statistic greater (or, for certain test statistic, lower) than or equal to the
test statistic of the observed data.
When all permutations are evaluated, these permutation tests give
[exact tests](https://en.wikipedia.org/wiki/Exact_test).

![](/doc/fig_approx_vs_exact.png)

In case of several variables, they naturally perform a correction for
[multiple tests](https://en.wikipedia.org/wiki/Multiple_comparisons_problem):
- rmax permutation test from Pearson r correlations,
- &#961;max permutation test from Spearman &#961; correlations,
- tmax permutation test from Student's t-tests for related samples,
- tmax permutation test from Student's t-tests for independent samples,
- Tmin permutation test from Wilcoxon T tests,
- Umin permutation test from Mann-Whitney U tests,
- Fmax permutation test from one-way ANOVAs for independent samples,
- Hmax permutation test from Kruskal-Wallis H tests,
- &#967;max permutation test from Friedman &#967;&#178; tests,
- Lmax permutation test from Page's L tests.

In the context of correlated variables, they efficiently correct the
[family-wise error rate](https://en.wikipedia.org/wiki/Family-wise_error_rate),
being an alternative to the well-known
[Bonferroni correction](https://en.wikipedia.org/wiki/Bonferroni_correction)
which would lead to an undesirable lack of statistical power.
These multiple variables can be useful to compute pairwise post-hoc tests.

## References

Westfall and Young, *Resampling-based multiple testing: examples and methods*
*for p-value adjustment*, Wiley-Blackwell, 1993.

Pesarin, *Multivariate Permutation Tests – With Applications in Biostatistics*,
Wiley-Blackwell, 2001.

Nichols and Holmes, "Nonparametric permutation tests for functional
neuroimaging: A primer with examples", *Human Brain Mapping*, vol 15, pp 1-25,
2001.

Edgington and Onghena, *Randomization Tests, Fourth Edition*, Chapman and
Hall/CRC, 2007.

## Installation

#### From sources

To install PyPermut as a standard module:
```shell 
pip install path/to/pypermut
```

To install PyPermut in editable / development mode, in the folder:
```shell
python setup.py develop
```

## How to use PyPermut

See `examples`.

## Testing

Use `pytest`.

## Authors

Quentin Barthélemy, an anonymous researcher and Louis Mayaud,
under the wisdom of [Marco Congedo](https://github.com/Marco-Congedo).
