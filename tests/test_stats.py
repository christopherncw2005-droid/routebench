import numpy as np
import pytest
from scipy import stats

from routebench.abtest import assign_arm
from routebench.stats import (bootstrap_quantile_ratio, paired_bootstrap_diff, sample_size_noninferiority,
                              srm_check, two_proportion_test, welch_test)


def test_two_proportion_matches_textbook_values():
    r = two_proportion_test(450, 1000, 500, 1000)
    assert r.diff == pytest.approx(0.05)
    # pooled z-test: p = 0.475, se = sqrt(.475*.525*2/1000)
    z = 0.05 / np.sqrt(0.475 * 0.525 * 2 / 1000)
    assert r.p_value == pytest.approx(2 * stats.norm.sf(z))
    assert r.ci_low < 0.05 < r.ci_high


def test_noninferiority_direction():
    same = two_proportion_test(8800, 10000, 8790, 10000, margin=0.02)
    assert same.p_noninferiority < 0.05          # tiny drop, well inside the margin
    worse = two_proportion_test(8800, 10000, 8500, 10000, margin=0.02)
    assert worse.p_noninferiority > 0.5          # a 3-point drop is outside a 2-point margin


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 500), rng.normal(10.5, 3, 400)
    r = welch_test(a, b)
    assert r.p_value == pytest.approx(stats.ttest_ind(b, a, equal_var=False).pvalue)
    assert r.ci_low < r.diff < r.ci_high


def test_bootstrap_intervals_cover_the_truth_for_identical_samples():
    rng = np.random.default_rng(1)
    x = rng.lognormal(7, 0.4, 3000)
    y = rng.lognormal(7, 0.4, 3000)
    r = bootstrap_quantile_ratio(x, y, n_boot=500)
    assert r["ci_low"] < 1 < r["ci_high"]
    d = paired_bootstrap_diff(np.ones(100), np.ones(100))
    assert d == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_srm_flags_a_broken_split_only():
    assert not srm_check(5000, 5050)["mismatch"]
    assert srm_check(5000, 5600)["mismatch"]


def test_sample_size_grows_as_margin_shrinks():
    assert sample_size_noninferiority(0.88, 0.01) > sample_size_noninferiority(0.88, 0.02) * 3.5


def test_assignment_is_sticky_and_balanced():
    users = [f"u{i:05d}" for i in range(20000)]
    arms = [assign_arm("exp", u) for u in users]
    assert arms == [assign_arm("exp", u) for u in users]
    share = arms.count("treatment") / len(arms)
    assert 0.48 < share < 0.52
    # a different experiment reshuffles users
    assert arms != [assign_arm("exp2", u) for u in users]
