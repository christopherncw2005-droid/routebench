"""Statistics for comparing strategies: proportion tests, Welch t-tests, bootstrap
intervals, effect sizes, sample-ratio-mismatch checks and sample-size planning."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class ProportionTest:
    p_control: float
    p_treatment: float
    diff: float                 # treatment - control
    ci_low: float
    ci_high: float
    p_value: float              # two-sided, H0: diff = 0
    cohens_h: float
    n_control: int
    n_treatment: int
    margin: float | None = None
    p_noninferiority: float | None = None   # one-sided, H0: diff <= -margin

    def as_dict(self) -> dict:
        return asdict(self)


def two_proportion_test(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05,
                        margin: float | None = None) -> ProportionTest:
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    h = 2 * math.asin(math.sqrt(p_t)) - 2 * math.asin(math.sqrt(p_c))
    p_ni = None
    if margin is not None:
        p_ni = float(stats.norm.sf((diff + margin) / se)) if se > 0 else float(diff <= -margin)
    return ProportionTest(p_c, p_t, diff, diff - z_crit * se, diff + z_crit * se, p_value, h, n_c, n_t,
                          margin, p_ni)


@dataclass
class MeanTest:
    mean_control: float
    mean_treatment: float
    diff: float
    ci_low: float
    ci_high: float
    relative_change: float
    p_value: float
    cohens_d: float

    def as_dict(self) -> dict:
        return asdict(self)


def welch_test(control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> MeanTest:
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    m_c, m_t = c.mean(), t.mean()
    v_c, v_t = c.var(ddof=1), t.var(ddof=1)
    n_c, n_t = len(c), len(t)
    se = math.sqrt(v_c / n_c + v_t / n_t)
    df = (v_c / n_c + v_t / n_t) ** 2 / ((v_c / n_c) ** 2 / (n_c - 1) + (v_t / n_t) ** 2 / (n_t - 1))
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    diff = m_t - m_c
    p_value = float(stats.ttest_ind(t, c, equal_var=False).pvalue)
    pooled_sd = math.sqrt(((n_c - 1) * v_c + (n_t - 1) * v_t) / (n_c + n_t - 2))
    d = diff / pooled_sd if pooled_sd > 0 else 0.0
    return MeanTest(float(m_c), float(m_t), float(diff), float(diff - t_crit * se), float(diff + t_crit * se),
                    float(diff / m_c) if m_c else float("nan"), p_value, float(d))


def bootstrap_quantile_ratio(control: np.ndarray, treatment: np.ndarray, q: float = 0.95,
                             n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Ratio of the q-th quantile (treatment / control) with a percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    point = np.quantile(t, q) / np.quantile(c, q)
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        ratios[b] = np.quantile(rng.choice(t, len(t)), q) / np.quantile(rng.choice(c, len(c)), q)
    lo, hi = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return {"quantile": q, "control": float(np.quantile(c, q)), "treatment": float(np.quantile(t, q)),
            "ratio": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, alpha: float = 0.05,
                          seed: int = 0) -> dict:
    """Mean of (b - a) over the same items, with a percentile bootstrap interval (offline comparisons)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b, float) - np.asarray(a, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def srm_check(n_control: int, n_treatment: int, expected_treatment_share: float = 0.5,
              threshold: float = 0.001) -> dict:
    """Chi-square test for sample ratio mismatch: is the observed split what the design intended?"""
    total = n_control + n_treatment
    expected = [total * (1 - expected_treatment_share), total * expected_treatment_share]
    chi2, p = stats.chisquare([n_control, n_treatment], expected)
    return {"n_control": n_control, "n_treatment": n_treatment,
            "observed_treatment_share": n_treatment / total, "expected_treatment_share": expected_treatment_share,
            "chi2": float(chi2), "p_value": float(p), "mismatch": bool(p < threshold)}


def sample_size_noninferiority(p: float, margin: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Requests per arm to show non-inferiority at `margin`, assuming no true difference."""
    z_a, z_b = stats.norm.ppf(1 - alpha), stats.norm.ppf(power)
    return math.ceil((z_a + z_b) ** 2 * 2 * p * (1 - p) / margin ** 2)
