"""Inference helpers shared across the summary-stats and SI scripts.

Two flavours of paired ΔR inference:

  * Per-row (independent): each site has its own comparison series, so
    ΔR values across sites are independent. Use ``wilcoxon_p`` and
    ``bootstrap_median_ci``.

  * State-clustered: the comparison series is state-aggregated (Epic,
    NHSN), so all sites within a state share one series and their ΔR
    values are clustered. Use ``state_wilcoxon_p`` (signed-rank on
    per-state mean ΔR) and ``cluster_bootstrap_median_ci`` (resample
    states with replacement).

The Wilcoxon floor (``MIN_SITES_FOR_WILCOXON`` = 6 distinct units,
where a unit is a site for per-row inference and a state for
clustered inference) and the percentile bootstrap parameters (10 000
resamples, α = 0.05) match the manuscript Methods.
"""

import numpy as np
from scipy.stats import wilcoxon

MIN_SITES_FOR_WILCOXON = 6
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_ALPHA = 0.05
BOOTSTRAP_SEED = 42


def stars_from_p(p):
    """Significance stars used throughout the paper (*, **, ***)."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def _quantile_pairs(meds, levels):
    """Symmetric two-sided quantile pairs for each requested coverage
    level. ``levels`` may be a single float (e.g. 0.95) or an iterable
    of floats. Returns a dict ``{level: (lo, hi)}``."""
    out = {}
    for lvl in (levels if hasattr(levels, "__iter__") else [levels]):
        a = (1 - lvl) / 2
        lo, hi = np.quantile(meds, [a, 1 - a])
        out[lvl] = (float(lo), float(hi))
    return out


def bootstrap_median_quantile_intervals(values, levels,
                                         n=BOOTSTRAP_SAMPLES,
                                         seed=BOOTSTRAP_SEED):
    """Multi-level percentile bootstrap on the median, resampling rows
    with replacement. Returns ``(median, {level: (lo, hi)})``; every CI
    is ``(NaN, NaN)`` when fewer than ``MIN_SITES_FOR_WILCOXON`` non-NaN
    rows remain, matching the Wilcoxon p-value floor."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    nan_cis = {lvl: (np.nan, np.nan)
                for lvl in (levels if hasattr(levels, "__iter__") else [levels])}
    if v.size == 0:
        return np.nan, nan_cis
    median = float(np.median(v))
    if v.size < MIN_SITES_FOR_WILCOXON:
        return median, nan_cis
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    meds = np.median(v[idx], axis=1)
    return median, _quantile_pairs(meds, levels)


def bootstrap_median_ci(values, n=BOOTSTRAP_SAMPLES, alpha=BOOTSTRAP_ALPHA,
                         seed=BOOTSTRAP_SEED):
    """Percentile bootstrap CI on the median, resampling rows with
    replacement. Returns ``(median, ci_low, ci_high)``; CI bounds are
    NaN when fewer than ``MIN_SITES_FOR_WILCOXON`` non-NaN rows remain,
    matching the Wilcoxon p-value floor."""
    median, cis = bootstrap_median_quantile_intervals(
        values, levels=[1 - alpha], n=n, seed=seed)
    lo, hi = cis[1 - alpha]
    return median, lo, hi


def wilcoxon_p(delta_r):
    """Two-sided Wilcoxon signed-rank p on paired ΔR. Returns NaN if
    fewer than ``MIN_SITES_FOR_WILCOXON`` non-NaN values remain or if
    every paired ΔR is exactly zero."""
    arr = np.asarray(delta_r, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < MIN_SITES_FOR_WILCOXON:
        return np.nan
    try:
        _, p = wilcoxon(arr, alternative="two-sided")
        return float(p)
    except ValueError:
        return np.nan


def cluster_bootstrap_median_quantile_intervals(
        values, states, levels, n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """Multi-level percentile bootstrap on the median, resampling at the
    state (cluster) level. Each iteration samples states with
    replacement; all sites in a sampled state enter together. Returns
    ``(median, {level: (lo, hi)})``; every CI is ``(NaN, NaN)`` when
    fewer than ``MIN_SITES_FOR_WILCOXON`` distinct states remain."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(states)
    mask = ~np.isnan(v)
    v, s = v[mask], s[mask]
    nan_cis = {lvl: (np.nan, np.nan)
                for lvl in (levels if hasattr(levels, "__iter__") else [levels])}
    if v.size == 0:
        return np.nan, nan_cis
    median = float(np.median(v))
    unique_states = np.unique(s)
    if unique_states.size < MIN_SITES_FOR_WILCOXON:
        return median, nan_cis
    state_to_vals = {st: v[s == st] for st in unique_states}
    rng = np.random.default_rng(seed)
    meds = np.empty(n)
    for i in range(n):
        sampled = rng.choice(unique_states, size=unique_states.size,
                              replace=True)
        pool = np.concatenate([state_to_vals[st] for st in sampled])
        meds[i] = np.median(pool)
    return median, _quantile_pairs(meds, levels)


def cluster_bootstrap_median_ci(values, states, n=BOOTSTRAP_SAMPLES,
                                 alpha=BOOTSTRAP_ALPHA, seed=BOOTSTRAP_SEED):
    """Percentile bootstrap CI on the median, resampling at the state
    (cluster) level. Returns ``(median, ci_low, ci_high)``; CI bounds
    are NaN when fewer than ``MIN_SITES_FOR_WILCOXON`` distinct states
    remain."""
    median, cis = cluster_bootstrap_median_quantile_intervals(
        values, states, levels=[1 - alpha], n=n, seed=seed)
    lo, hi = cis[1 - alpha]
    return median, lo, hi


def state_wilcoxon_p(delta_r, states):
    """Two-sided Wilcoxon signed-rank p on per-state mean ΔR. Returns
    NaN if fewer than ``MIN_SITES_FOR_WILCOXON`` distinct states have a
    valid ΔR or if all per-state means are exactly zero."""
    arr = np.asarray(delta_r, dtype=float)
    s = np.asarray(states)
    mask = ~np.isnan(arr)
    arr, s = arr[mask], s[mask]
    if arr.size == 0:
        return np.nan
    state_means = np.array([arr[s == st].mean() for st in np.unique(s)])
    if state_means.size < MIN_SITES_FOR_WILCOXON:
        return np.nan
    try:
        _, p = wilcoxon(state_means, alternative="two-sided")
        return float(p)
    except ValueError:
        return np.nan
