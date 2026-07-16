"""
Compute the canonical per-pathogen × source × normalization summary stats.

Reads:  tables/normalization_correlations.tsv (per-site Spearman R,
        produced by compute_correlations.py).
Writes: tables/normalization_summary_stats.tsv — one row per
        (pathogen × source × normalization) combination.

Downstream consumers (figure scripts, SI tables, predictor analysis,
manuscript prose stats) load this table rather than re-running Wilcoxon /
BH-FDR / bootstraps independently, so significance stars, confidence
intervals, and summary counts stay identical across the paper.

Columns emitted:
  pathogen, source, normalization
  n_sites              number of paired site × lab combinations
  n_improved           sites with ΔR > 0
  n_degraded           sites with ΔR < 0
  n_tied               sites with ΔR == 0
  baseline_median_r    median R for A_total at this pathogen × source
  baseline_mean_r      same, mean
  normalized_median_r  median R for this normalization method
  normalized_mean_r    same, mean
  baseline_std_r       std dev of baseline R across sites
  normalized_std_r     std dev of normalized R across sites
  median_delta_r       paired ΔR median
  mean_delta_r         paired ΔR mean
  std_delta_r          std dev of paired ΔR across sites
  median_delta_r_ci95_low, median_delta_r_ci95_high  bootstrap 95% CI on
                       the median ΔR (10 000 resamples, percentile method)
  wilcoxon_p_raw       two-sided signed-rank p on paired ΔR, null median 0
  wilcoxon_p_bh        BH-FDR p within (pathogen × source) across the
                       7 non-baseline normalization methods
  stars                significance stars from the BH-FDR p (*, **, ***)

Inference is source-specific. WW-PCR cells use per-site Wilcoxon and
per-site bootstrap CI because each site is paired with its own per-site
PCR comparison series — ΔR values are independent across sites. Epic and
NHSN cells use state-level Wilcoxon (on per-state mean ΔR) and a cluster
bootstrap that resamples states with replacement because the comparison
series is state-aggregated; all sites within a state share the same
comparison and their ΔR values are clustered.

Following the manuscript Methods: Wilcoxon is applied only when the
effective unit count (sites for PCR, states for Epic/NHSN) is at least
``MIN_SITES_FOR_WILCOXON`` (= 6); rows with fewer get NaN p-values.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent))
from compute_correlations import load_correlations
from inference import (
    MIN_SITES_FOR_WILCOXON, BOOTSTRAP_SAMPLES, BOOTSTRAP_ALPHA, BOOTSTRAP_SEED,
    stars_from_p as _stars_from_p,
    bootstrap_median_ci as _bootstrap_median_ci,
    wilcoxon_p as _wilcoxon_p,
    cluster_bootstrap_median_ci as _cluster_bootstrap_median_ci,
    state_wilcoxon_p as _state_wilcoxon_p,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OUT = _REPO_ROOT / "tables" / "normalization_summary_stats.tsv"

NORM_METHODS = ["rrna", "pmmov", "tobrfv", "tobamovirus",
                 "human", "crassvirales", "sabc"]


def compute_from_corr(corr, extra_norms=()):
    """Build the enriched summary table from a correlation DataFrame.

    ``extra_norms`` lets investigations include synthetic normalization
    keys alongside the canonical NORM_METHODS without modifying the
    module-level constant.
    """
    methods = list(NORM_METHODS) + [m for m in extra_norms if m not in NORM_METHODS]

    # Baseline R per (pathogen × source × site). Also carry `state` so
    # that source-specific cluster-aware inference can group by it for
    # Epic and NHSN cells.
    base_cols = ["pathogen", "source", "site_name", "spearman_r"]
    if "state" in corr.columns:
        base_cols.insert(3, "state")
    ra = corr[corr["mgs_normalization"] == "ra"][base_cols].rename(
        columns={"spearman_r": "r_ra"})

    rows = []
    for (pathogen, source), ra_sub in ra.groupby(["pathogen", "source"]):
        baseline = ra_sub["r_ra"].dropna()
        baseline_median = float(baseline.median()) if len(baseline) else np.nan
        baseline_mean = float(baseline.mean()) if len(baseline) else np.nan
        baseline_std = float(baseline.std(ddof=1)) if len(baseline) > 1 else np.nan

        # Sites in WW-PCR cells have their own per-site comparison series,
        # so ΔR values across sites are independent and per-site Wilcoxon
        # + bootstrap apply. Epic and NHSN comparison series are state-
        # aggregated, so all sites within a state share the same
        # comparison; ΔR values are clustered by state and require
        # state-level Wilcoxon + cluster bootstrap to avoid anti-
        # conservative inference.
        use_state_cluster = source in ("epic", "nhsn") and "state" in ra_sub.columns

        # Paired ΔR for every norm at this (pathogen, source)
        method_deltas = {}
        for norm in methods:
            n_sub = corr[(corr["pathogen"] == pathogen)
                         & (corr["source"] == source)
                         & (corr["mgs_normalization"] == norm)][
                ["site_name", "spearman_r"]
            ].rename(columns={"spearman_r": "r_n"})
            merged = ra_sub.merge(n_sub, on=["site_name"]).dropna(
                subset=["r_ra", "r_n"])
            merged = merged.copy()
            merged["delta_r"] = merged["r_n"] - merged["r_ra"]
            method_deltas[norm] = merged

        # Raw Wilcoxon p per method (source-appropriate), then BH-FDR
        # within (pathogen × source) across normalization methods.
        if use_state_cluster:
            raw_p = {norm: _state_wilcoxon_p(md["delta_r"].values,
                                              md["state"].values)
                      for norm, md in method_deltas.items()}
        else:
            raw_p = {norm: _wilcoxon_p(md["delta_r"].values)
                      for norm, md in method_deltas.items()}
        valid_keys = [k for k, v in raw_p.items()
                       if v is not None and not np.isnan(v)]
        if valid_keys:
            _, bh_corrected, _, _ = multipletests(
                [raw_p[k] for k in valid_keys], method="fdr_bh")
            bh_p = {k: float(bh_corrected[i]) for i, k in enumerate(valid_keys)}
        else:
            bh_p = {}
        for k in raw_p:
            bh_p.setdefault(k, np.nan)

        # Emit one row per normalization (including baseline for completeness)
        rows.append({
            "pathogen": pathogen, "source": source,
            "normalization": "ra",
            "n_sites": int(len(baseline)),
            "n_improved": np.nan, "n_degraded": np.nan, "n_tied": np.nan,
            "baseline_median_r": baseline_median,
            "baseline_mean_r": baseline_mean,
            "baseline_std_r": baseline_std,
            "normalized_median_r": baseline_median,
            "normalized_mean_r": baseline_mean,
            "normalized_std_r": baseline_std,
            "median_delta_r": 0.0, "mean_delta_r": 0.0, "std_delta_r": 0.0,
            "median_delta_r_ci95_low": 0.0, "median_delta_r_ci95_high": 0.0,
            "wilcoxon_p_raw": np.nan, "wilcoxon_p_bh": np.nan, "stars": "",
        })
        for norm in methods:
            md = method_deltas[norm]
            dr = md["delta_r"].values
            n = len(md)
            p_raw = raw_p[norm]
            p_bh = bh_p.get(norm, np.nan)
            if use_state_cluster:
                med_dr, ci_lo, ci_hi = _cluster_bootstrap_median_ci(
                    dr, md["state"].values)
            else:
                med_dr, ci_lo, ci_hi = _bootstrap_median_ci(dr)
            r_norm_vals = md["r_n"].dropna()
            norm_std = (float(r_norm_vals.std(ddof=1))
                         if len(r_norm_vals) > 1 else np.nan)
            dr_std = float(np.std(dr, ddof=1)) if len(dr) > 1 else np.nan
            rows.append({
                "pathogen": pathogen, "source": source,
                "normalization": norm,
                "n_sites": n,
                "n_improved": int((dr > 0).sum()),
                "n_degraded": int((dr < 0).sum()),
                "n_tied": int((dr == 0).sum()),
                "baseline_median_r": baseline_median,
                "baseline_mean_r": baseline_mean,
                "baseline_std_r": baseline_std,
                "normalized_median_r": float(md["r_n"].median()) if n else np.nan,
                "normalized_mean_r": float(md["r_n"].mean()) if n else np.nan,
                "normalized_std_r": norm_std,
                "median_delta_r": med_dr,
                "mean_delta_r": float(np.mean(dr)) if n else np.nan,
                "std_delta_r": dr_std,
                "median_delta_r_ci95_low": ci_lo,
                "median_delta_r_ci95_high": ci_hi,
                "wilcoxon_p_raw": p_raw,
                "wilcoxon_p_bh": p_bh,
                "stars": _stars_from_p(p_bh),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["pathogen", "source", "normalization"]).reset_index(
        drop=True)
    return df


def compute():
    return compute_from_corr(load_correlations())


def run():
    df = compute()
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUT, sep="\t", index=False,
              float_format=lambda x: f"{x:.6f}" if not pd.isna(x) else "")
    print(f"Wrote {len(df)} rows to {_OUT}")
    # Quick sanity summary
    sig = df[df["stars"] != ""]
    print(f"  Rows with BH-FDR significance: {len(sig)}")
    print(f"  Distinct (pathogen, source): "
          f"{df.groupby(['pathogen','source']).ngroups}")
    return df


if __name__ == "__main__":
    run()
