"""
Sensitivity of ΔR statistics to the MMWR smoothing window.

Re-runs the per-(site × pathogen × normalization × source) correlation
pipeline with smoothing windows of 1, 3, 5, and 7 MMWR weeks (default
in the manuscript is 5; window=1 is the unsmoothed baseline) and
re-computes the canonical summary statistics (per-pathogen × source ×
normalization median ΔR, paired Wilcoxon p, BH-FDR correction,
bootstrap 95% CI on median ΔR).

Writes ``tables/sensitivity_smoothing_window_wide.tsv`` with a two-row
header mirroring ``normalization_summary_wide.tsv``, but with smoothing
window (1 / 3 / 5 / 7 weeks) as the top-level column group instead of
clinical source. Rows are keyed by (Pathogen, Source, Normalization);
one row per combination.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_correlations as cc
import smoothing
from compute_summary_stats import compute_from_corr, NORM_METHODS
from smoothing import calculate_mmwr_smoothed_trend

_OUT = Path(__file__).resolve().parent.parent / "tables" / "sensitivity_smoothing_window_wide.tsv"
WINDOWS = [1, 3, 5, 7]

# Display orderings mirror ``generate_normalization_summary_table.py``.
from plot_config import NORM_LABELS_PLAIN, NORM_ORDER

PATHOGEN_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)",
    "RSV", "HMPV", "Norovirus", "Rotavirus", "Enterovirus D68",
]
PATHOGEN_DISPLAY = {"Enterovirus D68": "EV-D68"}
SOURCES = [
    ("pcr", "Wastewater PCR"),
    ("epic", "Epic Cosmos clinical encounters"),
    ("nhsn", "NHSN HRD hospital admissions"),
]
METRICS = ["Mean R", "Median R", "Improved", "Mean ΔR",
           "Median ΔR", "P value"]


def _make_smoother(window):
    """Drop-in replacement for ``compute_correlations._smooth`` that
    threads ``smooth_window`` through to ``calculate_mmwr_smoothed_trend``.
    Forwards the ``kernel`` keyword introduced for source-specific
    inference (Epic/NHSN and WW-MGS → arithmetic, WW-PCR → log1p)."""
    def smoother(df, date_col, value_col, kernel="log1p"):
        valid = df[df[value_col].notna() & (df[value_col] >= 0)].copy()
        if valid.empty:
            return None
        s = calculate_mmwr_smoothed_trend(
            valid, date_col, value_col, smooth_window=window, kernel=kernel)
        return s if not s.empty else None
    return smoother


def _run_window(window):
    """Compute correlations + per-(pathogen × source × norm) summary at
    a given smoothing window. ``compute_all_correlations`` sets the
    headline ``include`` flag (n_weeks ≥ MIN_OVERLAP_WEEKS *and*
    comp_nonzero_weeks / mgs_nonzero_weeks ≥ MIN_NONZERO_WEEKS); we
    inherit it rather than re-deriving with a looser criterion."""
    original = cc._smooth
    cc._smooth = _make_smoother(window)
    try:
        corr = cc.compute_all_correlations()
    finally:
        cc._smooth = original
    included = corr[corr["spearman_r"].notna() & corr["include"]].copy()
    summary = compute_from_corr(included)
    return corr, summary


def build_table():
    """Return a long table with one row per (pathogen, source, normalization,
    window), plus a wide form keyed by (pathogen, source, normalization)
    with window-specific metric columns."""
    keys = ["pathogen", "source", "normalization"]
    keep = ["n_sites", "n_improved",
            "normalized_mean_r", "normalized_median_r",
            "mean_delta_r", "median_delta_r",
            "median_delta_r_ci95_low", "median_delta_r_ci95_high",
            "wilcoxon_p_bh", "stars"]

    per_window = {}
    per_corr = {}
    for w in WINDOWS:
        print(f"\n=== Smoothing window = {w} MMWR weeks ===")
        corr, summ = _run_window(w)
        per_corr[w] = corr
        sub = summ[keys + keep].copy()
        sub = sub.rename(columns={c: f"{c}_w{w}" for c in keep})
        per_window[w] = sub
        sig = (summ["stars"] != "").sum()
        print(f"  rows with BH-significant ΔR: {sig}")

    merged = per_window[WINDOWS[0]]
    for w in WINDOWS[1:]:
        merged = merged.merge(per_window[w], on=keys, how="outer")
    norm_order = ["ra"] + list(NORM_METHODS)
    merged["_o"] = merged["normalization"].map(
        {n: i for i, n in enumerate(norm_order)}).fillna(99)
    merged = merged.sort_values(["pathogen", "source", "_o"]).drop(columns="_o")
    return merged, per_corr


def _category(stars):
    if pd.isna(stars) or stars == "":
        return "ns"
    return stars  # "*", "**", "***"


def _summarize_stability(table):
    print("\n=== Stability summary across windows ===")
    # Per-window significance counts (excluding baseline rows where ΔR is 0)
    nb = table[table["normalization"] != "ra"]
    for w in WINDOWS:
        sig = (nb[f"stars_w{w}"].fillna("") != "").sum()
        n = nb[f"n_sites_w{w}"].notna().sum()
        print(f"  window {w}: {sig}/{n} non-baseline rows BH-significant")

    # Significance-category flips between each window and the manuscript
    # default (5 weeks).
    nb = nb.copy()
    for w in WINDOWS:
        nb[f"cat_w{w}"] = nb[f"stars_w{w}"].apply(_category)
    any_flip = pd.Series(False, index=nb.index)
    for w in WINDOWS:
        if w == 5:
            continue
        flips = (nb[f"cat_w{w}"] != nb["cat_w5"])
        any_flip = any_flip | flips
        print(f"  significance-category flips {w}↔5: {int(flips.sum())}")
    print(f"  rows where any window disagrees with w=5: {int(any_flip.sum())}")

    # Max swing in median ΔR
    dr_cols = [f"median_delta_r_w{w}" for w in WINDOWS]
    nb["_max_minus_min"] = nb[dr_cols].max(axis=1) - nb[dr_cols].min(axis=1)
    worst = nb.sort_values("_max_minus_min", ascending=False).head(8)
    print("\n  Largest median ΔR swings across windows (top 8):")
    cols = ["pathogen", "source", "normalization"] + dr_cols + ["_max_minus_min"]
    print(worst[cols].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # Rows where any window swings the sign of median ΔR
    sign_flip = nb[(nb[dr_cols] > 0).any(axis=1) & (nb[dr_cols] < 0).any(axis=1)]
    print(f"\n  Rows whose median ΔR changes sign across windows: {len(sign_flip)}")
    if len(sign_flip):
        print(sign_flip[cols[:-1]].to_string(
            index=False, float_format=lambda x: f"{x:+.3f}"))

    # Rows that gain or lose significance (ns ↔ */**/***)
    nb["any_sig"] = nb[[f"cat_w{w}" for w in WINDOWS]].apply(
        lambda r: any(c in {"*", "**", "***"} for c in r), axis=1)
    nb["any_ns"] = nb[[f"cat_w{w}" for w in WINDOWS]].apply(
        lambda r: any(c == "ns" for c in r), axis=1)
    unstable_sig = nb[nb["any_sig"] & nb["any_ns"]]
    print(f"\n  Rows where significance flips on/off across windows: "
          f"{len(unstable_sig)}")
    if len(unstable_sig):
        cols2 = (["pathogen", "source", "normalization"]
                 + [f"n_sites_w{w}" for w in WINDOWS]
                 + [f"wilcoxon_p_bh_w{w}" for w in WINDOWS]
                 + [f"stars_w{w}" for w in WINDOWS])
        print(unstable_sig[cols2].to_string(index=False))


def _fmt_p(p):
    if pd.isna(p):
        return ""
    s = f"{p:.2e}"
    mantissa, exp = s.split("e")
    return f"{mantissa}e{int(exp):+d}"


def _fmt_r(v):
    return "" if pd.isna(v) else f"{v:.3f}"


def _fmt_dr(v):
    return "" if pd.isna(v) else f"{v:+.3f}"


def _fmt_ci(lo, hi):
    if pd.isna(lo) or pd.isna(hi):
        return ""
    return f"[{lo:+.3f}, {hi:+.3f}]"


def _fmt_improved(n_imp, n_total):
    if pd.isna(n_imp) or pd.isna(n_total):
        return ""
    return f"{int(n_imp)}/{int(n_total)}"


def _cells_for_window(row_w, is_baseline):
    """Return the metric block for one window at one
    (pathogen × source × normalization)."""
    if row_w is None or pd.isna(row_w.get("normalized_mean_r")):
        return [""] * len(METRICS)
    if is_baseline:
        return [_fmt_r(row_w["normalized_mean_r"]),
                _fmt_r(row_w["normalized_median_r"]),
                "—", "—", "—", "—"]
    return [_fmt_r(row_w["normalized_mean_r"]),
            _fmt_r(row_w["normalized_median_r"]),
            _fmt_improved(row_w.get("n_improved"), row_w.get("n_sites")),
            _fmt_dr(row_w.get("mean_delta_r")),
            _fmt_dr(row_w.get("median_delta_r")),
            _fmt_p(row_w.get("wilcoxon_p_bh"))]


def _build_wide_rows(table):
    """Emit one row per (pathogen × source × normalization) with the three
    smoothing windows as side-by-side column blocks."""
    lookup = {(r["pathogen"], r["source"], r["normalization"]): r
              for _, r in table.iterrows()}
    rows = []
    src_keys = [k for k, _ in SOURCES]
    for pathogen in PATHOGEN_ORDER:
        display_path = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        for src_key, src_label in SOURCES:
            for norm in NORM_ORDER:
                key = (pathogen, src_key, norm)
                if key not in lookup:
                    continue
                row = lookup[key]
                cells = [display_path, src_label, NORM_LABELS_PLAIN[norm]]
                for w in WINDOWS:
                    cells_w = {c: row.get(f"{c}_w{w}") for c in [
                        "n_sites", "n_improved", "normalized_mean_r",
                        "normalized_median_r", "mean_delta_r",
                        "median_delta_r", "median_delta_r_ci95_low",
                        "median_delta_r_ci95_high", "wilcoxon_p_bh",
                    ]}
                    cells.extend(_cells_for_window(
                        cells_w, is_baseline=(norm == "ra")))
                rows.append(cells)
    return rows


def run():
    table, _ = build_table()
    _summarize_stability(table)

    rows = _build_wide_rows(table)
    # Two-row header mirroring normalization_summary_wide.tsv
    h1 = ["", "", ""] + sum(
        [[f"{w}-week smoothing"] + [""] * (len(METRICS) - 1) for w in WINDOWS],
        [])
    h2 = ["Pathogen", "Source", "Normalization"] + METRICS * len(WINDOWS)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT, "w", encoding="utf-8") as f:
        f.write("\t".join(h1) + "\n")
        f.write("\t".join(h2) + "\n")
        for row in rows:
            f.write("\t".join(str(c) for c in row) + "\n")
    print(f"\nWrote {len(rows)} rows to {_OUT}")
    return table


if __name__ == "__main__":
    run()
