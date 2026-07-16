"""Sensitivity of ΔR statistics to the minimum comparison-side non-zero
weeks.

The main correlation pipeline requires at least ``MIN_OVERLAP_WEEKS``
overlapping MMWR weeks between WW-MGS and the comparison series but does
not filter on how many of those weeks have a non-zero comparison value.
For heavily-suppressed pathogens (norovirus, HMPV, rotavirus) on the
Epic side, this means a per-cell Spearman R can be driven by a handful
of non-zero points in an otherwise-flat series.

This script re-computes the canonical per-pathogen × source ×
normalization summary statistics under several thresholds on
``comp_nonzero_weeks`` (0 = no filter / main analysis, 5, 8). Output is
a wide table mirroring ``sensitivity_smoothing_window_wide.tsv`` and a
per-threshold included-cell tally.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_correlations import load_correlations
from compute_summary_stats import compute_from_corr, NORM_METHODS
from plot_config import NORM_LABELS_PLAIN, NORM_ORDER

_OUT = (Path(__file__).resolve().parent.parent
        / "tables" / "sensitivity_nonzero_weeks_wide.tsv")

THRESHOLDS = [0, 2, 5, 10, 15]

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


def _run_threshold(corr, k):
    """Restrict to cells with comp_nonzero_weeks >= k and recompute summary."""
    if k == 0:
        sub = corr
    else:
        sub = corr[corr["comp_nonzero_weeks"] >= k].copy()
    return sub, compute_from_corr(sub)


def build_table():
    # Load all cells (not just those passing the headline include flag)
    # and apply the other two criteria explicitly so the comp-non-zero
    # sweep is isolated to varying that one knob.
    from smoothing import MIN_OVERLAP_WEEKS
    from compute_correlations import MIN_NONZERO_WEEKS
    corr = load_correlations(included_only=False)
    corr = corr[corr["spearman_r"].notna()
                & (corr["n_weeks"] >= MIN_OVERLAP_WEEKS)
                & (corr["mgs_nonzero_weeks"] >= MIN_NONZERO_WEEKS)].copy()
    keys = ["pathogen", "source", "normalization"]
    keep = ["n_sites", "n_improved",
            "normalized_mean_r", "normalized_median_r",
            "mean_delta_r", "median_delta_r",
            "median_delta_r_ci95_low", "median_delta_r_ci95_high",
            "wilcoxon_p_bh", "stars"]

    per_k = {}
    for k in THRESHOLDS:
        sub, summ = _run_threshold(corr, k)
        n_cells = sub.groupby(["pathogen", "source"]).ngroups
        n_sig = (summ["stars"] != "").sum()
        print(f"  threshold k={k}: "
              f"{len(sub):>5d} included rows; "
              f"{n_cells} (pathogen × source) groups; "
              f"{n_sig} BH-significant non-baseline rows")
        out = summ[keys + keep].copy()
        out = out.rename(columns={c: f"{c}_k{k}" for c in keep})
        per_k[k] = out

    merged = per_k[THRESHOLDS[0]]
    for k in THRESHOLDS[1:]:
        merged = merged.merge(per_k[k], on=keys, how="outer")
    norm_order = ["ra"] + list(NORM_METHODS)
    merged["_o"] = merged["normalization"].map(
        {n: i for i, n in enumerate(norm_order)}).fillna(99)
    merged = merged.sort_values(["pathogen", "source", "_o"]).drop(columns="_o")
    return merged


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


def _fmt_improved(n_imp, n_total):
    if pd.isna(n_imp) or pd.isna(n_total):
        return ""
    return f"{int(n_imp)}/{int(n_total)}"


def _cells_for_threshold(row_k, is_baseline):
    if row_k is None or pd.isna(row_k.get("normalized_mean_r")):
        return [""] * len(METRICS)
    if is_baseline:
        return [_fmt_r(row_k["normalized_mean_r"]),
                _fmt_r(row_k["normalized_median_r"]),
                "—", "—", "—", "—"]
    return [_fmt_r(row_k["normalized_mean_r"]),
            _fmt_r(row_k["normalized_median_r"]),
            _fmt_improved(row_k.get("n_improved"), row_k.get("n_sites")),
            _fmt_dr(row_k.get("mean_delta_r")),
            _fmt_dr(row_k.get("median_delta_r")),
            _fmt_p(row_k.get("wilcoxon_p_bh"))]


def _build_wide_rows(table):
    lookup = {(r["pathogen"], r["source"], r["normalization"]): r
              for _, r in table.iterrows()}
    rows = []
    for pathogen in PATHOGEN_ORDER:
        display_path = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        for src_key, src_label in SOURCES:
            for norm in NORM_ORDER:
                key = (pathogen, src_key, norm)
                if key not in lookup:
                    continue
                row = lookup[key]
                cells = [display_path, src_label, NORM_LABELS_PLAIN[norm]]
                for k in THRESHOLDS:
                    cells_k = {c: row.get(f"{c}_k{k}") for c in [
                        "n_sites", "n_improved", "normalized_mean_r",
                        "normalized_median_r", "mean_delta_r",
                        "median_delta_r", "median_delta_r_ci95_low",
                        "median_delta_r_ci95_high", "wilcoxon_p_bh",
                    ]}
                    cells.extend(_cells_for_threshold(
                        cells_k, is_baseline=(norm == "ra")))
                rows.append(cells)
    return rows


def run():
    print("\n=== Comparison-side non-zero-weeks sensitivity sweep ===")
    table = build_table()
    rows = _build_wide_rows(table)

    h1 = ["", "", ""] + sum(
        [[f"comp_nonzero_weeks ≥ {k}"] + [""] * (len(METRICS) - 1)
         for k in THRESHOLDS], [])
    h2 = ["Pathogen", "Source", "Normalization"] + METRICS * len(THRESHOLDS)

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
