"""Sensitivity of Epic ΔR statistics to the handling of suppressed cells.

Epic Cosmos suppresses cell values representing ten or fewer encounters
to protect patient privacy. The manuscript Methods treat suppressed
cells as zero (preserving low-incidence weeks as informative
observations). This script re-runs the correlation pipeline with
suppressed cells **dropped** instead (left as NaN, excluded from MMWR
aggregation) so the headline ΔR endpoints can be compared between the
two policies.

Output: ``tables/sensitivity_suppressed_values_wide.tsv`` — one row per
(pathogen × source × normalization) with the canonical per-cell stats
under each policy. Rows where source != "epic" are unaffected.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_correlations as cc
from compute_summary_stats import compute_from_corr, NORM_METHODS
from plot_config import NORM_LABELS_PLAIN, NORM_ORDER
import data_loaders

_OUT = (Path(__file__).resolve().parent.parent
        / "tables" / "sensitivity_suppressed_values_wide.tsv")

POLICIES = ["zero", "drop"]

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


def _run_policy(policy):
    """Re-run compute_all_correlations with a specific suppression policy."""
    original = data_loaders.load_epic_clinical
    data_loaders.load_epic_clinical = lambda: original(suppressed_handling=policy)
    # compute_correlations binds the symbol at import time; rebind so the
    # patched loader is what gets called.
    cc.load_epic_clinical = data_loaders.load_epic_clinical
    try:
        corr = cc.compute_all_correlations()
    finally:
        data_loaders.load_epic_clinical = original
        cc.load_epic_clinical = original
    corr["include"] = corr["n_weeks"] >= cc.MIN_OVERLAP_WEEKS
    included = corr[corr["spearman_r"].notna() & corr["include"]].copy()
    summary = compute_from_corr(included)
    return corr, summary


def build_table():
    keys = ["pathogen", "source", "normalization"]
    keep = ["n_sites", "n_improved",
            "normalized_mean_r", "normalized_median_r",
            "mean_delta_r", "median_delta_r",
            "median_delta_r_ci95_low", "median_delta_r_ci95_high",
            "wilcoxon_p_bh", "stars"]

    per_policy = {}
    for policy in POLICIES:
        print(f"\n=== suppressed_handling = {policy!r} ===")
        _, summary = _run_policy(policy)
        n_sig = (summary["stars"] != "").sum()
        print(f"  rows with BH-significant ΔR: {n_sig}")
        sub = summary[keys + keep].copy()
        sub = sub.rename(columns={c: f"{c}_{policy}" for c in keep})
        per_policy[policy] = sub

    merged = per_policy[POLICIES[0]]
    for policy in POLICIES[1:]:
        merged = merged.merge(per_policy[policy], on=keys, how="outer")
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


def _cells_for_policy(row, policy, is_baseline):
    cols = {c: row.get(f"{c}_{policy}") for c in [
        "n_sites", "n_improved", "normalized_mean_r",
        "normalized_median_r", "mean_delta_r",
        "median_delta_r", "wilcoxon_p_bh",
    ]}
    if pd.isna(cols.get("normalized_mean_r")):
        return [""] * len(METRICS)
    if is_baseline:
        return [_fmt_r(cols["normalized_mean_r"]),
                _fmt_r(cols["normalized_median_r"]),
                "—", "—", "—", "—"]
    return [_fmt_r(cols["normalized_mean_r"]),
            _fmt_r(cols["normalized_median_r"]),
            _fmt_improved(cols.get("n_improved"), cols.get("n_sites")),
            _fmt_dr(cols.get("mean_delta_r")),
            _fmt_dr(cols.get("median_delta_r")),
            _fmt_p(cols.get("wilcoxon_p_bh"))]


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
                for policy in POLICIES:
                    cells.extend(_cells_for_policy(
                        row, policy, is_baseline=(norm == "ra")))
                rows.append(cells)
    return rows


def run():
    print("\n=== Epic suppression-handling sensitivity sweep ===")
    table = build_table()
    rows = _build_wide_rows(table)

    h1 = ["", "", ""] + sum(
        [[f"suppressed = {p!r}"] + [""] * (len(METRICS) - 1)
         for p in POLICIES], [])
    h2 = ["Pathogen", "Source", "Normalization"] + METRICS * len(POLICIES)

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
