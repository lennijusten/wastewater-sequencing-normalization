"""
Wide per-(pathogen × normalization) summary table with sources as
top-level column groups.

Reads ``tables/normalization_summary_stats.tsv`` (produced by
``compute_summary_stats.py``) and writes
``tables/normalization_summary_wide.tsv`` with a two-row header:
  row 1: source group (Wastewater PCR / Epic Cosmos clinical encounters /
         NHSN HRD hospital admissions)
  row 2: metric (Mean R, Median R, Improved, Mean ΔR, Median ΔR,
         Median ΔR 95% CI, P value)
"""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loaders import load_summary_stats
from plot_config import NORM_LABELS_PLAIN, NORM_ORDER

_OUT = Path(__file__).resolve().parent.parent / "tables" / "normalization_summary_wide.tsv"

# Ordering used in this table extends plot_config.PATHOGEN_ORDER with the
# combined-influenza row, which the headline figures show as a separate
# entity even though it shares samples with Influenza A and Influenza B.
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
           "Median ΔR", "Median ΔR 95% CI", "P value"]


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


def _cells_for(row, is_baseline):
    """Return six metric cells for one (pathogen × norm × source) entry."""
    if row is None:
        return [""] * len(METRICS)
    if is_baseline:
        return [_fmt_r(row["normalized_mean_r"]),
                _fmt_r(row["normalized_median_r"]),
                "—", "—", "—", "—", "—"]
    return [_fmt_r(row["normalized_mean_r"]),
            _fmt_r(row["normalized_median_r"]),
            _fmt_improved(row["n_improved"], row["n_sites"]),
            _fmt_dr(row["mean_delta_r"]),
            _fmt_dr(row["median_delta_r"]),
            _fmt_ci(row["median_delta_r_ci95_low"], row["median_delta_r_ci95_high"]),
            _fmt_p(row["wilcoxon_p_bh"])]


def build_wide_table():
    summ = load_summary_stats()
    lookup = {(r["pathogen"], r["source"], r["normalization"]): r
              for _, r in summ.iterrows()}

    rows = []
    for pathogen in PATHOGEN_ORDER:
        display_path = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        for norm in NORM_ORDER:
            cells = [display_path, NORM_LABELS_PLAIN[norm]]
            for src_key, _ in SOURCES:
                r = lookup.get((pathogen, src_key, norm))
                cells.extend(_cells_for(r, is_baseline=(norm == "ra")))
            rows.append(cells)
    return rows


def run():
    rows = build_wide_table()

    # Two-row header
    h1 = ["", ""] + sum([[label] + [""] * (len(METRICS) - 1)
                          for _, label in SOURCES], [])
    h2 = ["Pathogen", "Normalization"] + METRICS * len(SOURCES)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT, "w", encoding="utf-8") as f:
        f.write("\t".join(h1) + "\n")
        f.write("\t".join(h2) + "\n")
        for row in rows:
            f.write("\t".join(str(c) for c in row) + "\n")
    print(f"Wrote {len(rows)} rows to {_OUT}")
    return rows


if __name__ == "__main__":
    run()
