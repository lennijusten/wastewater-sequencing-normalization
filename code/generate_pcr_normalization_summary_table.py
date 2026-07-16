"""
Wide per-(PCR source × pathogen × normalization) summary table with
clinical comparators (Epic / NHSN) as top-level column groups.

Reads ``tables/si_pcr_normalization_correlations.tsv`` (produced by
``plot_si_pcr_normalization_comparison.py``) and writes
``tables/pcr_normalization_summary_wide.tsv`` with a two-row header
mirroring the WW-MGS summary table (``normalization_summary_wide.tsv``).

For each (PCR source, pathogen, PCR normalization), per-site Spearman R
against each clinical comparator is aggregated as mean R, median R, n,
improved count vs. the Raw baseline, mean/median ΔR with 95% bootstrap CI
(percentile, 10 000 resamples), and a two-sided Wilcoxon signed-rank
p-value (reported when n ≥ 6 paired observations; otherwise blank).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import (
    bootstrap_median_ci, cluster_bootstrap_median_ci,
    wilcoxon_p, state_wilcoxon_p,
)

_DETAIL = Path(__file__).resolve().parent.parent / "tables" / "si_pcr_normalization_correlations.tsv"
_OUT = Path(__file__).resolve().parent.parent / "tables" / "pcr_normalization_summary_wide.tsv"

PCR_NORM_LABELS = {
    "Raw": "Raw concentration",
    "PMMoV-norm": "PMMoV-normalized",
    "Flow-pop-norm": "Flow + population-normalized",
}
PCR_NORM_ORDER = ["Raw", "PMMoV-norm", "Flow-pop-norm"]

PCR_SOURCES = ["WW-SCAN", "NWSS"]

PATHOGEN_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "HMPV",
    "Norovirus GII", "Rotavirus", "Enterovirus D68",
]
PATHOGEN_DISPLAY = {"Norovirus GII": "Norovirus", "Enterovirus D68": "EV-D68"}

CLINICAL_SOURCES = [
    ("Epic Cosmos", "Epic Cosmos clinical encounters"),
    ("NHSN", "NHSN HRD hospital admissions"),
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


def _aggregate(detail):
    """One row per (pcr_source, pathogen, pcr_type, clinical_source).

    WW-PCR is paired against state-level clinical (Epic or NHSN) series,
    so sites within a state share the same comparison series. ΔR values
    are therefore clustered by state, and inference uses state-level
    Wilcoxon on per-state mean ΔR plus a cluster bootstrap CI on the
    median ΔR — matching the WW-MGS Epic / NHSN summary stats. P-values
    are BH-FDR corrected across all cells with a valid Wilcoxon test
    (≥ 6 distinct contributing states)."""
    from statsmodels.stats.multitest import multipletests

    out_rows = []
    pc = detail[detail["section"] == "WW-PCR vs Clinical"].copy()
    for pcr_source in PCR_SOURCES:
        for pathogen in PATHOGEN_ORDER:
            for pcr_type in PCR_NORM_ORDER:
                for clin_key, _clin_label in CLINICAL_SOURCES:
                    sub = pc[(pc["pcr_source"] == pcr_source)
                            & (pc["pathogen"] == pathogen)
                            & (pc["pcr_type"] == pcr_type)
                            & (pc["row_label"] == clin_key)]
                    if sub.empty:
                        continue
                    r = sub["spearman_r"].dropna()
                    if r.empty:
                        continue
                    cell = {
                        "pcr_source": pcr_source,
                        "pathogen": pathogen,
                        "pcr_type": pcr_type,
                        "clinical": clin_key,
                        "n_sites": int(len(r)),
                        "mean_r": float(r.mean()),
                        "median_r": float(r.median()),
                    }
                    if pcr_type != "Raw":
                        raw_sub = pc[(pc["pcr_source"] == pcr_source)
                                    & (pc["pathogen"] == pathogen)
                                    & (pc["pcr_type"] == "Raw")
                                    & (pc["row_label"] == clin_key)]
                        if not raw_sub.empty:
                            raw_by_site = raw_sub.set_index("site_name")["spearman_r"]
                            norm_by_site = sub.set_index("site_name")["spearman_r"]
                            state_by_site = sub.set_index("site_name")["state"]
                            common = raw_by_site.index.intersection(norm_by_site.index)
                            dr = (norm_by_site.loc[common]
                                   - raw_by_site.loc[common]).dropna()
                            if not dr.empty:
                                states = state_by_site.loc[dr.index].values
                                _, lo, hi = cluster_bootstrap_median_ci(
                                    dr.values, states)
                                cell.update({
                                    "n_paired": int(len(dr)),
                                    "n_improved": int((dr > 0).sum()),
                                    "mean_delta_r": float(dr.mean()),
                                    "median_delta_r": float(dr.median()),
                                    "median_delta_r_ci_lo": lo,
                                    "median_delta_r_ci_hi": hi,
                                    "wilcoxon_p_raw":
                                        state_wilcoxon_p(dr.values, states),
                                })
                    out_rows.append(cell)
    df = pd.DataFrame(out_rows)
    valid = df.get("wilcoxon_p_raw")
    if valid is not None:
        mask = valid.notna()
        if mask.sum() > 0:
            _, p_bh, _, _ = multipletests(df.loc[mask, "wilcoxon_p_raw"].values,
                                           method="fdr_bh")
            df.loc[mask, "wilcoxon_p"] = p_bh
    return df


def _cells_for(row, is_baseline):
    if row is None:
        return [""] * len(METRICS)
    if is_baseline:
        return [_fmt_r(row["mean_r"]),
                _fmt_r(row["median_r"]),
                "—", "—", "—", "—", "—"]
    return [_fmt_r(row["mean_r"]),
            _fmt_r(row["median_r"]),
            _fmt_improved(row.get("n_improved"), row.get("n_paired")),
            _fmt_dr(row.get("mean_delta_r")),
            _fmt_dr(row.get("median_delta_r")),
            _fmt_ci(row.get("median_delta_r_ci_lo"),
                    row.get("median_delta_r_ci_hi")),
            _fmt_p(row.get("wilcoxon_p"))]


def build_wide_table():
    detail = pd.read_csv(_DETAIL, sep="\t")
    summ = _aggregate(detail)
    lookup = {(r["pcr_source"], r["pathogen"], r["pcr_type"], r["clinical"]): r
              for _, r in summ.iterrows()}

    rows = []
    for pcr_source in PCR_SOURCES:
        for pathogen in PATHOGEN_ORDER:
            display_path = PATHOGEN_DISPLAY.get(pathogen, pathogen)
            # Which pcr_types appear for this (source, pathogen) anywhere?
            has_any = False
            row_block = []
            for pcr_type in PCR_NORM_ORDER:
                # Skip pcr_types that don't apply (e.g., Flow-pop-norm only at NWSS)
                appears = any((pcr_source, pathogen, pcr_type, c) in lookup
                              for c, _ in CLINICAL_SOURCES)
                if not appears:
                    continue
                cells = [pcr_source, display_path, PCR_NORM_LABELS[pcr_type]]
                for clin_key, _ in CLINICAL_SOURCES:
                    r = lookup.get((pcr_source, pathogen, pcr_type, clin_key))
                    cells.extend(_cells_for(r, is_baseline=(pcr_type == "Raw")))
                row_block.append(cells)
                has_any = True
            if has_any:
                rows.extend(row_block)
    return rows


def run():
    rows = build_wide_table()
    h1 = ["", "", ""] + sum([[label] + [""] * (len(METRICS) - 1)
                              for _, label in CLINICAL_SOURCES], [])
    h2 = ["PCR source", "Pathogen", "PCR Normalization"] + METRICS * len(CLINICAL_SOURCES)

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
