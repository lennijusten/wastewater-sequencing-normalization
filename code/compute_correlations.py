"""
Compute normalization correlations from the public dataset.

For each site × pathogen × normalization method × comparison source,
computes Spearman R between MMWR-smoothed WW-MGS and comparison time series.

Outputs: ``tables/normalization_correlations.tsv`` with one row per
(site, pathogen, source, mgs_normalization) and columns:

* ``spearman_r``, ``spearman_p`` — Spearman rank correlation and its
  asymptotic two-sided p-value on the inner-joined MMWR-smoothed series.
* ``n_weeks`` — number of MMWR weeks present in both series after
  smoothing.
* ``comp_nonzero_weeks`` — number of comparison-side observations with
  value > 0 within the WW-MGS date window for the site. Computed
  pre-smoothing on the raw comparison frame.
* ``mgs_nonzero_weeks`` — number of distinct MMWR weeks where the WW-MGS
  series has non-zero ``clade_counts`` at this site × pathogen.
* ``include`` is set when ``n_weeks >= MIN_OVERLAP_WEEKS`` *and* both
  ``comp_nonzero_weeks`` and ``mgs_nonzero_weeks`` ≥
  ``MIN_NONZERO_WEEKS``. The non-zero floor is the minimum at which
  Spearman R is defined on two distinct ranks per side; cells with zero
  or one non-zero week on either side produce undefined or degenerate
  correlations.

WW-MGS series and the clinical sources (Epic, NHSN) are smoothed with an
arithmetic mean; WW-PCR uses a log1p-shifted mean (``log1p(0) = 0`` keeps
it finite at zero). Zero values pass through the smoother; negatives and
NaNs are dropped before smoothing. See ``SOURCE_KERNELS`` in
``code/smoothing.py``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data_loaders import (
    load_abundance,
    load_nwss_pcr,
    load_wwscan_pcr,
    load_epic_clinical,
    load_nhsn_clinical,
    load_site_metadata,
    NORM_COLUMNS,
    PATHOGEN_CONFIG,
    NWSS_PATHOGEN_MAP,
)
from plot_config import get_state_for_site
from smoothing import (
    MGS_KERNEL,
    MIN_OVERLAP_WEEKS, MIN_NONZERO_WEEKS as _SMOOTHING_MIN_NONZERO,
    smooth_for_source,
    smooth_value_series as _smooth,
    spearman_on_smoothed as _spearman_on_smoothed,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TABLES_DIR = _REPO_ROOT / "tables"

# MIN_OVERLAP_WEEKS lives in `smoothing.py` (single source of truth for
# the correlation reporting threshold) and is re-exported here so other
# scripts that already do `from compute_correlations import
# MIN_OVERLAP_WEEKS` (notably sensitivity_smoothing_window.py) continue
# to work without an extra import path.

# Minimum number of non-zero comparison-side MMWR weeks required for a
# Spearman R to enter the headline analysis. Two is the minimum at which
# the rank correlation is defined on two distinct values on the
# comparison side; cells with zero or one non-zero comparison weeks
# produce undefined or degenerate Spearman estimates. Stricter
# thresholds (5, 10, 15) are explored in
# ``sensitivity_nonzero_weeks.py``.
# Re-exported from smoothing.py so callers that already import
# `MIN_NONZERO_WEEKS` from this module continue to work.
MIN_NONZERO_WEEKS = _SMOOTHING_MIN_NONZERO

# Pathogen × source availability
# pcr: NWSS (SC2, FluA, RSV) + WastewaterSCAN (extended pathogenset)
# epic: SC2, FluA, RSV, Norovirus, HMPV
# nhsn: SC2, FluA, RSV

PATHOGEN_SOURCES = [
    {"key": "sars-cov-2", "label": "SARS-CoV-2", "sources": ["pcr", "epic", "nhsn"]},
    # Influenza A and B: WW-PCR and Epic are subtype-specific lab-confirmed;
    # NHSN is not listed here because its "Total Influenza Admissions"
    # merges A + B at the reporting form level (Form 57.101) and is paired
    # against the combined row below.
    {"key": "influenza_a", "label": "Influenza A", "sources": ["pcr", "epic"]},
    {"key": "influenza_b", "label": "Influenza B", "sources": ["pcr", "epic"]},
    # Combined influenza: MGS Flu A + Flu B summed per sample, paired against
    # Epic ICD J09-J11 (general influenza, not lab-filtered) and NHSN's
    # A+B-combined lab-confirmed admissions. No WW-PCR row (subtype assays
    # are calibrated separately; summing copies/mL across them is not clean).
    {"key": "influenza_combined", "label": "Influenza (combined)",
     "sources": ["epic", "nhsn"]},
    {"key": "rsv", "label": "RSV", "sources": ["pcr", "epic", "nhsn"]},
    {"key": "hmpv", "label": "HMPV", "sources": ["pcr", "epic"]},
    {"key": "norovirus", "label": "Norovirus", "sources": ["epic"]},
    {"key": "norovirus_gii", "label": "Norovirus GII", "sources": ["pcr"]},
    {"key": "rotavirus", "label": "Rotavirus", "sources": ["pcr", "epic"]},
    {"key": "enterovirus_d68", "label": "Enterovirus D68", "sources": ["pcr"]},
]
# Note: Epic "Enterovirus" is general (not D-68 specific) — not used for EV-D68 comparison.
# Epic "Rotavirus" has heavy censoring — may yield few valid correlations.

# For clinical comparisons, map pathogen keys to the label used in clinical data
CLINICAL_PATHOGEN_LABELS = {
    "sars-cov-2": "SARS-CoV-2",
    "influenza_a": "Influenza A",
    "influenza_b": "Influenza B",
    "influenza_combined": "Influenza (combined)",
    "rsv": "RSV",
    "norovirus": "Norovirus",
    "hmpv": "HMPV",
    "rotavirus": "Rotavirus",
}


def compute_all_correlations():
    """Compute correlations for all site × pathogen × norm × source combos."""

    abundance = load_abundance()
    site_meta = load_site_metadata()
    nwss = load_nwss_pcr()
    wwscan = load_wwscan_pcr()
    epic = load_epic_clinical()
    nhsn = load_nhsn_clinical()

    norm_keys = list(NORM_COLUMNS.keys())
    rows = []

    for pcfg in PATHOGEN_SOURCES:
        path_key = pcfg["key"]
        path_label = pcfg["label"]
        config = PATHOGEN_CONFIG.get(path_key)
        if config is None:
            continue
        taxids = config["taxids"]

        # Get MGS data for this pathogen
        mgs = abundance[abundance["taxid"].isin(taxids)].copy()
        if mgs.empty:
            continue

        # For multi-taxid pathogens (e.g. Influenza combined = Flu A + Flu B),
        # sum ra_* columns across taxids within each sample so the downstream
        # correlation treats the pathogen as a single aggregated signal.
        # min_count=1 propagates all-NaN groups as NaN rather than 0.
        if len(taxids) > 1:
            group_cols = ["sample_id", "site_name", "date", "total_read_pairs"]
            ra_cols = [c for c in mgs.columns if c.startswith("ra_")]
            other_cols = [c for c in ["clade_counts"] if c in mgs.columns]
            sum_cols = ra_cols + other_cols
            mgs = mgs.groupby(group_cols, as_index=False)[sum_cols].sum(
                min_count=1)
            mgs["taxid"] = -1  # synthetic placeholder
            mgs["pathogen"] = path_label

        for site_name in sorted(mgs["site_name"].unique()):
            site_mgs = mgs[mgs["site_name"] == site_name].copy().sort_values("date")
            if site_mgs.empty:
                continue

            state = get_state_for_site(site_name)

            mgs_date_min = site_mgs["date"].min()
            mgs_date_max = site_mgs["date"].max()

            # Count distinct MMWR weeks where this site has any non-zero
            # WW-MGS clade reads. Symmetric to comp_nonzero_weeks.
            import epiweeks
            mgs_nonzero_mask = site_mgs["clade_counts"] > 0
            mgs_nonzero_weeks = (
                site_mgs.loc[mgs_nonzero_mask, "date"]
                .apply(lambda d: (epiweeks.Week.fromdate(d).year,
                                  epiweeks.Week.fromdate(d).week))
                .nunique()
            )

            for source in pcfg["sources"]:
                # Get comparison data: raw data for nonzero counting + smoothed for correlation
                comp_smoothed = None
                comp_nonzero_weeks = 0

                if source == "pcr":
                    # Prefer WastewaterSCAN data paper for matched sites
                    wwscan_label = "Norovirus GII" if path_key == "norovirus_gii" else path_label
                    site_ww = wwscan[(wwscan["site_name"] == site_name) &
                                      (wwscan["pathogen"] == wwscan_label)]
                    if not site_ww.empty:
                        comp_smoothed = _smooth(site_ww, "date", "concentration")
                        in_window = site_ww[(site_ww["date"] >= mgs_date_min) &
                                            (site_ww["date"] <= mgs_date_max)]
                        comp_nonzero_weeks = (in_window["concentration"] > 0).sum()

                    # Fall back to NWSS for sites without WW-SCAN match
                    if comp_smoothed is None:
                        site_nwss = nwss[(nwss["site_name"] == site_name) &
                                         (nwss["pathogen"] == path_label)]
                        if not site_nwss.empty:
                            comp_smoothed = _smooth(site_nwss, "date", "pcr_conc_raw")
                            in_window = site_nwss[(site_nwss["date"] >= mgs_date_min) &
                                                  (site_nwss["date"] <= mgs_date_max)]
                            comp_nonzero_weeks = (in_window["pcr_conc_raw"] > 0).sum()

                elif source == "epic":
                    clinical_label = CLINICAL_PATHOGEN_LABELS.get(path_key, path_label)
                    if state:
                        state_data = epic[(epic["state"] == state) &
                                           (epic["pathogen"] == clinical_label)]
                        if not state_data.empty:
                            comp_smoothed = smooth_for_source(
                                state_data, "date", "encounters", source)
                            in_window = state_data[(state_data["date"] >= mgs_date_min) &
                                                   (state_data["date"] <= mgs_date_max)]
                            comp_nonzero_weeks = (in_window["encounters"] > 0).sum()

                elif source == "nhsn":
                    clinical_label = CLINICAL_PATHOGEN_LABELS.get(path_key, path_label)
                    if state:
                        state_data = nhsn[(nhsn["state"] == state) &
                                           (nhsn["pathogen"] == clinical_label)]
                        if not state_data.empty:
                            val_col = "admissions" if "admissions" in state_data.columns else "encounters"
                            comp_smoothed = smooth_for_source(
                                state_data, "date", val_col, source)
                            in_window = state_data[(state_data["date"] >= mgs_date_min) &
                                                   (state_data["date"] <= mgs_date_max)]
                            comp_nonzero_weeks = (in_window[val_col] > 0).sum()

                if comp_smoothed is None:
                    continue

                # Compute correlation for each normalization method
                for norm_key in norm_keys:
                    norm_col = NORM_COLUMNS[norm_key]
                    if norm_col not in site_mgs.columns:
                        continue
                    mgs_smoothed = _smooth(site_mgs, "date", norm_col,
                                           kernel=MGS_KERNEL)
                    r, p, n_weeks = _spearman_on_smoothed(mgs_smoothed, comp_smoothed)

                    rows.append({
                        "site_name": site_name,
                        "state": state,
                        "pathogen": path_label,
                        "source": source,
                        "mgs_normalization": norm_key,
                        "spearman_r": r,
                        "spearman_p": p,
                        "n_weeks": n_weeks,
                        "comp_nonzero_weeks": comp_nonzero_weeks,
                        "mgs_nonzero_weeks": mgs_nonzero_weeks,
                    })


    df = pd.DataFrame(rows)
    df["include"] = ((df["n_weeks"] >= MIN_OVERLAP_WEEKS)
                     & (df["comp_nonzero_weeks"] >= MIN_NONZERO_WEEKS)
                     & (df["mgs_nonzero_weeks"] >= MIN_NONZERO_WEEKS))
    return df


def run():
    """Compute and save correlation table."""
    corr_df = compute_all_correlations()

    _TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _TABLES_DIR / "normalization_correlations.tsv"
    corr_df.to_csv(out_path, sep="\t", index=False)
    print(f"\nSaved {len(corr_df)} rows to {out_path}")

    # Print summary
    valid = corr_df[corr_df["spearman_r"].notna()]
    print(f"Valid correlations: {len(valid)}")
    print(f"Sites: {valid['site_name'].nunique()}")
    print(f"Pathogens: {sorted(valid['pathogen'].unique())}")
    print(f"Sources: {sorted(valid['source'].unique())}")

    return corr_df


def load_correlations(included_only=True):
    """Load pre-computed correlations (run compute_correlations.py first).

    Args:
        included_only: if True (default), return only rows with include=True
            and non-null spearman_r. Set to False to get all rows.
    """
    path = _TABLES_DIR / "normalization_correlations.tsv"
    if not path.exists():
        raise FileNotFoundError(
            f"Correlation table not found: {path}\n"
            f"Run: python code/compute_correlations.py"
        )
    df = pd.read_csv(path, sep="\t")

    # Unify norovirus labels: PCR uses "Norovirus GII" (matching WW-SCAN
    # assay specificity) but for display we merge into "Norovirus" alongside
    # Epic clinical data which uses the parent species.
    df.loc[df["pathogen"] == "Norovirus GII", "pathogen"] = "Norovirus"

    if included_only:
        return df[df["spearman_r"].notna() & (df["include"] == True)].copy()
    return df


if __name__ == "__main__":
    run()
