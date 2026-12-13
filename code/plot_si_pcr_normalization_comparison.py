#!/usr/bin/env python
"""
WW-PCR normalization source comparison.

Grid layout:
  Top rows = MGS normalization methods, columns = WW-SCAN | NWSS.
  Bottom 2 rows = WW-PCR vs clinical (Epic encounters, NHSN admissions),
                  columns = WW-SCAN | NWSS.

Within each panel: paired/grouped boxplots per pathogen showing
Spearman R for raw vs PMMoV-normalized (vs flow-pop for NWSS).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from data_loaders import (
    load_abundance, load_nwss_pcr, load_wwscan_pcr, NORM_COLUMNS,
    load_epic_clinical, load_nhsn_clinical, load_site_metadata,
)
from plot_config import get_state_for_site
from smoothing import (
    MGS_KERNEL,
    smooth_value_series as _smooth,
    smooth_for_source,
    spearman_on_smoothed,
    MIN_OVERLAP_WEEKS,
)
from inference import (
    bootstrap_median_ci, cluster_bootstrap_median_ci,
    wilcoxon_p, state_wilcoxon_p, stars_from_p,
)

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# MGS normalization methods in manuscript order
MGS_NORMS = [
    ("ra", "$A_{total}$", "ra_total"),
    ("rrna", "$A_{non\\text{-}rRNA}$", "ra_nonrrna"),
    ("pmmov", "$A_{PMMoV}$", "ra_pmmov"),
    ("tobrfv", "$A_{ToBRFV}$", "ra_tobrfv"),
    ("tobamovirus", "$A_{Tobamovirus}$", "ra_tobamovirus"),
    ("human", "$A_{human}$", "ra_human"),
    ("crassvirales", "$A_{Crassvirales}$", "ra_crassvirales"),
    ("sabc", "$A_{SABC}$", "ra_sabc"),
]

WWSCAN_PATHOGENS = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "HMPV",
    "Norovirus GII", "Rotavirus", "Enterovirus D68",
]
NWSS_PATHOGENS = ["SARS-CoV-2", "Influenza A", "RSV"]

PCR_COLORS = {
    "Raw": "#0072B2",           # blue (Okabe-Ito)
    "PMMoV-norm": "#E69F00",    # orange
    "Flow-pop-norm": "#009E73", # bluish green
}

# Drop pathogen × pcr_type cells with fewer than this many sites — a single
# point doesn't merit a boxplot and tends to mislead readers. Applied to all
# plotting and stats output (markdown table, detail TSV).
MIN_SITES_PER_CELL = 3

# Clinical comparison rows
EPIC_PATHOGENS = ["SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "Norovirus", "HMPV", "Rotavirus"]
NHSN_PATHOGENS = ["SARS-CoV-2", "Influenza (combined)", "RSV"]

# Map WW-PCR pathogen labels to clinical pathogen labels where they differ.
# NHSN's hospital admissions are reported as A+B-merged "Influenza
# (combined)", so both WW-PCR Influenza A and B are compared against the
# same NHSN flu admissions series.
EPIC_PCR_TO_CLINICAL_LABEL = {"Norovirus GII": "Norovirus"}
NHSN_PCR_TO_CLINICAL_LABEL = {
    "Influenza A": "Influenza (combined)",
    "Influenza B": "Influenza (combined)",
}
# Alias for callers that import a single global mapping.
PCR_TO_CLINICAL_LABEL = EPIC_PCR_TO_CLINICAL_LABEL

CLINICAL_ROWS = [
    ("Epic", "Epic Cosmos", EPIC_PATHOGENS, "encounters", EPIC_PCR_TO_CLINICAL_LABEL),
    ("NHSN", "NHSN", NHSN_PATHOGENS, "admissions", NHSN_PCR_TO_CLINICAL_LABEL),
]


def _spearman_on_smoothed(s1, s2):
    """Spearman R, p on two MMWR-smoothed series; (NaN, NaN) below the
    paper's reporting threshold (`smoothing.MIN_OVERLAP_WEEKS`)."""
    r, p, _n = spearman_on_smoothed(s1, s2, min_overlap=MIN_OVERLAP_WEEKS)
    return r, p


def _compute_correlations(abundance, pcr_data, pathogens, pcr_value_cols, mgs_col):
    """Compute R(MGS_norm vs each PCR variant) per site × pathogen."""
    rows = []
    for pathogen in pathogens:
        mgs_p = abundance[abundance["pathogen"] == pathogen]
        pcr_p = pcr_data[pcr_data["pathogen"] == pathogen]

        for site in pcr_p["site_name"].unique():
            site_mgs = mgs_p[mgs_p["site_name"] == site]
            site_pcr = pcr_p[pcr_p["site_name"] == site]
            if site_mgs.empty or site_pcr.empty:
                continue

            mgs_sm = _smooth(site_mgs, "date", mgs_col, kernel=MGS_KERNEL)

            for pcr_type, pcr_col in pcr_value_cols:
                if pcr_col not in site_pcr.columns:
                    continue
                pcr_sm = _smooth(site_pcr, "date", pcr_col)
                r, p = _spearman_on_smoothed(mgs_sm, pcr_sm)
                if not np.isnan(r):
                    rows.append({"pathogen": pathogen, "site_name": site,
                                 "pcr_type": pcr_type, "spearman_r": r,
                                 "p_value": p})

    return pd.DataFrame(rows)


def _add_stats_table(ax, corr_df, pcr_types, baseline="Raw"):
    """Add Mean R, Median R, Improved, Mean ΔR table below a boxplot axis."""
    from scipy.stats import wilcoxon

    # Aggregate all pathogens together per pcr_type
    box_data = []
    for pt in pcr_types:
        vals = corr_df[corr_df["pcr_type"] == pt]["spearman_r"].dropna().values
        box_data.append(vals)

    means = [np.mean(d) if len(d) > 0 else -999 for d in box_data]
    medians = [np.median(d) if len(d) > 0 else -999 for d in box_data]

    mean_cells = [f"{m:.2f}" if len(d) > 0 else "" for m, d in zip(means, box_data)]
    med_cells = [f"{m:.2f}" if len(d) > 0 else "" for m, d in zip(medians, box_data)]

    # Compute ΔR per site×pathogen vs baseline
    baseline_idx = pcr_types.index(baseline) if baseline in pcr_types else 0
    baseline_r = corr_df[corr_df["pcr_type"] == pcr_types[baseline_idx]].set_index(
        ["site_name", "pathogen"])["spearman_r"]

    imp_cells = []
    med_delta_cells = []
    delta_cells = []
    for i, pt in enumerate(pcr_types):
        if i == baseline_idx:
            imp_cells.append("—")
            med_delta_cells.append("—")
            delta_cells.append("—")
            continue
        pt_r = corr_df[corr_df["pcr_type"] == pt].set_index(
            ["site_name", "pathogen"])["spearman_r"]
        common = baseline_r.index.intersection(pt_r.index)
        if len(common) < 3:
            imp_cells.append("")
            med_delta_cells.append("")
            delta_cells.append("")
            continue
        dr = pt_r.loc[common] - baseline_r.loc[common]
        n_imp = (dr > 0).sum()
        imp_cells.append(f"{n_imp}/{len(dr)}")
        mean_dr = dr.mean()
        median_dr = dr.median()
        stars = ""
        if len(dr) >= 6:
            try:
                _, p = wilcoxon(dr, alternative="two-sided")
                if p < 0.001: stars = "***"
                elif p < 0.01: stars = "**"
                elif p < 0.05: stars = "*"
            except ValueError:
                pass
        med_delta_cells.append(f"{median_dr:+.2f}{stars}")
        delta_cells.append(f"{mean_dr:+.2f}")

    cell_text = [mean_cells, med_cells, imp_cells, med_delta_cells, delta_cells]
    row_labels = ["Mean R", "Median R", "Improved", "Med \u0394R", "Mean \u0394R"]

    n_cols = len(pcr_types)
    col_labels = pcr_types

    tbl = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center", rowLoc="right",
        loc="bottom",
        bbox=[0.0, -0.95, 1.0, 0.65],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)

    n_rows = len(cell_text) + 1  # +1 for col header
    best_mean_idx = np.argmax(means)
    best_med_idx = np.argmax(medians)

    for key, cell in tbl.get_celld().items():
        row_i, col_i = key
        cell.set_facecolor("white")
        cell.set_edgecolor("white")
        if row_i == 0:  # column headers
            cell.visible_edges = "B"
            cell.set_edgecolor("#999999")
            cell.set_linewidth(0.6)
            cell.set_text_props(fontsize=6, fontstyle="italic")
        elif row_i == n_rows - 1:
            cell.visible_edges = "B"
            cell.set_edgecolor("#999999")
            cell.set_linewidth(0.6)
        else:
            cell.visible_edges = ""

        if col_i == -1:
            cell.set_text_props(fontsize=7, fontstyle="italic")
            cell.set_facecolor("#f8f8f8")
        else:
            if row_i == 1 and col_i == best_mean_idx:
                cell.set_text_props(fontweight="bold")
            if row_i == 2 and col_i == best_med_idx:
                cell.set_text_props(fontweight="bold")


def _plot_grouped_boxplots(ax, corr_df, pathogens, pcr_types, rng,
                           axis_pathogens=None):
    """Plot grouped boxplots per pathogen, aligned to axis_pathogens grid.

    If axis_pathogens is given, x positions follow that list (so all rows
    share the same x-axis), but only pathogens in `pathogens` get boxes.
    """
    grid = axis_pathogens if axis_pathogens is not None else pathogens
    n_types = len(pcr_types)
    box_width = 0.30
    pathogen_spacing = n_types * box_width + 0.4

    for i, pathogen in enumerate(grid):
        if pathogen not in pathogens:
            continue
        sub = corr_df[corr_df["pathogen"] == pathogen]
        x_center = i * pathogen_spacing
        for j, pcr_type in enumerate(pcr_types):
            vals = sub[sub["pcr_type"] == pcr_type]["spearman_r"].dropna().values
            x_pos = x_center + (j - (n_types - 1) / 2) * box_width
            color = PCR_COLORS[pcr_type]

            if len(vals) > 0:
                bp = ax.boxplot([vals], positions=[x_pos], widths=box_width,
                                patch_artist=True, showfliers=False,
                                medianprops=dict(color="black", linewidth=1.2),
                                whiskerprops=dict(linewidth=0.8),
                                capprops=dict(linewidth=0.8))
                bp["boxes"][0].set_facecolor(color)
                bp["boxes"][0].set_alpha(0.35)
                bp["boxes"][0].set_edgecolor(color)

                jitter = rng.uniform(-box_width * 0.25, box_width * 0.25, len(vals))
                ax.scatter(np.full(len(vals), x_pos) + jitter, vals,
                           s=28, alpha=0.6, color=color,
                           edgecolors="white", linewidths=0.3, zorder=3)

    tick_positions = [i * pathogen_spacing for i in range(len(grid))]
    ax.set_xticks(tick_positions)
    ax.set_xlim(-0.6, (len(grid) - 1) * pathogen_spacing + 0.6)
    ax.set_ylim(-0.55, 1.05)
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":", alpha=0.4)
    ax.grid(axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FONT_SIZE_LARGE + 4)


def _precompute_smoothed(abundance, pcr_data, pathogens, pcr_value_cols, mgs_cols):
    """Pre-compute all smoothed series to avoid redundant MMWR smoothing.

    Returns:
        mgs_cache: {(site, pathogen, mgs_col): smoothed_df}
        pcr_cache: {(site, pathogen, pcr_col): smoothed_df}
    """
    mgs_cache = {}
    pcr_cache = {}

    for pathogen in pathogens:
        mgs_p = abundance[abundance["pathogen"] == pathogen]
        pcr_p = pcr_data[pcr_data["pathogen"] == pathogen]

        for site in pcr_p["site_name"].unique():
            site_mgs = mgs_p[mgs_p["site_name"] == site]
            site_pcr = pcr_p[pcr_p["site_name"] == site]

            # Cache MGS smoothed for each norm col
            if not site_mgs.empty:
                for mgs_col in mgs_cols:
                    if mgs_col in site_mgs.columns:
                        mgs_cache[(site, pathogen, mgs_col)] = _smooth(
                            site_mgs, "date", mgs_col, kernel=MGS_KERNEL)

            # Cache PCR smoothed for each pcr col
            if not site_pcr.empty:
                for _, pcr_col in pcr_value_cols:
                    if pcr_col in site_pcr.columns:
                        pcr_cache[(site, pathogen, pcr_col)] = _smooth(site_pcr, "date", pcr_col)

    return mgs_cache, pcr_cache


def _correlations_from_cache(mgs_cache, pcr_cache, pathogens, pcr_value_cols, mgs_col):
    """Compute correlations using pre-computed smoothed series."""
    rows = []
    sites_seen = set()
    for pathogen in pathogens:
        for (site, path, col), pcr_sm in pcr_cache.items():
            if path != pathogen:
                continue
            mgs_sm = mgs_cache.get((site, pathogen, mgs_col))
            for pcr_type, pcr_col in pcr_value_cols:
                if col != pcr_col:
                    continue
                r, p = _spearman_on_smoothed(mgs_sm, pcr_sm)
                if not np.isnan(r):
                    rows.append({"pathogen": pathogen, "site_name": site,
                                 "pcr_type": pcr_type, "spearman_r": r,
                                 "p_value": p})
    return pd.DataFrame(rows)


def _compute_pcr_clinical_correlations(
    pcr_data, clinical_data, pcr_pathogens, clinical_pathogens,
    pcr_value_cols, clinical_value_col, clinical_source,
    pcr_to_clinical_label=None,
):
    """Correlate smoothed WW-PCR with smoothed clinical data at state level.

    For each PCR site × pathogen, find the site's state, then correlate
    smoothed PCR with smoothed state-level clinical data.
    ``clinical_source`` is ``"epic"`` or ``"nhsn"`` and selects the
    appropriate smoothing kernel via ``smooth_for_source``.
    """
    if pcr_to_clinical_label is None:
        pcr_to_clinical_label = EPIC_PCR_TO_CLINICAL_LABEL
    rows = []
    for pcr_pathogen in pcr_pathogens:
        clinical_label = pcr_to_clinical_label.get(pcr_pathogen, pcr_pathogen)
        if clinical_label not in clinical_pathogens:
            continue

        pcr_p = pcr_data[pcr_data["pathogen"] == pcr_pathogen]
        clin_p = clinical_data[clinical_data["pathogen"] == clinical_label]

        for site in pcr_p["site_name"].unique():
            state = get_state_for_site(site)
            if not state:
                continue

            site_pcr = pcr_p[pcr_p["site_name"] == site]
            state_clin = clin_p[clin_p["state"] == state]
            if site_pcr.empty or state_clin.empty:
                continue

            clin_sm = smooth_for_source(
                state_clin, "date", clinical_value_col, clinical_source)

            for pcr_type, pcr_col in pcr_value_cols:
                if pcr_col not in site_pcr.columns:
                    continue
                pcr_sm = _smooth(site_pcr, "date", pcr_col)
                r, p = _spearman_on_smoothed(pcr_sm, clin_sm)
                if not np.isnan(r):
                    rows.append({
                        "pathogen": pcr_pathogen, "site_name": site,
                        "state": state,
                        "pcr_type": pcr_type, "spearman_r": r,
                        "p_value": p,
                    })

    return pd.DataFrame(rows)


def plot_pcr_normalization_comparison(save_path=None):

    abundance = load_abundance()
    nwss = load_nwss_pcr()
    wwscan = load_wwscan_pcr()
    epic = load_epic_clinical()
    nhsn = load_nhsn_clinical()

    # Restrict to (site_name, pathogen) pairs in the main WW-MGS analysis so
    # the figure matches the 5 WW-SCAN + 11 NWSS site cohort described in the
    # manuscript. The SI TSV labels norovirus as "Norovirus GII" whereas the
    # main correlations use "Norovirus"; map between them.
    from compute_correlations import load_correlations as _load_main_corr
    _main = _load_main_corr()
    _main_pcr_pairs = set(
        _main[(_main["source"] == "pcr") & _main["include"]
              & (_main["mgs_normalization"] == "ra")]
        .apply(lambda r: (r["site_name"], r["pathogen"]), axis=1))
    _SI_TO_MAIN = {"Norovirus GII": "Norovirus"}

    def _filter_to_main_sites(df):
        if df is None or df.empty:
            return df
        keep = df.apply(
            lambda r: (r["site_name"],
                       _SI_TO_MAIN.get(r["pathogen"], r["pathogen"]))
                      in _main_pcr_pairs,
            axis=1)
        return df[keep].copy()

    def _drop_undersized_cells(df):
        """Drop (pathogen × pcr_type) groups with fewer than MIN_SITES_PER_CELL rows."""
        if df is None or df.empty:
            return df
        keep = df.groupby(["pathogen", "pcr_type"])["spearman_r"].transform("count") >= MIN_SITES_PER_CELL
        return df[keep].copy()

    wwscan_pcr_types = [("Raw", "concentration"), ("PMMoV-norm", "concentration_pmmov_norm")]
    nwss_pcr_types = [("Raw", "pcr_conc_raw"), ("PMMoV-norm", "pcr_conc_pmmov_norm"),
                      ("Flow-pop-norm", "pcr_conc_flowpop_norm")]
    all_mgs_cols = [col for _, _, col in MGS_NORMS]

    print("  Pre-computing smoothed series (WW-SCAN)...")
    ww_mgs_cache, ww_pcr_cache = _precompute_smoothed(
        abundance, wwscan, WWSCAN_PATHOGENS, wwscan_pcr_types, all_mgs_cols)

    print("  Pre-computing smoothed series (NWSS)...")
    nwss_mgs_cache, nwss_pcr_cache = _precompute_smoothed(
        abundance, nwss, NWSS_PATHOGENS, nwss_pcr_types, all_mgs_cols)

    # Identify WW-SCAN site×pathogen for dedup (from first norm's raw correlations)
    wwscan_site_pathogens = set()
    ww_corr_first = _filter_to_main_sites(_correlations_from_cache(
        ww_mgs_cache, ww_pcr_cache, WWSCAN_PATHOGENS, wwscan_pcr_types, all_mgs_cols[0]))
    if not ww_corr_first.empty:
        for _, r in ww_corr_first[ww_corr_first["pcr_type"] == "Raw"].iterrows():
            wwscan_site_pathogens.add((r["site_name"], r["pathogen"]))

    # Pre-compute clinical correlations
    print("  Computing WW-PCR vs clinical correlations...")
    clinical_data = {"Epic": epic, "NHSN": nhsn}
    clinical_corrs = {}
    # CLINICAL_ROWS uses display labels "Epic" / "NHSN"; smooth_for_source
    # keys are lower-case ``"epic"`` / ``"nhsn"``.
    _CLIN_SOURCE_KEY = {"Epic": "epic", "NHSN": "nhsn"}
    for clin_key, clin_label, clin_pathogens, clin_col, pcr_to_clin in CLINICAL_ROWS:
        clin_df = clinical_data[clin_key]
        clin_source = _CLIN_SOURCE_KEY[clin_key]
        ww_clin_full = _filter_to_main_sites(_compute_pcr_clinical_correlations(
            wwscan, clin_df, WWSCAN_PATHOGENS, clin_pathogens,
            wwscan_pcr_types, clin_col, clin_source,
            pcr_to_clinical_label=pcr_to_clin))
        ww_clin = _drop_undersized_cells(ww_clin_full)

        nwss_clin_full = _filter_to_main_sites(_compute_pcr_clinical_correlations(
            nwss, clin_df, NWSS_PATHOGENS, clin_pathogens,
            nwss_pcr_types, clin_col, clin_source,
            pcr_to_clinical_label=pcr_to_clin))
        if not nwss_clin_full.empty and wwscan_site_pathogens:
            mask = nwss_clin_full.apply(
                lambda r: (r["site_name"], r["pathogen"]) not in wwscan_site_pathogens,
                axis=1)
            nwss_clin_full = nwss_clin_full[mask].copy()
        nwss_clin = _drop_undersized_cells(nwss_clin_full)
        clinical_corrs[clin_key] = (ww_clin, nwss_clin, clin_pathogens,
                                     ww_clin_full, nwss_clin_full)

    # --- Layout: 4 sub-columns in 2 major sections ---
    #   a) Wastewater metagenomic sequencing — WWSCAN | NWSS
    #   b) Clinical encounters                — WWSCAN | NWSS
    # Cols are: 0=WW-MGS:WWSCAN, 1=WW-MGS:NWSS, 2=spacer, 3=Clinical:WWSCAN, 4=Clinical:NWSS
    # Rows are: 1 header + 8 MGS norms. Clinical occupies rows 1 (Epic) and 2 (NHSN)
    # within cols 3-4 only; remaining clinical cells in cols 3-4 stay empty.
    n_norms = len(MGS_NORMS)
    n_clinical = len(CLINICAL_ROWS)
    ww_width = len(WWSCAN_PATHOGENS)
    nwss_width = len(NWSS_PATHOGENS)
    spacer = max(ww_width, nwss_width) * 0.25

    header_ratio = 0.13
    n_gs_rows = 1 + n_norms
    h_ratios = [header_ratio] + [1] * n_norms

    row_h = 2.6
    fig_h = row_h * n_norms + 2.5
    fig = plt.figure(figsize=(22, fig_h))

    gs = gridspec.GridSpec(
        n_gs_rows, 5, figure=fig,
        width_ratios=[ww_width, nwss_width, spacer, ww_width, nwss_width],
        height_ratios=h_ratios,
        hspace=0.25, wspace=0.22,
        left=0.06, right=0.98, top=0.93, bottom=0.06,
    )

    TABLES_DIR = Path(__file__).parent.parent / "tables"
    TABLES_DIR.mkdir(exist_ok=True)

    rng = np.random.default_rng(42)
    all_corr_rows = []  # per site×pathogen detail rows for table export
    display_name = PATHOGEN_DISPLAY

    # Pathogens with clinical data (for visual reference)
    ww_epic_pathogens = [p for p in WWSCAN_PATHOGENS
                         if EPIC_PCR_TO_CLINICAL_LABEL.get(p, p) in EPIC_PATHOGENS]
    ww_nhsn_pathogens = [p for p in WWSCAN_PATHOGENS
                         if NHSN_PCR_TO_CLINICAL_LABEL.get(p, p) in NHSN_PATHOGENS]
    nwss_epic_pathogens = [p for p in NWSS_PATHOGENS
                           if EPIC_PCR_TO_CLINICAL_LABEL.get(p, p) in EPIC_PATHOGENS]
    nwss_nhsn_pathogens = [p for p in NWSS_PATHOGENS
                           if NHSN_PCR_TO_CLINICAL_LABEL.get(p, p) in NHSN_PATHOGENS]
    clinical_ww_sets = {"Epic": ww_epic_pathogens, "NHSN": ww_nhsn_pathogens}
    clinical_nwss_sets = {"Epic": nwss_epic_pathogens, "NHSN": nwss_nhsn_pathogens}

    FS = FONT_SIZE_LARGE + 5  # bump all text

    def _set_bottom_labels(ax, pathogen_list, n_types):
        bw = 0.30
        ps = n_types * bw + 0.4
        tick_pos = [i * ps for i in range(len(pathogen_list))]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([display_name.get(p, p) for p in pathogen_list],
                           fontsize=FS, rotation=35, ha="right")

    # Row index helpers
    mgs_row_offset = 1  # first content row (after header row 0)
    clin_row_offset = 1

    # Column indices
    MGS_WW_COL = 0
    MGS_NWSS_COL = 1
    CLIN_WW_COL = 3
    CLIN_NWSS_COL = 4

    # ---- MGS norm rows (left section, cols 0-1) ----
    first_mgs_ww = first_mgs_nwss = None
    last_mgs_ww = last_mgs_nwss = None
    for row_idx, (norm_key, norm_label, mgs_col) in enumerate(MGS_NORMS):
        gs_row = mgs_row_offset + row_idx

        # Detail TSV uses the main-sites filter only (no min-sites drop).
        # Plotting then applies _drop_undersized_cells separately so the
        # figure stays clean but the table retains all cells.
        ww_corr_full = _filter_to_main_sites(_correlations_from_cache(
            ww_mgs_cache, ww_pcr_cache, WWSCAN_PATHOGENS, wwscan_pcr_types, mgs_col))
        ww_corr = _drop_undersized_cells(ww_corr_full)

        nwss_corr_full = _filter_to_main_sites(_correlations_from_cache(
            nwss_mgs_cache, nwss_pcr_cache, NWSS_PATHOGENS, nwss_pcr_types, mgs_col))
        if not nwss_corr_full.empty and wwscan_site_pathogens:
            mask = nwss_corr_full.apply(
                lambda r: (r["site_name"], r["pathogen"]) not in wwscan_site_pathogens,
                axis=1)
            nwss_corr_full = nwss_corr_full[mask].copy()
        nwss_corr = _drop_undersized_cells(nwss_corr_full)

        is_last_mgs = (row_idx == n_norms - 1)

        # WW-SCAN column
        ax_ww = fig.add_subplot(gs[gs_row, MGS_WW_COL])
        _plot_grouped_boxplots(ax_ww, ww_corr, WWSCAN_PATHOGENS,
                               ["Raw", "PMMoV-norm"], rng,
                               axis_pathogens=WWSCAN_PATHOGENS)
        ax_ww.set_ylabel(f"R\n({norm_label})", fontsize=FS)
        if is_last_mgs:
            _set_bottom_labels(ax_ww, WWSCAN_PATHOGENS, 2)
            last_mgs_ww = ax_ww
        else:
            ax_ww.set_xticklabels([])
        if row_idx == 0:
            first_mgs_ww = ax_ww

        # NWSS column
        ax_nwss = fig.add_subplot(gs[gs_row, MGS_NWSS_COL])
        _plot_grouped_boxplots(ax_nwss, nwss_corr, NWSS_PATHOGENS,
                               ["Raw", "PMMoV-norm", "Flow-pop-norm"], rng,
                               axis_pathogens=NWSS_PATHOGENS)
        if is_last_mgs:
            _set_bottom_labels(ax_nwss, NWSS_PATHOGENS, 3)
            last_mgs_nwss = ax_nwss
        else:
            ax_nwss.set_xticklabels([])
        if row_idx == 0:
            first_mgs_nwss = ax_nwss

        for source_label, corr_df in [("WW-SCAN", ww_corr_full), ("NWSS", nwss_corr_full)]:
            if corr_df.empty:
                continue
            for _, r in corr_df.iterrows():
                all_corr_rows.append({
                    "section": "MGS vs WW-PCR",
                    "row_label": norm_label, "pcr_source": source_label,
                    "pcr_type": r["pcr_type"], "pathogen": r["pathogen"],
                    "site_name": r["site_name"], "spearman_r": r["spearman_r"],
                    "p_value": r.get("p_value", np.nan),
                })

    # ---- Clinical rows (right section, cols 3-4, rows 1..n_clinical) ----
    first_clin_ww = first_clin_nwss = None
    last_clin_ww = last_clin_nwss = None
    for clin_idx, (clin_key, clin_label, clin_pathogens, clin_col, _ptc) in enumerate(CLINICAL_ROWS):
        ww_clin, nwss_clin, _, ww_clin_full, nwss_clin_full = clinical_corrs[clin_key]
        gs_row = clin_row_offset + clin_idx

        ww_pathogens = clinical_ww_sets[clin_key]
        nwss_path = clinical_nwss_sets[clin_key]

        is_last_clin = (clin_idx == n_clinical - 1)

        # WW-SCAN clinical column
        ax_ww = fig.add_subplot(gs[gs_row, CLIN_WW_COL])
        _plot_grouped_boxplots(ax_ww, ww_clin, ww_pathogens,
                               ["Raw", "PMMoV-norm"], rng,
                               axis_pathogens=WWSCAN_PATHOGENS)
        ax_ww.set_ylabel(f"R\n({clin_label})", fontsize=FS)
        if is_last_clin:
            _set_bottom_labels(ax_ww, WWSCAN_PATHOGENS, 2)
            last_clin_ww = ax_ww
        else:
            ax_ww.set_xticklabels([])
        if clin_idx == 0:
            first_clin_ww = ax_ww

        # NWSS clinical column
        ax_nwss = fig.add_subplot(gs[gs_row, CLIN_NWSS_COL])
        _plot_grouped_boxplots(ax_nwss, nwss_clin, nwss_path,
                               ["Raw", "PMMoV-norm", "Flow-pop-norm"], rng,
                               axis_pathogens=NWSS_PATHOGENS)
        if is_last_clin:
            _set_bottom_labels(ax_nwss, NWSS_PATHOGENS, 3)
            last_clin_nwss = ax_nwss
        else:
            ax_nwss.set_xticklabels([])
        if clin_idx == 0:
            first_clin_nwss = ax_nwss

        for source_label, corr_df in [("WW-SCAN", ww_clin_full), ("NWSS", nwss_clin_full)]:
            if corr_df.empty:
                continue
            for _, r in corr_df.iterrows():
                all_corr_rows.append({
                    "section": "WW-PCR vs Clinical",
                    "row_label": clin_label, "pcr_source": source_label,
                    "pcr_type": r["pcr_type"], "pathogen": r["pathogen"],
                    "site_name": r["site_name"],
                    "state": r.get("state", ""),
                    "spearman_r": r["spearman_r"],
                    "p_value": r.get("p_value", np.nan),
                })

    # ---- Section header bars over each major panel ----
    fig.canvas.draw()
    pos_mgs_ww0 = first_mgs_ww.get_position()
    pos_mgs_nwss0 = first_mgs_nwss.get_position()
    pos_clin_ww0 = first_clin_ww.get_position()
    pos_clin_nwss0 = first_clin_nwss.get_position()

    bar_h = 0.022
    bar_pad = 0.005
    bar_y = max(pos_mgs_ww0.y1, pos_clin_ww0.y1) + bar_pad
    for x0, x1 in [(pos_mgs_ww0.x0, pos_mgs_nwss0.x1),
                   (pos_clin_ww0.x0, pos_clin_nwss0.x1)]:
        fig.patches.append(Rectangle(
            (x0, bar_y), x1 - x0, bar_h,
            transform=fig.transFigure, facecolor="#CCCCCC",
            edgecolor="none", alpha=0.5, zorder=0))

    fig.text(
        (pos_mgs_ww0.x0 + pos_mgs_nwss0.x1) / 2, bar_y + bar_h / 2,
        "Wastewater metagenomic sequencing",
        fontsize=FS + 1, ha="center", va="center", zorder=10)
    fig.text(
        (pos_clin_ww0.x0 + pos_clin_nwss0.x1) / 2, bar_y + bar_h / 2,
        "Clinical encounters",
        fontsize=FS + 1, ha="center", va="center", zorder=10)

    # Sub-column titles (WastewaterSCAN sites / NWSS sites) above each sub-column
    title_y = bar_y + bar_h + 0.008
    for pos, label in [(pos_mgs_ww0, "WastewaterSCAN sites"),
                       (pos_mgs_nwss0, "NWSS sites"),
                       (pos_clin_ww0, "WastewaterSCAN sites"),
                       (pos_clin_nwss0, "NWSS sites")]:
        fig.text((pos.x0 + pos.x1) / 2, title_y, label,
                 fontsize=FS, ha="center", va="bottom")

    # Panel labels (a = WW-MGS section, b = Clinical section)
    fig.text(pos_mgs_ww0.x0 - 0.045, title_y + 0.012, "a",
             fontsize=FS + 8, ha="left", va="bottom", fontweight="bold")
    fig.text(pos_clin_ww0.x0 - 0.045, title_y + 0.012, "b",
             fontsize=FS + 8, ha="left", va="bottom", fontweight="bold")

    # Legend — more descriptive handles
    legend_elements = [
        Patch(facecolor=PCR_COLORS["Raw"], alpha=0.5, edgecolor=PCR_COLORS["Raw"],
              label="WW-PCR concentration (raw)"),
        Patch(facecolor=PCR_COLORS["PMMoV-norm"], alpha=0.5, edgecolor=PCR_COLORS["PMMoV-norm"],
              label="WW-PCR concentration (PMMoV-normalized)"),
        Patch(facecolor=PCR_COLORS["Flow-pop-norm"], alpha=0.5, edgecolor=PCR_COLORS["Flow-pop-norm"],
              label="WW-PCR concentration (flow-population-normalized)"),
    ]
    fig.legend(handles=legend_elements, loc="upper left", ncol=1,
               fontsize=FS, frameon=False, bbox_to_anchor=(0.02, 1.04))

    if save_path:
        save_figure(fig, save_path)

    # Build detail table and save
    detail_df = pd.DataFrame(all_corr_rows)
    if not detail_df.empty:
        # Clean up pathogen display names
        detail_df["pathogen_display"] = detail_df["pathogen"].map(
            lambda p: display_name.get(p, p))
        detail_df = detail_df.sort_values(
            ["section", "row_label", "pcr_source", "pcr_type",
             "pathogen", "site_name"]).reset_index(drop=True)
        table_path = TABLES_DIR / "si_pcr_normalization_correlations.tsv"
        detail_df.to_csv(table_path, sep="\t", index=False)
        print(f"Saved detail table to {table_path} ({len(detail_df)} rows)")

        # Build clean manuscript-ready markdown tables. Clinical rows
        # (panel b) use state-clustered inference (per-state Wilcoxon +
        # cluster bootstrap) since sites within a state share one
        # comparison series; MGS-vs-WW-PCR rows use per-site inference.

        def _delta_stats(rl, baseline, pt, use_state_cluster=False):
            """Returns (Improved, Med ΔR with stars, Mean ΔR, p)."""
            bl_r = rl[rl["pcr_type"] == baseline].set_index(
                ["site_name", "pathogen"])["spearman_r"]
            pt_r = rl[rl["pcr_type"] == pt].set_index(
                ["site_name", "pathogen"])["spearman_r"]
            common = bl_r.index.intersection(pt_r.index)
            if len(common) < 3:
                return "—", "—", "—", "—"
            dr = pt_r.loc[common] - bl_r.loc[common]
            n_imp = (dr > 0).sum()
            imp = f"{n_imp}/{len(dr)}"
            mean_dr = dr.mean()
            median_dr = dr.median()

            if use_state_cluster:
                states_by_pair = rl[rl["pcr_type"] == pt].set_index(
                    ["site_name", "pathogen"])["state"]
                states = states_by_pair.loc[common].values
                p = state_wilcoxon_p(dr.values, states)
            else:
                p = wilcoxon_p(dr.values)
            stars = stars_from_p(p)
            p_str = f"{p:.1e}" if p is not None and not np.isnan(p) else "—"
            med_delta = f"{median_dr:+.3f}{stars}"
            mean_delta = f"{mean_dr:+.3f}"
            return imp, med_delta, mean_delta, p_str

        # Ordered row labels: MGS norms first, then clinical
        mgs_labels = [label for _, label, _ in MGS_NORMS]
        clin_labels = [label for _, label, _, _, _ in CLINICAL_ROWS]

        md_lines = []

        for source, norm_pcr_types in [
            ("WW-SCAN", ["Raw", "PMMoV-norm"]),
            ("NWSS", ["Raw", "PMMoV-norm", "Flow-pop-norm"]),
        ]:
            src = detail_df[detail_df["pcr_source"] == source]
            if src.empty:
                continue

            has_flowpop = "Flow-pop-norm" in norm_pcr_types
            md_lines.append(f"#### {source} sites\n")

            # Build header
            if has_flowpop:
                md_lines.append(
                    "| Comparison | *n* | Median R (Raw) | Median R (PMMoV) | "
                    "Improved | Med ΔR | Mean ΔR | *p* | "
                    "Median R (Flow-pop) | Improved | Med ΔR | Mean ΔR | *p* |")
                md_lines.append(
                    "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            else:
                md_lines.append(
                    "| Comparison | *n* | Median R (Raw) | "
                    "Median R (PMMoV-norm) | Improved | Med ΔR | Mean ΔR | *p* |")
                md_lines.append(
                    "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

            # MGS rows
            for row_label in mgs_labels:
                rl = src[(src["section"] == "MGS vs WW-PCR") &
                         (src["row_label"] == row_label)]
                if rl.empty:
                    continue
                raw_vals = rl[rl["pcr_type"] == "Raw"]["spearman_r"].dropna()
                n = len(raw_vals)
                raw_med = f"{raw_vals.median():.2f}" if n > 0 else "—"

                pm_vals = rl[rl["pcr_type"] == "PMMoV-norm"]["spearman_r"].dropna()
                pm_med = f"{pm_vals.median():.2f}" if len(pm_vals) > 0 else "—"
                pm_imp, pm_med_dr, pm_mean_dr, pm_p = _delta_stats(rl, "Raw", "PMMoV-norm")

                cells = (f"| {row_label} | {n} | {raw_med} | {pm_med} | "
                         f"{pm_imp} | {pm_med_dr} | {pm_mean_dr} | {pm_p} |")

                if has_flowpop:
                    fp_vals = rl[rl["pcr_type"] == "Flow-pop-norm"]["spearman_r"].dropna()
                    fp_med = f"{fp_vals.median():.2f}" if len(fp_vals) > 0 else "—"
                    fp_imp, fp_med_dr, fp_mean_dr, fp_p = _delta_stats(rl, "Raw", "Flow-pop-norm")
                    cells += f" {fp_med} | {fp_imp} | {fp_med_dr} | {fp_mean_dr} | {fp_p} |"

                md_lines.append(cells)

            # Separator
            ncols = 13 if has_flowpop else 8
            md_lines.append("| " + " | ".join([""] * ncols) + " |")

            # Clinical rows — state-clustered inference matches the
            # main pipeline's Epic / NHSN ΔR statistics.
            for row_label in clin_labels:
                rl = src[(src["section"] == "WW-PCR vs Clinical") &
                         (src["row_label"] == row_label)]
                if rl.empty:
                    continue
                raw_vals = rl[rl["pcr_type"] == "Raw"]["spearman_r"].dropna()
                n = len(raw_vals)
                raw_med = f"{raw_vals.median():.2f}" if n > 0 else "—"

                pm_vals = rl[rl["pcr_type"] == "PMMoV-norm"]["spearman_r"].dropna()
                pm_med = f"{pm_vals.median():.2f}" if len(pm_vals) > 0 else "—"
                pm_imp, pm_med_dr, pm_mean_dr, pm_p = _delta_stats(
                    rl, "Raw", "PMMoV-norm", use_state_cluster=True)

                cells = (f"| {row_label} | {n} | {raw_med} | {pm_med} | "
                         f"{pm_imp} | {pm_med_dr} | {pm_mean_dr} | {pm_p} |")

                if has_flowpop:
                    fp_vals = rl[rl["pcr_type"] == "Flow-pop-norm"]["spearman_r"].dropna()
                    fp_med = f"{fp_vals.median():.2f}" if len(fp_vals) > 0 else "—"
                    fp_imp, fp_med_dr, fp_mean_dr, fp_p = _delta_stats(
                        rl, "Raw", "Flow-pop-norm", use_state_cluster=True)
                    cells += f" {fp_med} | {fp_imp} | {fp_med_dr} | {fp_mean_dr} | {fp_p} |"

                md_lines.append(cells)

            md_lines.append("")

        markdown_stats = "\n".join(md_lines)
        print(markdown_stats)
    else:
        markdown_stats = ""

    return fig, markdown_stats


def run():
    fig, markdown_stats = plot_pcr_normalization_comparison(
        save_path=str(FIGURES_DIR / "si_pcr_normalization_comparison.png"))
    return {"pcr_normalization_comparison": fig,
            "markdown_stats": markdown_stats}


if __name__ == "__main__":
    run()
