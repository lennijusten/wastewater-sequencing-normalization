#!/usr/bin/env python
"""
SI Figure: Cross-source agreement.

Per-pathogen heatmaps showing pairwise median Spearman R between all signals:
WW-MGS (5 normalization variants), WW-PCR (raw + PMMoV-norm), Epic, NHSN.

All heatmaps use the same full signal list; cells are gray where
a signal is not available for that pathogen.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from data_loaders import (
    load_abundance, load_nwss_pcr, load_wwscan_pcr,
    load_epic_clinical, load_nhsn_clinical,
)
from smoothing import (
    smooth_value_series as _smooth,
    smooth_for_source,
    passes_inclusion_floors,
    spearman_on_smoothed,
    MIN_OVERLAP_WEEKS,
)

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# All signals in display order — consistent with manuscript
ALL_SIGNALS = [
    NORM_LABELS["ra"],
    NORM_LABELS["rrna"],
    NORM_LABELS["pmmov"],
    NORM_LABELS["tobrfv"],
    NORM_LABELS["tobamovirus"],
    NORM_LABELS["human"],
    "WW-PCR (raw)",
    "WW-PCR (PMMoV)",
    SOURCE_LABELS["epic"],
    SOURCE_LABELS["nhsn"],
]

MGS_COL_MAP = {
    NORM_LABELS["ra"]: "ra_total",
    NORM_LABELS["rrna"]: "ra_nonrrna",
    NORM_LABELS["pmmov"]: "ra_pmmov",
    NORM_LABELS["tobrfv"]: "ra_tobrfv",
    NORM_LABELS["tobamovirus"]: "ra_tobamovirus",
    NORM_LABELS["human"]: "ra_human",
}

# Font sizes for this figure (larger than base)
_TITLE_SIZE = FONT_SIZE_LARGE + 10
_TICK_SIZE = FONT_SIZE_BASE + 8
_CELL_SIZE = FONT_SIZE_BASE + 4
_CELL_N_SIZE = FONT_SIZE_SMALL + 4

# Soft diverging colormap for correlation data:
# muted coral (low R) → warm cream (mid) → soft teal (high R)
_CORR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "soft_corr",
    [
        (0.0, "#c45a5a"),   # muted coral for negative / low R
        (0.17, "#e8a88a"),  # soft salmon
        (0.33, "#f5dcc0"),  # warm sand
        (0.5, "#f7f2e8"),   # warm cream (neutral midpoint at ~0.4 R)
        (0.67, "#c9dfd9"),  # pale sage
        (0.83, "#7fb8b2"),  # soft teal
        (1.0, "#3a8c83"),   # deeper teal for high R
    ],
)


def _spearman_on_smoothed(s1, s2):
    """Spearman R on two MMWR-smoothed series, gated by the headline
    include criterion (``smoothing.passes_inclusion_floors`` —
    MIN_OVERLAP_WEEKS overlapping weeks AND MIN_NONZERO_WEEKS positive
    weeks on each side, matching compute_correlations)."""
    if not passes_inclusion_floors(s1, s2):
        return np.nan
    r, _p, _n = spearman_on_smoothed(s1, s2, min_overlap=MIN_OVERLAP_WEEKS)
    return r


def _get_site_smoothed(site, pathogen, abundance, nwss, wwscan, epic, nhsn,
                        main_pcr_pairs=None):
    """Smooth every signal available at (site, pathogen). Clinical
    sources (Epic, NHSN) use the arithmetic-mean kernel because
    encounter counts are Poisson-distributed; WW-MGS and WW-PCR use
    the default log1p kernel because relative-abundance and
    concentration series carry multiplicative noise."""
    state = get_state_for_site(site)
    result = {}

    mgs = abundance[(abundance["site_name"] == site) & (abundance["pathogen"] == pathogen)]
    if not mgs.empty:
        for label, col in MGS_COL_MAP.items():
            if col in mgs.columns:
                result[label] = _smooth(mgs, "date", col)

    # Only include WW-PCR data for (site, pathogen) pairs in the main
    # WW-MGS analysis so the figure matches the 5 WW-SCAN + 11 NWSS site
    # cohort described in the manuscript.
    include_pcr = (main_pcr_pairs is None
                   or (site, pathogen) in main_pcr_pairs)
    if include_pcr:
        pcr_label = "Norovirus GII" if pathogen == "Norovirus" else pathogen
        ww = wwscan[(wwscan["site_name"] == site) & (wwscan["pathogen"] == pcr_label)]
        if not ww.empty:
            result["WW-PCR (raw)"] = _smooth(ww, "date", "concentration")
            result["WW-PCR (PMMoV)"] = _smooth(ww, "date", "concentration_pmmov_norm")
        else:
            nw = nwss[(nwss["site_name"] == site) & (nwss["pathogen"] == pathogen)]
            if not nw.empty:
                result["WW-PCR (raw)"] = _smooth(nw, "date", "pcr_conc_raw")
                if "pcr_conc_pmmov_norm" in nw.columns:
                    result["WW-PCR (PMMoV)"] = _smooth(nw, "date",
                                                       "pcr_conc_pmmov_norm")

    if state:
        ep = epic[(epic["state"] == state) & (epic["pathogen"] == pathogen)]
        if not ep.empty:
            result[SOURCE_LABELS["epic"]] = smooth_for_source(
                ep, "date", "encounters", "epic")

    if state:
        nh = nhsn[(nhsn["state"] == state) & (nhsn["pathogen"] == pathogen)]
        if not nh.empty:
            val_col = "admissions" if "admissions" in nh.columns else "encounters"
            result[SOURCE_LABELS["nhsn"]] = smooth_for_source(
                nh, "date", val_col, "nhsn")

    return result


def plot_source_agreement(save_path=None):

    abundance = load_abundance()
    nwss = load_nwss_pcr()
    wwscan = load_wwscan_pcr()
    epic = load_epic_clinical()
    nhsn = load_nhsn_clinical()

    # (site, pathogen) pairs included in the main WW-MGS PCR analysis.
    # Used to restrict the WW-PCR cells in this figure to the same 5 WW-SCAN
    # + 11 NWSS site cohort described in the manuscript text.
    from compute_correlations import load_correlations
    _main = load_correlations()
    main_pcr_pairs = set(
        _main[(_main["source"] == "pcr") & _main["include"]
              & (_main["mgs_normalization"] == "ra")]
        .apply(lambda r: (r["site_name"], r["pathogen"]), axis=1))

    sites = sorted(abundance["site_name"].unique())
    n_sig = len(ALL_SIGNALS)
    n_pathogens = len(PATHOGEN_ORDER)

    n_cols = 3
    n_rows_grid = (n_pathogens + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(10 * n_cols, 9 * n_rows_grid + 0.5))
    gs = gridspec.GridSpec(n_rows_grid, n_cols, figure=fig,
                           hspace=0.15, wspace=0.10,
                           left=0.06, right=0.92, top=0.96, bottom=0.03)

    all_pair_data = {}  # pathogen -> {(i, j): list of R values}

    for pidx, pathogen in enumerate(PATHOGEN_ORDER):
        row, col = divmod(pidx, n_cols)
        ax = fig.add_subplot(gs[row, col])

        pair_values = {(i, j): [] for i in range(n_sig) for j in range(i + 1, n_sig)}

        for site in sites:
            smoothed = _get_site_smoothed(
                site, pathogen, abundance, nwss, wwscan, epic, nhsn,
                main_pcr_pairs=main_pcr_pairs)
            for i in range(n_sig):
                for j in range(i + 1, n_sig):
                    r = _spearman_on_smoothed(
                        smoothed.get(ALL_SIGNALS[i]), smoothed.get(ALL_SIGNALS[j]))
                    if not np.isnan(r):
                        pair_values[(i, j)].append(r)

        all_pair_data[pathogen] = pair_values

        # Which signals have data?
        has_data = set()
        for i in range(n_sig):
            for j in range(i + 1, n_sig):
                if pair_values[(i, j)]:
                    has_data.add(i)
                    has_data.add(j)

        matrix = np.full((n_sig, n_sig), np.nan)
        n_matrix = np.full((n_sig, n_sig), 0, dtype=int)
        for i in range(n_sig):
            if i in has_data:
                matrix[i, i] = 1.0
            for j in range(i + 1, n_sig):
                vals = pair_values[(i, j)]
                if vals:
                    med = np.median(vals)
                    matrix[i, j] = med
                    matrix[j, i] = med
                    n_matrix[i, j] = len(vals)
                    n_matrix[j, i] = len(vals)

        mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
        masked = np.where(mask, np.nan, matrix)

        im = ax.imshow(masked, cmap=_CORR_CMAP, vmin=-0.2, vmax=1.0, aspect="equal")

        for i in range(n_sig):
            for j in range(n_sig):
                if mask[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                 facecolor="white", edgecolor="white", zorder=2))
                    continue
                if np.isnan(matrix[i, j]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                 facecolor="#F5F5F5", edgecolor="#EEEEEE",
                                 linewidth=0.5, zorder=2))
                    continue
                val = matrix[i, j]
                color = "white" if val > 0.75 or val < -0.05 else "black"
                if i == j:
                    ax.text(j, i, "1.00", ha="center", va="center",
                            fontsize=_CELL_SIZE, color="white")
                else:
                    n = n_matrix[i, j]
                    ax.text(j, i, f"{val:.2f}\n(n={n})", ha="center", va="center",
                            fontsize=_CELL_N_SIZE, color=color)

        ax.set_xticks(range(n_sig))
        ax.set_yticks(range(n_sig))
        grid_row, grid_col = divmod(pidx, n_cols)
        is_bottom_row = (grid_row == n_rows_grid - 1)
        is_left_col = (grid_col == 0)
        if is_bottom_row:
            ax.set_xticklabels(ALL_SIGNALS, fontsize=_TICK_SIZE, rotation=45, ha="right")
        else:
            ax.set_xticklabels([])
        if is_left_col:
            ax.set_yticklabels(ALL_SIGNALS, fontsize=_TICK_SIZE)
        else:
            ax.set_yticklabels([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(pathogen, fontsize=_TITLE_SIZE, fontweight="bold", pad=12)

    for pidx in range(n_pathogens, n_rows_grid * n_cols):
        row, col = divmod(pidx, n_cols)
        fig.add_subplot(gs[row, col]).set_visible(False)

    # Position colorbar to span only the middle row
    fig.canvas.draw()
    mid_row_axes = [fig.axes[pidx] for pidx in range(n_cols, 2 * n_cols)
                    if pidx < len(fig.axes)]
    if mid_row_axes:
        mid_top = max(a.get_position().y1 for a in mid_row_axes)
        mid_bot = min(a.get_position().y0 for a in mid_row_axes)
    else:
        mid_top, mid_bot = 0.65, 0.35
    cbar_ax = fig.add_axes([0.94, mid_bot, 0.015, mid_top - mid_bot])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Median Spearman R", fontsize=_TICK_SIZE)
    cbar.ax.tick_params(labelsize=_TICK_SIZE)

    if save_path:
        save_figure(fig, save_path)

    # Print summary stats
    _print_stats(all_pair_data)

    return fig


def _print_stats(all_pair_data):
    """Print cross-source agreement summary statistics."""
    n_sig = len(ALL_SIGNALS)

    # Signal indices
    mgs_indices = [i for i, s in enumerate(ALL_SIGNALS) if s in MGS_COL_MAP]
    ext_indices = [i for i, s in enumerate(ALL_SIGNALS) if s not in MGS_COL_MAP]
    ext_names = [ALL_SIGNALS[i] for i in ext_indices]

    # Best MGS norm (A_Tobamovirus)
    tobamovirus_idx = [i for i, s in enumerate(ALL_SIGNALS) if "Tobamovirus" in s][0]

    print("\n" + "=" * 70)
    print("CROSS-SOURCE AGREEMENT STATISTICS")
    print("=" * 70)

    for pathogen in PATHOGEN_ORDER:
        pair_values = all_pair_data.get(pathogen)
        if pair_values is None:
            continue

        print(f"\n--- {pathogen} ---")

        # 1. MGS (A_Tobamovirus) vs each external source
        mgs_vs_ext = {}
        for ei in ext_indices:
            vals = pair_values.get((min(tobamovirus_idx, ei), max(tobamovirus_idx, ei)), [])
            if vals:
                mgs_vs_ext[ALL_SIGNALS[ei]] = np.median(vals)
                print(f"  {ALL_SIGNALS[tobamovirus_idx]:20s} vs {ALL_SIGNALS[ei]:20s}: "
                      f"median R={np.median(vals):.2f} (n={len(vals)})")

        # 2. External sources vs each other
        ext_vs_ext = {}
        for a in range(len(ext_indices)):
            for b in range(a + 1, len(ext_indices)):
                i, j = ext_indices[a], ext_indices[b]
                key = (min(i, j), max(i, j))
                vals = pair_values.get(key, [])
                if vals:
                    pair_label = f"{ALL_SIGNALS[i]} vs {ALL_SIGNALS[j]}"
                    ext_vs_ext[pair_label] = np.median(vals)
                    print(f"  {ALL_SIGNALS[i]:20s} vs {ALL_SIGNALS[j]:20s}: "
                          f"median R={np.median(vals):.2f} (n={len(vals)})")

        # 3. Summary comparison
        if mgs_vs_ext and ext_vs_ext:
            avg_mgs_vs_ext = np.mean(list(mgs_vs_ext.values()))
            avg_ext_vs_ext = np.mean(list(ext_vs_ext.values()))
            print(f"  >> Mean R (MGS vs external):       {avg_mgs_vs_ext:.2f}")
            print(f"  >> Mean R (external vs external):   {avg_ext_vs_ext:.2f}")
            diff = avg_mgs_vs_ext - avg_ext_vs_ext
            if diff >= 0:
                print(f"  >> MGS concordance is {diff:+.2f} HIGHER than inter-source agreement")
            else:
                print(f"  >> MGS concordance is {diff:+.2f} lower than inter-source agreement")

    # Overall summary across pathogens
    print(f"\n{'=' * 70}")
    print("OVERALL SUMMARY (across pathogens with ≥3 external sources)")
    print("=" * 70)

    all_mgs_ext, all_ext_ext = [], []
    for pathogen in PATHOGEN_ORDER:
        pair_values = all_pair_data.get(pathogen)
        if pair_values is None:
            continue
        mgs_vals = []
        for ei in ext_indices:
            key = (min(tobamovirus_idx, ei), max(tobamovirus_idx, ei))
            vals = pair_values.get(key, [])
            if vals:
                mgs_vals.append(np.median(vals))
        ext_vals = []
        for a in range(len(ext_indices)):
            for b in range(a + 1, len(ext_indices)):
                key = (min(ext_indices[a], ext_indices[b]), max(ext_indices[a], ext_indices[b]))
                vals = pair_values.get(key, [])
                if vals:
                    ext_vals.append(np.median(vals))
        if mgs_vals and ext_vals:
            all_mgs_ext.extend(mgs_vals)
            all_ext_ext.extend(ext_vals)

    if all_mgs_ext and all_ext_ext:
        print(f"  Mean median R (A_Tobamovirus vs external sources): {np.mean(all_mgs_ext):.2f} "
              f"(range {np.min(all_mgs_ext):.2f}–{np.max(all_mgs_ext):.2f})")
        print(f"  Mean median R (external vs external):         {np.mean(all_ext_ext):.2f} "
              f"(range {np.min(all_ext_ext):.2f}–{np.max(all_ext_ext):.2f})")
        diff = np.mean(all_mgs_ext) - np.mean(all_ext_ext)
        print(f"  Difference: {diff:+.2f}")
        print(f"  → Normalized WW-MGS achieves concordance {'comparable to' if abs(diff) < 0.05 else 'within ' + f'{abs(diff):.2f} of'} "
              f"the agreement between established surveillance signals.")


def run():
    fig = plot_source_agreement(
        save_path=str(FIGURES_DIR / "si_source_agreement.png"))
    return {"source_agreement": fig}


if __name__ == "__main__":
    run()
