#!/usr/bin/env python
"""
Pathogen abundance time series panels.

Two stacked 3x3 grids (panels a and b): panel a plots A_total and panel b
plots A_Tobamovirus on the y-axis. Highlighted sites in color; others in gray.
Log scale with seasonal shading.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from smoothing import MGS_KERNEL
from data_loaders import load_abundance

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# Highlighted (site, lab, label) entries come from plot_config.HIGHLIGHT_ENTRIES;
# multi-lab status is inferred dynamically per site from the data.

# 2 rows × 4 cols
PATHOGENS = [
    (2697049, "SARS-CoV-2"),
    (197911, "Influenza A"),
    (197912, "Influenza B"),
    (3049954, "RSV"),
    (3048148, "HMPV"),
    (11983, "Norovirus"),
    (28875, "Rotavirus"),
    (42789, "Enterovirus D68"),
]

N_COLS = 4
# Two stacked 3x3 panels: (column name, axis label, symlog ylim, ticks)
PANEL_SPECS = [
    # (norm_col, ylabel, ylim, yticks, linthresh)
    ("ra_total", r"$A_{total}$",
     (-5e-10, 1e-2), [0, 1e-8, 1e-6, 1e-4, 1e-2], 1e-9),
    ("ra_tobamovirus", r"$A_{Tobamovirus}$",
     (-5e-8, 2), [0, 1e-6, 1e-4, 1e-2, 1e0], 1e-7),
]
DISPLAY_SKIP = {"Boston DITP North, MA": 1, "Boston DITP South, MA": 1}


def _plot_pathogen(ax, abundance, taxid, label, highlight_entries,
                    norm_col, ylim, yticks, linthresh):
    """Plot one pathogen panel for the given normalization column.

    ``highlight_entries`` is a list of (site, lab, label) tuples from
    plot_config.iter_highlight_entries().
    """
    taxid_data = abundance[abundance["taxid"] == taxid].copy()
    if taxid_data.empty:
        ax.text(0.5, 0.5, f"No data for {label}", transform=ax.transAxes,
                ha="center", va="center", fontsize=FONT_SIZE_LARGE)
        ax.set_title(label, fontsize=FONT_SIZE_LARGE + 6, weight="normal")
        return

    taxid_data["plot_value"] = taxid_data[norm_col]
    locations = get_sorted_sites(taxid_data["site_name"].unique())

    hl_sites = {s for s, _, _ in highlight_entries}
    hl_label_by_site = {s: lbl for s, _, lbl in highlight_entries}

    gray_items = []
    highlight_items = []

    for site in locations:
        site_data = taxid_data[taxid_data["site_name"] == site].sort_values("date")
        if site_data.empty:
            continue
        if site in DISPLAY_SKIP:
            dates = site_data["date"].sort_values().unique()
            n_skip = DISPLAY_SKIP[site]
            if len(dates) > n_skip:
                site_data = site_data[~site_data["date"].isin(dates[:n_skip])]

        if site in hl_sites:
            highlight_items.append((site, site_data, hl_label_by_site[site]))
        else:
            gray_items.append((site, site_data))

    all_dates = taxid_data["date"]
    if not all_dates.empty:
        add_seasonal_shading(ax, all_dates.min(), all_dates.max())

    for site, data in gray_items:
        if len(data) >= 2:
            sm = calculate_mmwr_smoothed_trend(data, "date", "plot_value",
                                               kernel=MGS_KERNEL)
            if not sm.empty:
                ax.plot(sm["date"], sm["smoothed_values"],
                        color="#CCCCCC", linewidth=LINE_WIDTH, alpha=0.6, zorder=1)

    for site, data, legend_label in highlight_items:
        color = get_site_color(site)
        ax.scatter(data["date"], data["plot_value"],
                   color=color, s=SCATTER_SIZE_SMALL * 2.5,
                   alpha=0.4, zorder=2, edgecolors="none")
        if len(data) >= 2:
            sm = calculate_mmwr_smoothed_trend(data, "date", "plot_value",
                                               kernel=MGS_KERNEL)
            if not sm.empty:
                ax.plot(sm["date"], sm["smoothed_values"],
                        color=color, linewidth=LINE_WIDTH * 1.5,
                        alpha=LINE_ALPHA, label=legend_label, zorder=3)

    ax.set_title(label, fontsize=FONT_SIZE_LARGE + 6, weight="normal")
    ax.set_yscale("symlog", linthresh=linthresh)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    from matplotlib.ticker import FuncFormatter, NullLocator
    def _symlog_fmt(x, pos):
        if x == 0:
            return "0"
        exp = int(np.floor(np.log10(abs(x)))) if x != 0 else 0
        if abs(x - 10**exp) < 1e-10 * abs(x):
            return f"$10^{{{exp}}}$"
        return ""
    ax.yaxis.set_major_formatter(FuncFormatter(_symlog_fmt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", labelsize=FONT_SIZE_BASE + 6)
    ax.grid(True, axis="y", alpha=0.3, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_panel(save_path=None, highlight_entries=None):
    """Create two stacked 3x3 pathogen abundance panels (a: A_total, b: A_Tobamovirus).

    ``highlight_entries`` is a list of (site, lab, label) tuples. Defaults
    to ``list(iter_highlight_entries())`` from plot_config.
    """
    if highlight_entries is None:
        highlight_entries = list(iter_highlight_entries())

    abundance = load_abundance()

    n_rows = 2
    fig = plt.figure(figsize=(22, 18))
    outer_gs = fig.add_gridspec(2, 1, hspace=0.32, top=0.93, bottom=0.035,
                                 left=0.06, right=0.99)

    date_min = abundance["date"].min() - pd.Timedelta(days=7)
    date_max = abundance["date"].max() + pd.Timedelta(days=7)

    panel_letters = ["a", "b"]

    for panel_idx, (norm_col, ylabel, ylim, yticks, linthresh) in enumerate(
            PANEL_SPECS):
        inner_gs = outer_gs[panel_idx].subgridspec(
            n_rows, N_COLS, hspace=0.28, wspace=0.18)
        axes = [[fig.add_subplot(inner_gs[r, c]) for c in range(N_COLS)]
                for r in range(n_rows)]

        for idx, (taxid, label) in enumerate(PATHOGENS):
            row, col = divmod(idx, N_COLS)
            ax = axes[row][col]
            _plot_pathogen(ax, abundance, taxid, label, highlight_entries,
                            norm_col, ylim, yticks, linthresh)
            ax.set_xlim(date_min, date_max)

            if row == n_rows - 1:
                format_date_axis(ax, date_range_days=(date_max - date_min).days)
                ax.tick_params(axis="x", labelsize=FONT_SIZE_BASE + 6)
            else:
                ax.set_xticklabels([])

            if col == 0:
                ax.set_ylabel(ylabel, fontsize=FONT_SIZE_BASE + 6)

        # Panel label (a / b) just above the top-left axis of each grid.
        top_left = axes[0][0]
        bbox = top_left.get_position()
        fig.text(bbox.x0 - 0.045, bbox.y1 + 0.015,
                 panel_letters[panel_idx],
                 fontsize=FONT_SIZE_LARGE + 12, weight="bold",
                 ha="left", va="bottom")

    handles = [Line2D([0], [0], color=get_site_color(s),
                       linewidth=LINE_WIDTH * 1.5, label=lbl)
                for s, _lab, lbl in highlight_entries]
    handles.append(Line2D([0], [0], color="#CCCCCC", linewidth=LINE_WIDTH,
                           alpha=0.6, label="Other sites"))

    fig.legend(handles=handles, loc="upper center", ncol=4,
               fontsize=FONT_SIZE_BASE + 6, frameon=False,
               bbox_to_anchor=(0.5, 1.02))

    if save_path:
        save_figure(fig, save_path)
    return fig


def print_stats():
    """Per-pathogen detection rate and median A_total across samples.

    Useful for sanity-checking power for the correlation analysis: pathogens
    detected in fewer samples and at lower relative abundance have noisier
    per-site Spearman R estimates.
    """
    ab = load_abundance()
    # Drop redundant GII duplicate (tracked alongside parent norovirus taxid)
    keep = [p for p in ab["pathogen"].unique() if p != "Norovirus GII"]
    print("--- Pathogen abundance overview ---")
    print(f"  {'Pathogen':<18s} {'Detection':>12s} {'Median A_total':>18s} "
          f"{'Q25':>10s} {'Q75':>10s}")
    ordered = sorted(
        keep,
        key=lambda p: -ab[ab["pathogen"] == p]["ra_total"].gt(0).sum())
    for pathogen in ordered:
        sub = ab[ab["pathogen"] == pathogen]
        nz = sub[sub["ra_total"] > 0]["ra_total"]
        det = f"{len(nz)}/{len(sub)} ({100*len(nz)/len(sub):.0f}%)"
        med = nz.median() if len(nz) else float("nan")
        q25 = nz.quantile(0.25) if len(nz) else float("nan")
        q75 = nz.quantile(0.75) if len(nz) else float("nan")
        print(f"  {pathogen:<18s} {det:>12s} {med:>18.2e} {q25:>10.2e} {q75:>10.2e}")
    print()


def run():
    fig = plot_panel(save_path=str(FIGURES_DIR / "si_pathogen_abundance_panel.png"))
    print_stats()
    return {"pathogen_panel": fig}


if __name__ == "__main__":
    run()
