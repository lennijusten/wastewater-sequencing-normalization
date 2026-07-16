#!/usr/bin/env python
"""
SI Figure: Pairwise correlations between normalization markers.

4x4 scatter-plot matrix of PMMoV, ToBRFV, tobamovirus, and non-rRNA fractions.
Lower triangle: scatter plots with best-fit line and Pearson R.
Diagonal: variable labels.
Upper triangle: blank.

Formatting matches panel c of the CASPER paper PMMoV/ToBRFV figure:
  - All sites in gray, highlighted sites in color
  - Log-log axes, Pearson R on log-transformed values
  - Best-fit line, R = text with significance stars
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from data_loaders import load_kraken_summary, load_sample_metadata

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# Variables to plot (column in kraken_summary, display label)
# Order matches NORM_ORDER: compositional → fecal viruses → endogenous
MARKERS = [
    ("nonrrna_fraction", "Non-rRNA fraction"),
    ("pmmov_fraction", "PMMoV fraction"),
    ("tobrfv_fraction", "ToBRFV fraction"),
    ("tobamovirus_fraction", "Tobamovirus fraction"),
    ("human_nonrrna_fraction", "Human fraction"),
    ("crassvirales_fraction", "Crassvirales fraction"),
    ("sabc_fraction", "SABC fraction"),
]

# Use centralized highlight sites
from plot_config import iter_highlight_entries


def plot_marker_correlations(save_path=None):
    kr = load_kraken_summary()
    df = kr.copy()

    # Compute non-rRNA fraction
    df["nonrrna_fraction"] = 1 - df["rrna_fraction"]

    # Compute SABC bacterial composite fraction
    sabc_cols = ["f_prausnitzii_nonrrna_counts", "r_intestinalis_nonrrna_counts",
                 "p_dorei_nonrrna_counts", "p_vulgatus_nonrrna_counts"]
    if all(c in df.columns for c in sabc_cols):
        sabc_sum = df[sabc_cols].fillna(0).sum(axis=1)
        df["sabc_fraction"] = np.where(
            df["n_reads_profiled"] > 0, sabc_sum / df["n_reads_profiled"], np.nan)

    n = len(MARKERS)
    fig, axes = plt.subplots(n, n, figsize=(20, 20))
    fig.subplots_adjust(hspace=0.08, wspace=0.08, left=0.10, right=0.97, top=0.97, bottom=0.10)

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]

            if i == j:
                # Diagonal: blank
                ax.set_visible(False)
                continue

            if i < j:
                # Upper triangle: blank
                ax.set_visible(False)
                continue

            # Lower triangle: scatter plot
            xcol, xlabel = MARKERS[j]
            ycol, ylabel = MARKERS[i]

            # Filter to positive values for log transform
            valid = df[(df[xcol] > 0) & (df[ycol] > 0)].copy()
            if valid.empty:
                ax.set_visible(False)
                continue

            log_x = np.log10(valid[xcol])
            log_y = np.log10(valid[ycol])

            # Highlight entries: (site, lab, label). The `lab` field is
            # retained as a no-op for upstream-tuple compatibility.
            highlight_entries = list(iter_highlight_entries())
            hl_sites = {s for s, _, _ in highlight_entries}
            hl_mask = valid["site_name"].isin(hl_sites).values

            non_hl = valid[~hl_mask]
            ax.scatter(non_hl[xcol], non_hl[ycol],
                       color="#CCCCCC", s=SCATTER_SIZE_SMALL * 2.5,
                       alpha=0.6, edgecolors="none", zorder=2)

            for site, _lab, _ in highlight_entries:
                site_data = valid[valid["site_name"] == site]
                if not site_data.empty:
                    color = get_site_color(site)
                    ax.scatter(site_data[xcol], site_data[ycol],
                               color=color, s=SCATTER_SIZE_SMALL * 2.5,
                               alpha=0.6, edgecolors="none", zorder=3)

            # Pearson R on log-transformed values
            r, p = stats.pearsonr(log_x, log_y)

            # Best-fit line
            slope, intercept = np.polyfit(log_x, log_y, 1)
            fit_x = np.linspace(log_x.min(), log_x.max(), 100)
            fit_y = slope * fit_x + intercept
            ax.plot(10**fit_x, 10**fit_y, color="black", linewidth=1.5,
                    linestyle="-", zorder=4)

            if p == 0 or p < 1e-300:
                p_str = "p < 10$^{-300}$"
            else:
                exp = int(np.floor(np.log10(p)))
                mantissa = p / 10**exp
                p_str = f"p = {mantissa:.1f} × 10$^{{{exp}}}$"

            ax.text(0.05, 0.95, f"R = {r:.2f}, {p_str}",
                    transform=ax.transAxes,
                    fontsize=FONT_SIZE_BASE, va="top", ha="left")
            ax.text(0.05, 0.82, f"n = {len(valid):,}",
                    transform=ax.transAxes,
                    fontsize=FONT_SIZE_BASE, va="top", ha="left")

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, zorder=1)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=FONT_SIZE_BASE + 2)

            # Only show axis labels on edges
            if i == n - 1:
                ax.set_xlabel(xlabel, fontsize=FONT_SIZE_BASE)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=FONT_SIZE_BASE)
            else:
                ax.tick_params(labelleft=False)

    # Uniform axis limits and ticks across ALL scatter panels
    all_lims = []
    for i in range(n):
        for j in range(n):
            if i > j:
                ax = axes[i, j]
                all_lims.extend(ax.get_xlim())
                all_lims.extend(ax.get_ylim())
    shared_lim = (min(all_lims), max(all_lims))
    import matplotlib.ticker as mticker
    shared_ticks = [1e-5, 1e-3, 1e-1]
    for i in range(n):
        for j in range(n):
            if i > j:
                ax = axes[i, j]
                ax.set_xlim(shared_lim)
                ax.set_ylim(shared_lim)
                ax.set_xticks(shared_ticks)
                ax.set_yticks(shared_ticks)
                ax.xaxis.set_minor_locator(mticker.NullLocator())
                ax.yaxis.set_minor_locator(mticker.NullLocator())

    # Add legend using highlight sites
    from matplotlib.lines import Line2D
    handles = []
    labels = []
    for site, _lab, label in iter_highlight_entries():
        handles.append(Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=get_site_color(site),
                              markersize=8, linestyle="None"))
        labels.append(label)
    handles.append(Line2D([0], [0], marker="o", color="w",
                          markerfacecolor="#CCCCCC", markersize=8, linestyle="None"))
    labels.append("Other sites")

    # Place legend in the upper-right empty space (above diagonal)
    # Use axes[0, n-1] position as anchor (top-right cell)
    fig.legend(handles, labels, loc="center",
               bbox_to_anchor=(0.56, 0.66),
               fontsize=FONT_SIZE_LARGE, frameon=False, ncol=1)

    if save_path:
        save_figure(fig, save_path)

    # Print stats
    print("\n--- Marker pairwise correlations (Pearson R, log-transformed) ---")
    for i in range(n):
        for j in range(i):
            xcol = MARKERS[j][0]
            ycol = MARKERS[i][0]
            valid = df[(df[xcol] > 0) & (df[ycol] > 0)]
            if not valid.empty:
                r, p = stats.pearsonr(np.log10(valid[xcol]), np.log10(valid[ycol]))
                print(f"  {MARKERS[j][1]:25s} vs {MARKERS[i][1]:25s}: "
                      f"R={r:.3f}, p={p:.2e}, n={len(valid)}")

    return fig


def run():
    return {"marker_correlations": plot_marker_correlations(
        save_path=str(FIGURES_DIR / "si_marker_correlations.png"))}


if __name__ == "__main__":
    run()
