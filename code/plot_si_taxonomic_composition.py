#!/usr/bin/env python
"""
SI Figure: Taxonomic composition time series for all sites.

Stacked bar charts showing high-level taxonomic composition (ribosomal,
bacteria, archaea, eukaryota, viruses, unclassified) over time.
Formatting matches the CASPER paper SI figures.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from data_loaders import load_kraken_summary, load_sample_metadata

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# Colors matching CASPER paper
TAXO_COLORS = {
    "ribosomal": "#8ed3c7",
    "unclassified": "#ffffb4",
    "archaea": "#bfbadb",
    "bacteria": "#fb8072",
    "eukaryota": "#81b1d3",
    "virus": "#fdb462",
}

CATEGORIES = ["virus", "eukaryota", "bacteria", "archaea", "unclassified", "ribosomal"]
CATEGORY_LABELS = {
    "virus": "Viruses", "eukaryota": "Eukaryota", "bacteria": "Bacteria",
    "archaea": "Archaea", "unclassified": "Unclassified", "ribosomal": "Ribosomal",
}

# Map to kraken_summary columns
FRACTION_COLS = {
    "virus": "virus_fraction",
    "eukaryota": "eukaryota_fraction",
    "bacteria": "bacteria_fraction",
    "archaea": "archaea_fraction",
    "unclassified": "unclassified_fraction",
    "ribosomal": "rrna_fraction",
}



def _load_data():
    kr = load_kraken_summary()
    df = kr.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df


def _get_ordered_sites(df):
    sites = df["site_name"].unique().tolist()
    return get_sorted_sites(sites)


def _get_site_data(df, site):
    return df[df["site_name"] == site].copy().sort_values("date")


def _plot_site(ax, site_df, site, is_first=False):
    if site_df.empty:
        return
    dates = site_df["date"]
    max_bar_width = 10
    if len(dates) > 1:
        intervals = dates.diff().dt.days.dropna()
        bar_width = min(np.median(intervals) * 0.8, max_bar_width)
    else:
        bar_width = 5

    # Rebase fractions so they sum to 1 (accounts for QC-filtered reads)
    raw = np.column_stack([site_df[FRACTION_COLS[cat]].fillna(0).values for cat in CATEGORIES])
    row_sums = raw.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1)
    rebased = raw / row_sums

    bottom = np.zeros(len(dates))
    for i, cat in enumerate(CATEGORIES):
        heights = rebased[:, i]
        label = CATEGORY_LABELS[cat] if is_first else ""
        ax.bar(dates, heights, bottom=bottom, width=bar_width,
               color=TAXO_COLORS[cat], edgecolor="none", label=label)
        bottom += heights

    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, p: "0" if x == 0 else "1" if x == 1 else f"{x:.1f}"))


def plot_taxonomic_composition(save_path=None):
    df = _load_data()
    sites = _get_ordered_sites(df)

    ncols = 2
    n = len(sites)
    nrows = math.ceil(n / ncols)

    row_h = 1.0
    total_h = nrows * row_h + 0.5
    fig = plt.figure(figsize=(14, total_h))

    gs = gridspec.GridSpec(nrows, ncols, figure=fig,
                           hspace=0.35, wspace=0.15,
                           left=0.08, right=0.98, top=0.94, bottom=0.04)

    axes = [fig.add_subplot(gs[i, j]) for i in range(nrows) for j in range(ncols)]

    date_min = df["date"].min()
    date_max = df["date"].max()
    buffer = pd.Timedelta(days=7)
    date_range_days = 731

    for idx, site in enumerate(sites):
        ax = axes[idx]
        site_df = _get_site_data(df, site)
        _plot_site(ax, site_df, site, is_first=(idx == 0))

        ax.set_title(site, fontsize=FONT_SIZE_SMALL, loc="left", pad=3)
        ax.set_xlim(date_min - buffer, date_max + buffer)
        ax.tick_params(axis="both", labelsize=FONT_SIZE_SMALL)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if idx % ncols != 0:
            ax.tick_params(labelleft=False)
        row = idx // ncols
        if row < nrows - 1:
            ax.tick_params(labelbottom=False)
        else:
            format_date_axis(ax, date_range_days=date_range_days)
    for idx in range(len(sites), len(axes)):
        ax = axes[idx]
        row = idx // ncols
        if row == nrows - 1:
            ax.set_xlim(date_min - buffer, date_max + buffer)
            ax.set_ylim(0, 1); ax.set_yticks([])
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_visible(False)
            format_date_axis(ax, date_range_days=date_range_days)
        else:
            ax.set_visible(False)

    # Legend (reversed to match visual stacking)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=6, fontsize=FONT_SIZE_BASE, frameon=False)

    fig.text(0.02, 0.5, "Relative abundance", va="center", rotation="vertical",
             fontsize=FONT_SIZE_LARGE)

    if save_path:
        save_figure(fig, save_path)

    # Print stats
    print("\n--- Taxonomic composition stats (rebased fractions) ---")
    print(f"\nOverall per-sample (median [mean ± std], range):")
    for cat in CATEGORIES[::-1]:
        col = FRACTION_COLS[cat]
        vals = df[col].dropna()
        print(f"  {CATEGORY_LABELS[cat]:15s}: {vals.median():.3f} [{vals.mean():.3f} ± {vals.std():.3f}], "
              f"range=[{vals.min():.3f}, {vals.max():.3f}]")

    print(f"\nPer-site median virus fraction:")
    col = FRACTION_COLS["virus"]
    site_meds = df.groupby("site_name")[col].median().sort_values(ascending=False)
    print(f"  {CATEGORY_LABELS['virus']}:")
    for site, med in site_meds.items():
        vals = df[df["site_name"] == site][col].dropna()
        print(f"    {site:45s}: {med:.3f}, "
              f"range=[{vals.min():.3f}, {vals.max():.3f}], n={len(vals)}")
    top_site = site_meds.idxmax()
    bot_site = site_meds.idxmin()
    print(f"    ---")
    print(f"    site-level median range: "
          f"{site_meds.min():.3f} ({bot_site}) to "
          f"{site_meds.max():.3f} ({top_site})")

    return fig


def run():
    return {"taxonomic": plot_taxonomic_composition(
        save_path=str(FIGURES_DIR / "si_taxonomic_composition.png"))}


if __name__ == "__main__":
    run()
