#!/usr/bin/env python
"""
SI Figure: Read depth (total read pairs) time series for all sites.

Bar charts showing read pairs per sample over time.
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



def _load_data():
    kr = load_kraken_summary()
    meta = load_sample_metadata()
    df = kr.merge(meta[["sample_id"]], on="sample_id", how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _get_ordered_sites(df):
    return get_sorted_sites(df["site_name"].unique().tolist())


def _get_site_data(df, site):
    return df[df["site_name"] == site].copy().sort_values("date")


def plot_read_depth(save_path=None):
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
                           left=0.08, right=0.98, top=0.96, bottom=0.04)

    axes = [fig.add_subplot(gs[i, j]) for i in range(nrows) for j in range(ncols)]

    date_min = df["date"].min()
    date_max = df["date"].max()
    buffer = pd.Timedelta(days=7)
    date_range_days = 731
    global_max = df["total_read_pairs"].max() / 1e9

    for idx, site in enumerate(sites):
        ax = axes[idx]
        site_df = _get_site_data(df, site)
        if site_df.empty:
            ax.set_visible(False); continue

        dates = site_df["date"]
        read_pairs = site_df["total_read_pairs"] / 1e9
        max_bar_width = 10
        if len(dates) > 1:
            intervals = dates.diff().dt.days.dropna()
            bar_width = min(np.median(intervals) * 0.8, max_bar_width)
        else:
            bar_width = 5

        color = get_site_color(site)
        ax.bar(dates, read_pairs, width=bar_width, color=color, edgecolor="none", alpha=0.8)

        ax.set_ylim(0, global_max * 1.05)

        ax.set_title(site, fontsize=FONT_SIZE_SMALL, loc="left", pad=3)
        ax.tick_params(axis="both", labelsize=FONT_SIZE_SMALL)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlim(date_min - buffer, date_max + buffer)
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
            ax.set_ylim(0, global_max * 1.05); ax.set_yticks([])
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_visible(False)
            format_date_axis(ax, date_range_days=date_range_days)
        else:
            ax.set_visible(False)

    fig.text(0.02, 0.5, "Read pairs (billions)", va="center", rotation="vertical",
             fontsize=FONT_SIZE_LARGE)

    if save_path:
        save_figure(fig, save_path)

    # Print stats
    rp = df["total_read_pairs"].dropna()
    print(f"\n--- Read depth stats ---")
    print(f"  Overall: median={rp.median()/1e9:.2f}B, range=[{rp.min()/1e9:.2f}B, {rp.max()/1e9:.2f}B], n={len(rp)}")

    return fig


def run():
    return {"read_depth": plot_read_depth(
        save_path=str(FIGURES_DIR / "si_read_depth.png"))}


if __name__ == "__main__":
    run()
