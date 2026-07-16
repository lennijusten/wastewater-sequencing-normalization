#!/usr/bin/env python
"""
SI Figure: Viral composition — tobamovirus vs other viruses.

Stacked bar charts rebased to fraction of total viral reads (0-1).
Same layout and formatting as taxonomic composition figure.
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

VIRAL_COLORS = {"other_virus": "#81b1d3", "tobamovirus": "#fdb462"}


def _load_data():
    kr = load_kraken_summary()
    meta = load_sample_metadata()
    df = kr.merge(meta[["sample_id"]], on="sample_id", how="left")
    df["date"] = pd.to_datetime(df["date"])
    # Compute fractions of viral reads
    df["tobamo_of_viral"] = np.where(
        df["virus_fraction"] > 0,
        df["tobamovirus_fraction"] / df["virus_fraction"], 0)
    df["other_of_viral"] = np.where(
        df["virus_fraction"] > 0,
        1 - df["tobamo_of_viral"], 0)
    return df


def _get_ordered_sites(df):
    return get_sorted_sites(df["site_name"].unique().tolist())


def _get_site_data(df, site):
    return df[df["site_name"] == site].copy().sort_values("date")


def plot_viral_composition(save_path=None):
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
        if site_df.empty:
            ax.set_visible(False); continue

        dates = site_df["date"]
        max_bar_width = 10
        if len(dates) > 1:
            bar_width = min(np.median(dates.diff().dt.days.dropna()) * 0.8, max_bar_width)
        else:
            bar_width = 5

        other = site_df["other_of_viral"].fillna(0).values
        tobamo = site_df["tobamo_of_viral"].fillna(0).values

        label_other = "Other viruses" if idx == 0 else ""
        label_tobamo = "Tobamovirus" if idx == 0 else ""
        ax.bar(dates, other, width=bar_width, color=VIRAL_COLORS["other_virus"],
               edgecolor="none", label=label_other)
        ax.bar(dates, tobamo, bottom=other, width=bar_width,
               color=VIRAL_COLORS["tobamovirus"], edgecolor="none", label=label_tobamo)

        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda x, p: "0" if x == 0 else "1" if x == 1 else f"{x:.1f}"))

        ax.set_title(site, fontsize=FONT_SIZE_SMALL, loc="left", pad=3)
        ax.tick_params(axis="both", labelsize=FONT_SIZE_SMALL)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.set_xlim(date_min - buffer, date_max + buffer)
        if idx % ncols != 0: ax.tick_params(labelleft=False)
        row = idx // ncols
        if row < nrows - 1: ax.tick_params(labelbottom=False)
        else: format_date_axis(ax, date_range_days=date_range_days)

    for idx in range(len(sites), len(axes)):
        ax = axes[idx]; row = idx // ncols
        if row == nrows - 1:
            ax.set_xlim(date_min - buffer, date_max + buffer)
            ax.set_ylim(0, 1); ax.set_yticks([])
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_visible(False)
            format_date_axis(ax, date_range_days=date_range_days)
        else: ax.set_visible(False)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=2, fontsize=FONT_SIZE_BASE, frameon=False)

    fig.text(0.02, 0.5, "Fraction of viral reads", va="center", rotation="vertical",
             fontsize=FONT_SIZE_LARGE)

    if save_path:
        save_figure(fig, save_path)

    # Print stats
    print(f"\n--- Viral composition stats ---")
    tobamo_frac = df["tobamo_of_viral"].dropna()
    other_frac = df["other_of_viral"].dropna()
    print(f"\nOverall (per-sample fraction of viral reads):")
    print(f"  Tobamovirus: median={tobamo_frac.median():.3f} [mean={tobamo_frac.mean():.3f} ± {tobamo_frac.std():.3f}], "
          f"range=[{tobamo_frac.min():.3f}, {tobamo_frac.max():.3f}]")
    print(f"  Other virus: median={other_frac.median():.3f} [mean={other_frac.mean():.3f} ± {other_frac.std():.3f}], "
          f"range=[{other_frac.min():.3f}, {other_frac.max():.3f}]")
    print(f"\nPer-site median tobamovirus fraction of viral reads:")
    site_meds = df.groupby("site_name")["tobamo_of_viral"].median().sort_values(ascending=False)
    for site, med in site_meds.items():
        site_vals = df[df["site_name"] == site]["tobamo_of_viral"].dropna()
        print(f"  {site:40s}: median={med:.3f}, range=[{site_vals.min():.3f}, {site_vals.max():.3f}]")

    return fig


def run():
    return {"viral": plot_viral_composition(
        save_path=str(FIGURES_DIR / "si_viral_composition.png"))}


if __name__ == "__main__":
    run()
