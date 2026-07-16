#!/usr/bin/env python
"""
SI Figure: Tobamovirus genus species composition.

Stacked bar charts rebased to fraction of total tobamovirus reads (0-1).
Uses first-principles species data from exported tobamovirus_species.tsv.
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
from data_loaders import load_kraken_summary, load_sample_metadata, _DATA_DIR

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"


SPECIES_COLORS = {
    "ToBRFV": "#E07B54",
    "PMMoV": "#5B8DB8",
    "CGMMV": "#2ECC71",
    "TMGMV": "#9B59B6",
    "TMV": "#F39C12",
    "TSAMV": "#E74C3C",
    "BPeMV": "#1ABC9C",
}

SPECIES_FULL_NAMES = {
    "ToBRFV": "Tomato brown rugose fruit virus",
    "PMMoV": "Pepper mild mottle virus",
    "CGMMV": "Cucumber green mottle mosaic virus",
    "TMGMV": "Tobacco mild green mosaic virus",
    "TMV": "Tomato mosaic virus",
    "TSAMV": "Tropical soda apple mosaic virus",
    "BPeMV": "Bell pepper mottle virus",
}


def _load_data():
    kr = load_kraken_summary()
    meta = load_sample_metadata()
    df = kr.merge(meta[["sample_id"]], on="sample_id", how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _load_tobamo_species():
    path = _DATA_DIR / "tobamovirus_species.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Run: python scripts/export_tobamovirus_species.py")
    df = pd.read_csv(path, sep="\t")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _get_ordered_sites(df):
    return get_sorted_sites(df["site_name"].unique().tolist())


def _get_site_data(df, site):
    return df[df["site_name"] == site].copy().sort_values("date")


def plot_tobamovirus_species(save_path=None):
    df = _load_data()
    tobamo = _load_tobamo_species()

    # Determine top species globally
    top = tobamo.groupby("species_name")["clade_reads"].sum().sort_values(ascending=False)
    top_species = top.head(6).index.tolist()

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

        site_tobamo = tobamo[tobamo["site_name"] == site]

        dates = sorted(site_df["date"].unique())
        max_bar_width = 10
        if len(dates) > 1:
            intervals = pd.Series(dates).diff().dt.days.dropna()
            bar_width = min(np.median(intervals) * 0.8, max_bar_width)
        else:
            bar_width = 5

        # Build per-date species fractions (of tobamovirus total)
        bottom = np.zeros(len(dates))
        is_first = (idx == 0)

        for species in top_species:
            color = SPECIES_COLORS.get(species, "#95A5A6")
            vals = []
            for d in dates:
                sp = site_tobamo[(site_tobamo["date"] == d) & (site_tobamo["species_name"] == species)]
                kr = site_df[site_df["date"] == d]
                sp_reads = sp["clade_reads"].sum() if not sp.empty else 0
                tobamo_total = kr["tobamovirus_counts"].iloc[0] if not kr.empty else 0
                vals.append(sp_reads / tobamo_total if tobamo_total > 0 else 0)
            vals = np.array(vals)
            label = species if is_first else ""
            ax.bar(dates, vals, bottom=bottom, width=bar_width,
                   color=color, edgecolor="none", label=label)
            bottom += vals

        # Other
        other = np.maximum(1 - bottom, 0)
        label = "Other" if is_first else ""
        ax.bar(dates, other, bottom=bottom, width=bar_width,
               color="#CCCCCC", edgecolor="none", label=label)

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
    full_labels = [SPECIES_FULL_NAMES.get(name, name) for name in l]
    fig.legend(h, full_labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=3, fontsize=FONT_SIZE_SMALL, frameon=False)

    fig.text(0.02, 0.5, "Fraction of tobamovirus reads", va="center", rotation="vertical",
             fontsize=FONT_SIZE_LARGE)

    if save_path:
        save_figure(fig, save_path)

    # Print stats
    print(f"\n--- Tobamovirus species stats ---")
    species_totals = tobamo.groupby("species_name")["clade_reads"].sum().sort_values(ascending=False)
    grand_total = species_totals.sum()

    print(f"\nAggregate (all reads pooled):")
    for species, total in species_totals.head(8).items():
        pct = 100 * total / grand_total if grand_total > 0 else 0
        full = SPECIES_FULL_NAMES.get(species, species)
        print(f"  {full}: {pct:.1f}%")

    print(f"\nPer-sample fraction of tobamovirus reads (median [mean ± std], range):")
    sample_totals = tobamo.groupby("sample_id")["clade_reads"].sum()
    for species in species_totals.head(8).index:
        sp = tobamo[tobamo["species_name"] == species].groupby("sample_id")["clade_reads"].sum()
        fracs = (sp / sample_totals).reindex(sample_totals.index).fillna(0)
        full = SPECIES_FULL_NAMES.get(species, species)
        print(f"  {full:45s}: {fracs.median():.3f} [{fracs.mean():.3f} ± {fracs.std():.3f}], "
              f"range=[{fracs.min():.3f}, {fracs.max():.3f}]")

    print(f"\nPer-site median fraction:")
    for species in species_totals.head(6).index:
        sp_by_sample = tobamo[tobamo["species_name"] == species].groupby(
            ["site_name", "sample_id"])["clade_reads"].sum()
        total_by_sample = tobamo.groupby(["site_name", "sample_id"])["clade_reads"].sum()
        fracs_flat = (sp_by_sample / total_by_sample).reset_index(name="frac")
        site_medians = fracs_flat.groupby("site_name")["frac"].median().sort_values(ascending=False)
        full = SPECIES_FULL_NAMES.get(species, species)
        print(f"  {full}:")
        for site, med in site_medians.items():
            print(f"    {site:40s}: {med:.3f}")

    return fig


def run():
    return {"tobamovirus": plot_tobamovirus_species(
        save_path=str(FIGURES_DIR / "si_tobamovirus_species.png"))}


if __name__ == "__main__":
    run()
