#!/usr/bin/env python
"""SI figure: sensitivity of Epic ΔR to suppressed-cell handling.

Epic Cosmos suppresses cells representing ten or fewer encounters. The
manuscript treats suppressed cells as zero, preserving low-incidence
weeks as informative observations. This figure compares that policy
against dropping suppressed cells (NaN) for every per-site Epic
(pathogen × normalization) cell. WW-PCR and NHSN rows are unaffected
and are excluded.

One panel per non-baseline normalization (7 panels). In each, points
are per-site ΔR values (R_normalized − R_total) for one (pathogen × site)
combination: x under the suppressed = 0 policy, y under the suppressed
= drop policy. Identity line in grey; tight clustering on the line
indicates the policy choice is immaterial at the site level.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_config import (
    init_plotting_style, FONT_SIZE_BASE, FONT_SIZE_LARGE, save_figure)
import compute_correlations as cc
import data_loaders

init_plotting_style()

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
_CACHE = (Path(__file__).resolve().parent.parent / "tables"
          / "sensitivity_suppressed_per_site.tsv")

NORM_ORDER = [
    "non-rRNA", "PMMoV", "ToBRFV", "Tobamovirus",
    "human", "Crassvirales", "SABC",
]
NORM_KEY = {  # internal key -> display title
    "rrna": "A_non-rRNA", "pmmov": "A_PMMoV", "tobrfv": "A_ToBRFV",
    "tobamovirus": "A_Tobamovirus", "human": "A_human",
    "crassvirales": "A_Crassvirales", "sabc": "A_SABC",
}
NORM_DISPLAY_ORDER = [
    "A_non-rRNA", "A_PMMoV", "A_ToBRFV", "A_Tobamovirus",
    "A_human", "A_Crassvirales", "A_SABC",
]

PATHOGEN_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)",
    "RSV", "HMPV", "Norovirus", "Rotavirus", "Enterovirus D68",
]
PATHOGEN_COLORS = {
    "SARS-CoV-2":           "#0072B2",
    "Influenza A":          "#E69F00",
    "Influenza B":          "#D55E00",
    "Influenza (combined)": "#CC79A7",
    "RSV":                  "#009E73",
    "HMPV":                 "#56B4E9",
    "Norovirus":            "#000000",
    "Rotavirus":            "#999999",
    "Enterovirus D68":      "#F0E442",
}


def _run_policy(policy):
    """Re-run compute_all_correlations under a given Epic suppression policy
    and return the included Epic rows only."""
    original = data_loaders.load_epic_clinical
    data_loaders.load_epic_clinical = lambda: original(
        suppressed_handling=policy)
    cc.load_epic_clinical = data_loaders.load_epic_clinical
    try:
        corr = cc.compute_all_correlations()
    finally:
        data_loaders.load_epic_clinical = original
        cc.load_epic_clinical = original
    return corr[(corr["source"] == "epic") & corr["include"]
                 & corr["spearman_r"].notna()].copy()


def _per_site_delta(corr):
    """Return long DataFrame with one row per (site, pathogen, normalization)
    holding the per-site ΔR (R_normalized − R_A_total)."""
    base = corr[corr["mgs_normalization"] == "ra"][
        ["site_name", "pathogen", "spearman_r"]].rename(
        columns={"spearman_r": "r_ra"})
    norm = corr[corr["mgs_normalization"] != "ra"].rename(
        columns={"spearman_r": "r_norm"})
    out = norm.merge(base, on=["site_name", "pathogen"], how="inner")
    out["delta_r"] = out["r_norm"] - out["r_ra"]
    return out[["site_name", "pathogen", "mgs_normalization", "delta_r"]]


def _build_per_site_table():
    """Run the pipeline once per policy, compute per-site ΔR, and merge so
    each (site, pathogen, normalization) cell carries the ΔR under both
    policies. Only cells that pass the headline include criterion under
    both policies are retained."""
    print("Running Epic correlations under suppressed = 0 ...")
    zero = _per_site_delta(_run_policy("zero")).rename(
        columns={"delta_r": "delta_r_zero"})
    print("Running Epic correlations under suppressed = drop ...")
    drop = _per_site_delta(_run_policy("drop")).rename(
        columns={"delta_r": "delta_r_drop"})
    merged = zero.merge(
        drop, on=["site_name", "pathogen", "mgs_normalization"], how="inner")
    merged["normalization"] = merged["mgs_normalization"].map(NORM_KEY)
    merged = merged[["site_name", "pathogen", "normalization",
                     "delta_r_zero", "delta_r_drop"]]
    merged["abs_delta"] = (merged["delta_r_drop"]
                            - merged["delta_r_zero"]).abs()
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(_CACHE, sep="\t", index=False)
    print(f"Wrote {len(merged):,} (site × pathogen × norm) rows to {_CACHE}")
    return merged


def _load_per_site_table(use_cache=True):
    if use_cache and _CACHE.exists():
        return pd.read_csv(_CACHE, sep="\t")
    return _build_per_site_table()


def _plot_panel(ax, sub, title, lo, hi, show_xlabel, show_ylabel):
    """Identity scatter for one normalization. Points are per-site
    (pathogen × site) ΔR values, colored by pathogen."""
    ax.plot([lo, hi], [lo, hi], color="#888888", linewidth=0.9,
            linestyle="--", zorder=1)
    ax.axhline(0, color="#DDDDDD", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#DDDDDD", linewidth=0.5, zorder=0)

    for pathogen in PATHOGEN_ORDER:
        rows = sub[sub["pathogen"] == pathogen]
        if rows.empty:
            continue
        ax.scatter(rows["delta_r_zero"], rows["delta_r_drop"],
                   s=28, color=PATHOGEN_COLORS[pathogen],
                   alpha=0.75, edgecolors="white", linewidths=0.4,
                   zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=FONT_SIZE_BASE + 1, pad=4)
    ax.tick_params(labelsize=FONT_SIZE_BASE - 2)
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_xlabel:
        ax.set_xlabel(r"Per-site $\Delta R$ (suppressed = 0)",
                      fontsize=FONT_SIZE_BASE)
    if show_ylabel:
        ax.set_ylabel(r"Per-site $\Delta R$ (suppressed = drop)",
                      fontsize=FONT_SIZE_BASE)


def plot(save_path=None):
    df = _load_per_site_table()

    # Shared symmetric axis limits across all panels.
    lo = min(df["delta_r_zero"].min(), df["delta_r_drop"].min()) - 0.05
    hi = max(df["delta_r_zero"].max(), df["delta_r_drop"].max()) + 0.05

    n_cols = 4
    n_rows = 2  # 8 cells; 7 used + 1 reserved for the legend
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 8.5))
    axes = axes.flatten()

    for i, norm in enumerate(NORM_DISPLAY_ORDER):
        sub = df[df["normalization"] == norm]
        row, col = divmod(i, n_cols)
        show_xlabel = (row == n_rows - 1) or (i + n_cols >= len(NORM_DISPLAY_ORDER))
        show_ylabel = (col == 0)
        _plot_panel(axes[i], sub, norm, lo, hi,
                    show_xlabel=show_xlabel, show_ylabel=show_ylabel)

    # Pathogen legend in the otherwise empty 8th cell.
    legend_ax = axes[-1]
    legend_ax.axis("off")
    pathogens_present = [p for p in PATHOGEN_ORDER
                          if (df["pathogen"] == p).any()]
    handles = [
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor=PATHOGEN_COLORS[p], markeredgecolor="white",
               markersize=10, label=p)
        for p in pathogens_present
    ]
    legend_ax.legend(handles=handles, loc="center",
                     frameon=False, fontsize=FONT_SIZE_BASE,
                     title="Pathogen", title_fontsize=FONT_SIZE_BASE + 1,
                     handletextpad=0.5, labelspacing=0.55)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.08,
                        wspace=0.25, hspace=0.35)

    if save_path:
        save_figure(fig, save_path)
    return fig, df


def print_stats():
    df = _load_per_site_table()
    print("=== Epic per-site suppression-handling sensitivity ===")
    print(f"Per-(site × pathogen × norm) Epic cells:  {len(df)}")
    abs_delta = df["abs_delta"]
    print(f"Median |Δ(per-site ΔR)|:   {abs_delta.median():.4f}")
    print(f"Mean   |Δ(per-site ΔR)|:   {abs_delta.mean():.4f}")
    print(f"Max    |Δ(per-site ΔR)|:   {abs_delta.max():.4f}")
    print()
    per_norm = (df.groupby("normalization")["abs_delta"]
                  .agg(["mean", "max", "count"])
                  .reindex(NORM_DISPLAY_ORDER))
    print("Per-normalization mean and max |Δ|:")
    print(per_norm.to_string(float_format=lambda v: f"{v:.4f}"))


def run():
    fig, _ = plot(save_path=str(FIGURES_DIR
                                 / "si_suppression_sensitivity.png"))
    print_stats()
    return {"suppression_sensitivity": fig}


if __name__ == "__main__":
    run()
