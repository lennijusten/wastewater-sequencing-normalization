#!/usr/bin/env python
"""
Fecal marker temporal profiles.

Two columns: fraction of total reads | fraction of non-rRNA reads.
One row per marker. Highlighted sites in color, others in gray.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import (
    FONT_SIZE_BASE, FONT_SIZE_LARGE, LINE_WIDTH, LINE_ALPHA,
    SCATTER_SIZE_SMALL, get_site_color, get_sorted_sites,
    format_date_axis, save_figure, calculate_mmwr_smoothed_trend,
    init_plotting_style, iter_highlight_entries,
)
from data_loaders import load_kraken_summary, load_sample_metadata
from smoothing import MGS_KERNEL

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# Paired rows: (total_col, nonrrna_col, label, log_scale)
ROWS_PAIRED = [
    ("rrna_fraction", None, "rRNA", False),
    ("pmmov_fraction", "pmmov_fraction_nonrrna", "PMMoV", True),
    ("tobrfv_fraction", "tobrfv_fraction_nonrrna", "ToBRFV", True),
    ("tobamovirus_fraction", "tobamovirus_fraction_nonrrna", "Tobamovirus", True),
    ("human_nonrrna_fraction", "human_nonrrna_fraction_nonrrna", "Human", True),
    ("crassvirales_fraction", "crassvirales_fraction_nonrrna", "Crassvirales", True),
    ("sabc_fraction", "sabc_fraction_nonrrna", "SABC", True),
]

DISPLAY_SKIP = {"Boston DITP North, MA": 1, "Boston DITP South, MA": 1}


def _prepare_data():
    df = load_kraken_summary().copy()

    nonrrna = (1 - df["rrna_fraction"]).clip(lower=1e-10)
    df["nonrrna_fraction"] = 1 - df["rrna_fraction"]
    df["virus_fraction_nonrrna"] = df["virus_fraction"] / nonrrna
    df["pmmov_fraction_nonrrna"] = df["pmmov_fraction"] / nonrrna
    df["tobrfv_fraction_nonrrna"] = df["tobrfv_fraction"] / nonrrna
    df["tobamovirus_fraction_nonrrna"] = df["tobamovirus_fraction"] / nonrrna
    if "human_nonrrna_fraction" in df.columns:
        df["human_nonrrna_fraction_nonrrna"] = df["human_nonrrna_fraction"] / nonrrna
    sabc_cols = ["f_prausnitzii_nonrrna_counts", "r_intestinalis_nonrrna_counts",
                 "p_dorei_nonrrna_counts", "p_vulgatus_nonrrna_counts"]
    if all(c in df.columns for c in sabc_cols):
        sabc_sum = df[sabc_cols].fillna(0).sum(axis=1)
        df["sabc_fraction"] = np.where(
            df["n_reads_profiled"] > 0, sabc_sum / df["n_reads_profiled"], np.nan)
        df["sabc_fraction_nonrrna"] = df["sabc_fraction"] / nonrrna
    if "crassvirales_fraction" in df.columns:
        df["crassvirales_fraction_nonrrna"] = df["crassvirales_fraction"] / nonrrna
    return df


def _display_clip(sdf, site):
    n_skip = DISPLAY_SKIP.get(site, 0)
    if n_skip == 0:
        return sdf
    dates = sdf["date"].sort_values().unique()
    if len(dates) <= n_skip:
        return sdf.iloc[0:0]
    return sdf[~sdf["date"].isin(dates[:n_skip])]


def _plot_lines(ax, sites, df, value_col, highlight_entries, add_labels=False):
    hl_sites = {s for s, _, _ in highlight_entries}
    hl_label = {s: lbl for s, _, lbl in highlight_entries}

    for site in sites:
        if site in hl_sites:
            continue
        sdf = df[df["site_name"] == site].sort_values("date")
        if len(sdf) >= 2:
            smoothed = calculate_mmwr_smoothed_trend(sdf, "date", value_col,
                                                     kernel=MGS_KERNEL)
            sdf_disp = _display_clip(sdf, site)
            if not smoothed.empty and not sdf_disp.empty:
                disp_min = pd.to_datetime(sdf_disp["date"].min())
                sm_clip = smoothed[pd.to_datetime(smoothed["date"]) >= disp_min]
                if not sm_clip.empty:
                    ax.plot(sm_clip["date"], sm_clip["smoothed_values"],
                            color="#CCCCCC", linewidth=LINE_WIDTH, alpha=0.6,
                            zorder=1)

    for site in sites:
        if site not in hl_sites:
            continue
        sdf = df[df["site_name"] == site].sort_values("date")
        if sdf.empty:
            continue
        color = get_site_color(site)
        sdf_disp = _display_clip(sdf, site)
        ax.scatter(sdf_disp["date"], sdf_disp[value_col],
                   color=color, s=SCATTER_SIZE_SMALL * 2.5, alpha=0.4,
                   zorder=2, edgecolors="none")
        label = hl_label[site] if add_labels else None
        if len(sdf) >= 2:
            smoothed = calculate_mmwr_smoothed_trend(sdf, "date", value_col,
                                                     kernel=MGS_KERNEL)
            if not smoothed.empty and not sdf_disp.empty:
                disp_min = pd.to_datetime(sdf_disp["date"].min())
                sm_clip = smoothed[pd.to_datetime(smoothed["date"]) >= disp_min]
                if not sm_clip.empty:
                    ax.plot(sm_clip["date"], sm_clip["smoothed_values"],
                            color=color, linewidth=LINE_WIDTH * 1.5,
                            alpha=LINE_ALPHA, label=label, zorder=3)


def plot_marker_panel(save_path=None, highlight_entries=None):
    if highlight_entries is None:
        highlight_entries = list(iter_highlight_entries())

    df = _prepare_data()
    sites = get_sorted_sites(df["site_name"].unique())

    buffer_days = 7
    date_min = df["date"].min() - pd.Timedelta(days=buffer_days)
    date_max = df["date"].max() + pd.Timedelta(days=buffer_days)

    n_rows = len(ROWS_PAIRED)
    fig = plt.figure(figsize=(18, 2.5 * n_rows + 1.5))
    gs = fig.add_gridspec(n_rows, 2,
                          wspace=0.06, hspace=0.10,
                          top=0.92, bottom=0.06, left=0.07, right=0.98)

    axes = {}

    for row_idx, (total_col, nonrrna_col, label, log_scale) in enumerate(ROWS_PAIRED):
        cols_to_plot = [
            (0, total_col),
            (1, nonrrna_col),
        ]

        for col_idx, value_col in cols_to_plot:
            if value_col is None:
                ax = fig.add_subplot(gs[row_idx, col_idx])
                ax.set_visible(False)
                axes[(row_idx, col_idx)] = ax
                continue

            ax = fig.add_subplot(gs[row_idx, col_idx])
            axes[(row_idx, col_idx)] = ax

            if row_idx > 0 and (0, col_idx) in axes:
                ax.sharex(axes[(0, col_idx)])

            add_labels = (row_idx == 0 and col_idx == 0)
            _plot_lines(ax, sites, df, value_col, highlight_entries, add_labels)

            ax.set_xlim(date_min, date_max)
            ax.tick_params(axis="both", labelsize=FONT_SIZE_BASE + 4)
            ax.grid(True, alpha=0.3, zorder=1)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if log_scale:
                ax.set_yscale("log")
            elif value_col == "rrna_fraction":
                ax.set_ylim(0, 1)

            if col_idx == 0:
                ax.set_ylabel(label, fontsize=FONT_SIZE_LARGE + 4)
            else:
                ax.tick_params(labelleft=False)

            if row_idx < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                format_date_axis(ax, date_range_days=731)
                plt.setp(ax.xaxis.get_majorticklabels(),
                         fontsize=FONT_SIZE_BASE + 4)

    log_rows = [i for i, (_, nr_col, _, ls) in enumerate(ROWS_PAIRED) if ls]
    for col_idx in (0, 1):
        all_ylims = []
        for ri in log_rows:
            if (ri, col_idx) in axes and axes[(ri, col_idx)].get_visible():
                all_ylims.extend(axes[(ri, col_idx)].get_ylim())
        if all_ylims:
            shared_bottom = 1e-6
            shared_top = max(all_ylims)
            for ri in log_rows:
                if (ri, col_idx) in axes and axes[(ri, col_idx)].get_visible():
                    axes[(ri, col_idx)].set_ylim(shared_bottom, shared_top)

    handles, labels = [], []
    if (0, 0) in axes:
        handles, labels = axes[(0, 0)].get_legend_handles_labels()
    other = Line2D([0], [0], color="#CCCCCC", linewidth=LINE_WIDTH * 1.5, alpha=0.6)
    if handles:
        fig.legend(handles + [other],
                   labels + ["Other sites"],
                   loc="upper left", bbox_to_anchor=(0.07, 1.02),
                   ncol=3, fontsize=FONT_SIZE_LARGE, frameon=False)

    fig.canvas.draw()
    headers = [
        (0, "Fraction of total reads"),
        (1, "Fraction of non-rRNA reads"),
    ]
    for col_idx, header_label in headers:
        x0, x1, y1 = None, None, None
        for ri in range(n_rows):
            if (ri, col_idx) in axes and axes[(ri, col_idx)].get_visible():
                bbox = axes[(ri, col_idx)].get_position()
                x0 = bbox.x0
                x1 = bbox.x1
                y1 = bbox.y1
                break
        if x0 is None:
            continue
        box_y = y1 + 0.012
        h = 0.020
        fig.patches.append(Rectangle(
            (x0, box_y), x1 - x0, h,
            transform=fig.transFigure, facecolor="#CCCCCC",
            edgecolor="none", zorder=0, alpha=0.5))
        fig.text((x0 + x1) / 2, box_y + h / 2, header_label,
                 fontsize=FONT_SIZE_BASE + 4, ha="center", va="center", zorder=10)

    if save_path:
        save_figure(fig, save_path)

    print(f"\n--- rRNA fraction ---")
    rrna = df["rrna_fraction"].dropna()
    print(f"  median={rrna.median():.3f}, mean={rrna.mean():.3f}, "
          f"range=[{rrna.min():.3f}, {rrna.max():.3f}]")
    print(f"  25th={rrna.quantile(0.25):.3f}, 75th={rrna.quantile(0.75):.3f}, "
          f"IQR={rrna.quantile(0.75) - rrna.quantile(0.25):.3f}")
    print(f"  n={len(rrna)} samples")

    print(f"\n--- Marker stats (fraction of total reads) ---")
    for col, label in [("rrna_fraction", "rRNA fraction"),
                       ("tobrfv_fraction", "ToBRFV fraction"),
                       ("pmmov_fraction", "PMMoV fraction"),
                       ("tobamovirus_fraction", "Tobamovirus fraction"),
                       ("virus_fraction", "Virus fraction"),
                       ("human_nonrrna_fraction", "Human (non-rRNA) fraction"),
                       ("human_total_fraction", "Human (total) fraction")]:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        print(f"  {label:30s}: median={vals.median():.5f}, "
              f"range=[{vals.min():.5f}, {vals.max():.5f}]")

    print(f"\n--- Marker stats (fraction of non-rRNA reads) ---")
    for col, label in [("tobrfv_fraction_nonrrna", "ToBRFV (non-rRNA)"),
                       ("pmmov_fraction_nonrrna", "PMMoV (non-rRNA)"),
                       ("tobamovirus_fraction_nonrrna", "Tobamovirus (non-rRNA)"),
                       ("virus_fraction_nonrrna", "Virus (non-rRNA)"),
                       ("human_nonrrna_fraction_nonrrna", "Human (non-rRNA / non-rRNA)")]:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        print(f"  {label:35s}: median={vals.median():.5f}, "
              f"range=[{vals.min():.5f}, {vals.max():.5f}]")

    print(f"\n--- Temporal variability (within-site CV) ---")
    for col, label in [("tobrfv_fraction", "ToBRFV (total)"),
                       ("pmmov_fraction", "PMMoV (total)"),
                       ("tobamovirus_fraction", "Tobamovirus (total)"),
                       ("virus_fraction", "Virus (total)"),
                       ("human_nonrrna_fraction", "Human non-rRNA (total)"),
                       ("tobrfv_fraction_nonrrna", "ToBRFV (non-rRNA)"),
                       ("pmmov_fraction_nonrrna", "PMMoV (non-rRNA)"),
                       ("tobamovirus_fraction_nonrrna", "Tobamovirus (non-rRNA)"),
                       ("virus_fraction_nonrrna", "Virus (non-rRNA)"),
                       ("human_nonrrna_fraction_nonrrna", "Human (non-rRNA / non-rRNA)")]:
        if col not in df.columns:
            continue
        site_cvs = df.groupby("site_name")[col].agg(
            lambda x: x.std() / x.mean() if x.mean() > 0 else float("nan"))
        valid_cvs = site_cvs.dropna()
        if not valid_cvs.empty:
            print(f"  {label:35s} CV: median={valid_cvs.median():.2f}, "
                  f"range=[{valid_cvs.min():.2f}, {valid_cvs.max():.2f}]")

    print(f"\n--- Marker relationships ---")
    both = df[(df["tobrfv_fraction"] > 0) & (df["pmmov_fraction"] > 0)]
    if not both.empty:
        fold = both["tobrfv_fraction"] / both["pmmov_fraction"]
        print(f"  ToBRFV / PMMoV: median={fold.median():.1f}x, "
              f"range=[{fold.min():.1f}x, {fold.max():.1f}x]")

    kr = load_kraken_summary()
    valid = kr[(kr["tobamovirus_counts"] > 0)
               & ((kr["pmmov_counts"] + kr["tobrfv_counts"]) > 0)]
    if not valid.empty:
        ratio = valid["tobamovirus_counts"] / (valid["pmmov_counts"] + valid["tobrfv_counts"])
        excess_pct = (ratio - 1) * 100
        print(f"  Tobamovirus / (PMMoV + ToBRFV): median ratio={ratio.median():.2f}, "
              f"median excess={excess_pct.median():.0f}%")

    return fig


def run():
    panel = plot_marker_panel(
        save_path=str(FIGURES_DIR / "si_marker_panel.png"))
    return {"marker_panel": panel}


if __name__ == "__main__":
    run()
