#!/usr/bin/env python
"""
Baseline R and ΔR by normalization method, per pathogen.

Left column (narrow): A_total and A_Tobamovirus Spearman R by pathogen,
  colored by comparison source.
Right column (wide): ΔR (R_norm − R_A_total) for each normalization method,
  colored by source, with per-source median ΔR + Wilcoxon stars below each row.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from compute_correlations import load_correlations
from data_loaders import load_summary_stats

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

PATHOGENS_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)",
    "RSV", "HMPV",
    "Norovirus", "Rotavirus", "Enterovirus D68",
]
# PATHOGEN_DISPLAY is imported from plot_config (via `from plot_config import *`).

NORMS_DELTA = [n for n in NORM_ORDER if n != "ra"]

SOURCES = [
    ("pcr", "Wastewater PCR"),
    ("epic", "Epic clinical"),
    ("nhsn", "NHSN HRD"),
]

SOURCE_COLORS = {
    "pcr": "#1b9e77",
    "epic": "#d95f02",
    "nhsn": "#e7298a",
}

SOURCE_OFFSETS = {"pcr": -0.18, "epic": 0.0, "nhsn": 0.18}
STAT_TEXT_OFFSETS = {"pcr": -0.33, "epic": 0.0, "nhsn": 0.33}

COLOR_IMPROVED = "#FFF3E0"
COLOR_DEGRADED = "#E8EAF6"


def plot_baseline_and_delta_r(save_path=None):
    corr_df = load_correlations()

    summ = load_summary_stats()
    stat_lookup = {}
    for _, row in summ.iterrows():
        key = (row["pathogen"], row["source"], row["normalization"])
        stars = row["stars"] if isinstance(row.get("stars"), str) else ""
        n = int(row["n_sites"]) if pd.notna(row.get("n_sites")) else None
        stat_lookup[key] = (row["median_delta_r"], stars, n)

    # Compute delta-R
    delta_records = []
    for (site, pathogen, source), grp in corr_df.groupby(
            ["site_name", "pathogen", "source"]):
        ra_row = grp[grp["mgs_normalization"] == "ra"]
        if ra_row.empty:
            continue
        r_ra = ra_row["spearman_r"].iloc[0]
        if np.isnan(r_ra):
            continue
        for norm in NORMS_DELTA:
            norm_row = grp[grp["mgs_normalization"] == norm]
            if norm_row.empty:
                continue
            r_norm = norm_row["spearman_r"].iloc[0]
            if np.isnan(r_norm):
                continue
            delta_records.append({
                "site_name": site, "pathogen": pathogen, "source": source,
                "normalization": norm, "delta_r": r_norm - r_ra,
            })
    delta_df = pd.DataFrame(delta_records)

    baseline = corr_df[corr_df["mgs_normalization"] == "ra"].copy()

    n_pathogens = len(PATHOGENS_ORDER)
    n_norms = len(NORMS_DELTA)
    rng = np.random.default_rng(42)

    # Pre-compute which sources are available per pathogen
    pathogen_sources = {}
    for pathogen in PATHOGENS_ORDER:
        avail = []
        for source_key, source_label in SOURCES:
            has_data = not delta_df[(delta_df["pathogen"] == pathogen) &
                                    (delta_df["source"] == source_key)].empty
            if has_data:
                avail.append((source_key, source_label))
        pathogen_sources[pathogen] = avail

    # Per-pathogen bottom cuts for panel A (baseline R), set to accommodate
    # the minimum observed R across A_total and A_Tobamovirus (both shown
    # side-by-side in panel a).
    _R_YMIN = {
        "SARS-CoV-2":    -1.0,
        "Influenza A":   0.0,
        "Influenza B":   +0.25,
        "Influenza (combined)": +0.15,
        "RSV":           +0.20,
        "HMPV":          -0.7,
        "Norovirus":     -0.80,
        "Rotavirus":     -0.9,
        "Enterovirus D68": +0.15,
    }
    _R_YMAX = 1.05  # fixed top for panel A
    _R_YLIM_BOT = -1.2  # fixed physical bottom for panel A

    # Per-pathogen bottom cuts for panel B (ΔR)
    _DR_YLIMS = {
        "SARS-CoV-2":    (-0.85, 1.2),
        "Influenza A":   (-0.35, 0.45),
        "Influenza B":   (-0.25, 0.35),
        "Influenza (combined)": (-0.25, 0.35),
        "RSV":           (-0.25, 0.35),
        "HMPV":          (-0.45, 0.45),
        "Norovirus":     (-0.45, 0.95),
        "Rotavirus":     (-0.50, 1.2),
        "Enterovirus D68": (-0.25, 0.30),
    }

    # Compute per-row height ratios based on data range + stat table space
    _gap = 0.20
    _row_h = 0.38
    _dr_ymax_fixed = 1.3
    h_ratios = []
    for pathogen in PATHOGENS_ORDER:
        dr_ymin, _ = _DR_YLIMS.get(pathogen, (-1.4, 1.3))
        spine_bot = min(dr_ymin, 0)
        data_range = _dr_ymax_fixed - spine_bot
        n_src = len(pathogen_sources[pathogen])
        stat_space = _gap + n_src * _row_h
        h_ratios.append(data_range + stat_space)

    n_gs_rows = n_pathogens

    fig = plt.figure(figsize=(22, 2.5 * n_pathogens))
    gs = gridspec.GridSpec(n_gs_rows, 2, figure=fig,
                           width_ratios=[1.1, n_norms - 1.5],
                           height_ratios=h_ratios,
                           wspace=0.22,
                           hspace=0.06,
                           left=0.10, right=0.98, top=0.90, bottom=0.02)

    left_axes = []
    right_axes = []

    box_w = 0.16

    # A_Tobamovirus correlations for the second column-group in panel a.
    tobamovirus_r = corr_df[corr_df["mgs_normalization"] == "tobamovirus"].copy()

    # Within panel a, x=0 holds A_total boxes+scatter, x=1 holds A_Tobamovirus.
    R_GROUPS = [
        (0.0, "$A_{total}$", baseline),
        (1.0, "$A_{Tobamovirus}$", tobamovirus_r),
    ]

    for path_idx, pathogen in enumerate(PATHOGENS_ORDER):
        r_ymin = _R_YMIN.get(pathogen, -0.65)

        # === LEFT PANEL (a): A_total and A_Tobamovirus side-by-side ===
        ax_left = fig.add_subplot(gs[path_idx, 0])
        left_axes.append(ax_left)

        for group_x, _group_label, r_df in R_GROUPS:
            path_r = r_df[r_df["pathogen"] == pathogen]
            for source_key, _src_label in SOURCES:
                source_data = path_r[path_r["source"] == source_key]
                vals = source_data["spearman_r"].dropna().values
                if len(vals) == 0:
                    continue
                offset = SOURCE_OFFSETS[source_key]
                color = SOURCE_COLORS[source_key]
                jitter = rng.uniform(-0.04, 0.04, size=len(vals))
                ax_left.scatter(group_x + offset + jitter, vals,
                                s=SCATTER_SIZE * 2.0, alpha=0.5,
                                color=color, edgecolors="none", zorder=4)
                bp = ax_left.boxplot(
                    [vals], positions=[group_x + offset], widths=box_w,
                    vert=True, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.5),
                    whiskerprops=dict(linewidth=0.8, color="#333"),
                    capprops=dict(linewidth=0.8, color="#333"),
                    boxprops=dict(linewidth=0))
                bp["boxes"][0].set_facecolor(color)
                bp["boxes"][0].set_alpha(0.35)
                bp["boxes"][0].set_zorder(5)
                for el in ["whiskers", "caps", "medians"]:
                    for item in bp[el]:
                        item.set_zorder(5)

        ax_left.axhline(0, color="black", linewidth=0.8, zorder=1)
        # Match ylim range so data-to-pixel is uniform with panel b.
        # The R-panel uses less bottom space (no stat table), so scale
        # the data to occupy more of the row height.
        r_total_range = h_ratios[path_idx] * 0.7
        r_ylim_bot = _R_YMAX - r_total_range
        ax_left.set_ylim(r_ylim_bot, _R_YMAX)
        all_r_ticks = [-1.0, -0.5, 0, 0.5, 1.0]
        visible_r_ticks = [t for t in all_r_ticks
                           if min(r_ymin, 0) <= t <= _R_YMAX]
        ax_left.set_yticks(visible_r_ticks)
        ax_left.set_xlim(-0.5, 1.5)
        ax_left.set_xticks([])
        ax_left.tick_params(axis="y", labelsize=FONT_SIZE_LARGE + 2)
        ax_left.spines["top"].set_visible(False)
        ax_left.spines["right"].set_visible(False)
        ax_left.spines["bottom"].set_visible(False)
        ax_left.spines["left"].set_bounds(min(r_ymin, 0), _R_YMAX)
        for tick_val in visible_r_ticks:
            ax_left.axhline(tick_val, alpha=0.35, linewidth=0.6,
                            color="#999999", zorder=0)

        spine_mid = (min(r_ymin, 0) + _R_YMAX) / 2
        spine_mid_ax = (spine_mid - r_ylim_bot) / (_R_YMAX - r_ylim_bot)
        ax_left.set_ylabel("")
        ax_left.text(-0.28, spine_mid_ax, "R", transform=ax_left.transAxes,
                     fontsize=FONT_SIZE_LARGE + 4, ha="center", va="center",
                     rotation=90)

        # Pathogen label
        display_name = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        ax_left.text(-0.38, 0.5, display_name, transform=ax_left.transAxes,
                     ha="right", va="center", fontsize=FONT_SIZE_LARGE + 4,
                     fontweight="bold", rotation=90)

        # === RIGHT PANEL (b): ΔR for each norm ===
        ax_right = fig.add_subplot(gs[path_idx, 1])
        right_axes.append(ax_right)

        path_delta = delta_df[delta_df["pathogen"] == pathogen]

        dr_ymin, _ = _DR_YLIMS.get(pathogen, (-1.4, 1.3))
        dr_ymax = _dr_ymax_fixed
        # ylim_bot set so total ylim range = h_ratio (uniform data-to-pixel)
        ylim_bot = dr_ymax - h_ratios[path_idx]

        # Shading only in the data region
        ax_right.axhspan(0, dr_ymax + 0.1, facecolor=COLOR_IMPROVED, zorder=0)
        ax_right.axhspan(dr_ymin, 0, facecolor=COLOR_DEGRADED, zorder=0)
        ax_right.axhline(0, color="black", linewidth=1.0, zorder=2)

        for i, norm in enumerate(NORMS_DELTA):
            for source_key, source_label in SOURCES:
                offset = SOURCE_OFFSETS[source_key]
                sub = path_delta[(path_delta["normalization"] == norm) &
                                 (path_delta["source"] == source_key)]
                vals = sub["delta_r"].values
                if len(vals) == 0:
                    continue
                color = SOURCE_COLORS[source_key]
                jitter = rng.uniform(-0.04, 0.04, size=len(vals))
                ax_right.scatter(i + offset + jitter, vals,
                                 s=SCATTER_SIZE * 2.0, alpha=0.5,
                                 color=color,
                                 edgecolors="none", zorder=4)
                bp = ax_right.boxplot([vals], positions=[i + offset], widths=box_w,
                                       vert=True, patch_artist=True, showfliers=False,
                                       medianprops=dict(color="black", linewidth=1.5),
                                       whiskerprops=dict(linewidth=0.8, color="#333"),
                                       capprops=dict(linewidth=0.8, color="#333"),
                                       boxprops=dict(linewidth=0))
                bp["boxes"][0].set_facecolor(color)
                bp["boxes"][0].set_alpha(0.35)
                bp["boxes"][0].set_zorder(5)
                for el in ["whiskers", "caps", "medians"]:
                    for item in bp[el]:
                        item.set_zorder(5)

        avail_sources = pathogen_sources[pathogen]
        n_src = len(avail_sources)

        # Fixed ylim for all rows — same physical scale
        ax_right.set_ylim(ylim_bot, dr_ymax)

        # Yticks: fixed set, only show those within [dr_ymin, dr_ymax]
        all_ticks = [-1.0, -0.5, 0, 0.5, 1.0]
        visible_ticks = [t for t in all_ticks if dr_ymin <= t <= dr_ymax]
        ax_right.set_yticks(visible_ticks)

        ax_right.set_xlim(-0.5, n_norms - 0.5)
        ax_right.set_xticks([])
        ax_right.tick_params(bottom=False, axis="y", labelsize=FONT_SIZE_LARGE + 2)
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["right"].set_visible(False)
        ax_right.spines["bottom"].set_visible(False)
        # Clip left spine to data range
        ax_right.spines["left"].set_bounds(dr_ymin, dr_ymax)
        # Grid only within data range
        for tick_val in visible_ticks:
            ax_right.axhline(tick_val, alpha=0.35, linewidth=0.6, color="#999999", zorder=0)

        # Y label centered on visible spine range
        dr_spine_mid = (dr_ymin + dr_ymax) / 2
        dr_spine_mid_ax = (dr_spine_mid - ylim_bot) / (dr_ymax - ylim_bot)
        ax_right.set_ylabel("")
        ax_right.text(-0.04, dr_spine_mid_ax, "ΔR", transform=ax_right.transAxes,
                      fontsize=FONT_SIZE_LARGE + 4, ha="center", va="center", rotation=90)

        # === STAT TEXT: median ΔR + stars below the clipped spine ===
        _short_labels = {"pcr": "Med. ΔR PCR", "epic": "Med. ΔR Epic", "nhsn": "Med. ΔR NHSN"}
        _stat_fs = FONT_SIZE_LARGE + 2  # match tick label size
        gap = 0.20  # fixed gap in data units below spine bottom
        stat_y_top = dr_ymin - gap
        row_h = 0.38  # fixed row height in data units

        # Source labels on left y-axis area
        for s_idx, (source_key, source_label) in enumerate(avail_sources):
            y_pos = stat_y_top - (s_idx + 0.5) * row_h
            ax_right.text(-0.5, y_pos, _short_labels[source_key],
                          ha="right", va="center", fontsize=_stat_fs,
                          color=SOURCE_COLORS[source_key], clip_on=False)

        # Pre-compute best norm per source for bolding (highest median ΔR
        # from the canonical summary table)
        best_norm_per_source = {}
        for source_key, _ in avail_sources:
            best_med = -np.inf
            best_i = None
            for i, norm in enumerate(NORMS_DELTA):
                entry = stat_lookup.get((pathogen, source_key, norm))
                if entry is None:
                    continue
                med_dr, _stars, _n = entry
                if pd.isna(med_dr):
                    continue
                if med_dr > best_med:
                    best_med = med_dr
                    best_i = i
            best_norm_per_source[source_key] = best_i

        for i, norm in enumerate(NORMS_DELTA):
            for s_idx, (source_key, _source_label) in enumerate(avail_sources):
                entry = stat_lookup.get((pathogen, source_key, norm))
                if entry is None:
                    continue
                med_dr, stars, n = entry
                if pd.isna(med_dr):
                    continue
                is_best = (best_norm_per_source.get(source_key) == i)
                y_pos = stat_y_top - (s_idx + 0.5) * row_h
                value_part = f"{med_dr:+.2f}{stars}"
                fw = "bold" if is_best else "normal"
                ax_right.text(i - 0.22, y_pos, value_part,
                              ha="left", va="center", fontsize=_stat_fs,
                              fontweight=fw,
                              color="black", zorder=10)
                if n is not None:
                    ax_right.text(i + 0.30, y_pos, f"({n})",
                                  ha="left", va="center", fontsize=_stat_fs,
                                  fontweight="normal",
                                  color="black", zorder=10)


    # Norm labels above top-right panel (panel b)
    ax_top_right = right_axes[0]
    trans = mtransforms.blended_transform_factory(ax_top_right.transData, ax_top_right.transAxes)
    for i, norm in enumerate(NORMS_DELTA):
        ax_top_right.text(i, 1.06, NORM_LABELS[norm],
                          ha="center", va="bottom",
                          fontsize=FONT_SIZE_LARGE + 6,
                          transform=trans, clip_on=False)

    # Column headers above panel a (A_total at x=0, A_Tobamovirus at x=1)
    ax_top_left = left_axes[0]
    trans_left = mtransforms.blended_transform_factory(
        ax_top_left.transData, ax_top_left.transAxes)
    ax_top_left.text(0.0, 1.06, "$A_{total}$",
                     ha="center", va="bottom",
                     fontsize=FONT_SIZE_LARGE + 6,
                     transform=trans_left, clip_on=False)
    ax_top_left.text(1.0, 1.06, "$A_{Tobamovirus}$",
                     ha="center", va="bottom",
                     fontsize=FONT_SIZE_LARGE + 6,
                     transform=trans_left, clip_on=False)

    # Panel labels (a / b)
    ax_top_left.text(-0.35, 1.18, "a", transform=ax_top_left.transAxes,
                     fontsize=FONT_SIZE_LARGE + 12, fontweight="bold",
                     ha="left", va="bottom", clip_on=False)
    ax_top_right.text(-0.03, 1.18, "b", transform=ax_top_right.transAxes,
                      fontsize=FONT_SIZE_LARGE + 12, fontweight="bold",
                      ha="left", va="bottom", clip_on=False)

    # Legend
    # Two separate legends: sources top-left, shading top-right
    source_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SOURCE_COLORS["pcr"],
               markersize=9, linestyle="None", label="Wastewater PCR"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SOURCE_COLORS["epic"],
               markersize=9, linestyle="None", label="Epic Cosmos clinical encounters"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=SOURCE_COLORS["nhsn"],
               markersize=9, linestyle="None", label="NHSN hospital admissions"),
    ]
    shading_handles = [
        Patch(facecolor=COLOR_IMPROVED, edgecolor="none",
              label="Normalization improves"),
        Patch(facecolor=COLOR_DEGRADED, edgecolor="none",
              label="Normalization degrades"),
    ]
    fig.legend(handles=source_handles + shading_handles, loc="upper right",
               bbox_to_anchor=(0.98, 1.00), ncol=2,
               fontsize=FONT_SIZE_LARGE + 2, frameon=False)

    if save_path:
        save_figure(fig, save_path)

    return fig


def generate_correlation_table():
    """Unified markdown table with all sources as major columns.

    Reads ``tables/normalization_summary_stats.tsv`` so Wilcoxon p-values,
    BH-FDR adjustment, and significance stars match the figures.
    """
    from IPython.display import Markdown, display
    from data_loaders import load_summary_stats

    summ = load_summary_stats()

    table_norm_labels = {
        "ra": "A_total", "rrna": "A_non-rRNA", "pmmov": "A_PMMoV",
        "tobrfv": "A_ToBRFV", "tobamovirus": "A_Tobamovirus",
        "human": "A_human",
        "crassvirales": "A_Crassvirales", "sabc": "A_SABC",
    }

    def _bold_if_best(val_str, val_num, best_val):
        if val_num is not None and best_val is not None and abs(val_num - best_val) < 1e-6:
            return f"**{val_str}**"
        return val_str

    # Reshape the summary table into the ((pathogen, source, norm) -> dict)
    # structure the renderer expects.
    stats = {}
    for _, row in summ.iterrows():
        key = (row["pathogen"], row["source"], row["normalization"])
        s = {
            "mean_r": row["normalized_mean_r"],
            "med_r": row["normalized_median_r"],
            "n": int(row["n_sites"]),
            "improved": None, "mean_dr": None, "median_dr": None,
            "stars": row["stars"] if isinstance(row.get("stars"), str) else "",
        }
        if row["normalization"] != "ra":
            n_imp = row["n_improved"]
            n_cmp = row["n_sites"]
            if pd.notna(n_imp):
                s["improved"] = f"{int(n_imp)}/{int(n_cmp)}"
            s["mean_dr"] = row["mean_delta_r"]
            s["median_dr"] = row["median_delta_r"]
        stats[key] = s

    best = {}
    for pathogen in PATHOGENS_ORDER:
        for source_key, _ in SOURCES:
            mean_rs, med_rs, mean_drs = [], [], []
            for norm in NORM_ORDER:
                s = stats.get((pathogen, source_key, norm))
                if s is None:
                    continue
                mean_rs.append(s["mean_r"])
                med_rs.append(s["med_r"])
                if s["mean_dr"] is not None:
                    mean_drs.append(s["mean_dr"])
            best[(pathogen, source_key)] = {
                "mean_r": max(mean_rs) if mean_rs else None,
                "med_r": max(med_rs) if med_rs else None,
                "mean_dr": max(mean_drs) if mean_drs else None,
            }

    source_keys = [sk for sk, _ in SOURCES]
    source_labels = [sl for _, sl in SOURCES]

    header_parts = ["Pathogen", "Normalization"]
    align_parts = [":--", ":--"]
    for sl in source_labels:
        header_parts.extend([f"{sl} Mean R", f"{sl} Med R", f"{sl} Improved", f"{sl} Med ΔR", f"{sl} Mean ΔR"])
        align_parts.extend(["--:", "--:", ":--:", "--:", "--:"])

    lines = []
    lines.append("| " + " | ".join(header_parts) + " |")
    lines.append("| " + " | ".join(align_parts) + " |")

    for pathogen in PATHOGENS_ORDER:
        display_pathogen = PATHOGEN_DISPLAY.get(pathogen, pathogen)
        first_norm = True
        for norm in NORM_ORDER:
            has_any = any(stats.get((pathogen, sk, norm)) for sk in source_keys)
            if not has_any:
                continue
            pathogen_cell = f"**{display_pathogen}**" if first_norm else ""
            first_norm = False
            cells = [pathogen_cell, table_norm_labels[norm]]
            for sk in source_keys:
                s = stats.get((pathogen, sk, norm))
                b = best.get((pathogen, sk), {})
                if s is None:
                    cells.extend(["—", "—", "—", "—", "—"])
                elif norm == "ra":
                    mr = _bold_if_best(f"{s['mean_r']:.2f}", s["mean_r"], b.get("mean_r"))
                    mdr = _bold_if_best(f"{s['med_r']:.2f}", s["med_r"], b.get("med_r"))
                    cells.extend([mr, mdr, "—", "—", "—"])
                else:
                    mr = _bold_if_best(f"{s['mean_r']:.2f}", s["mean_r"], b.get("mean_r"))
                    mdr = _bold_if_best(f"{s['med_r']:.2f}", s["med_r"], b.get("med_r"))
                    imp = s["improved"] if s["improved"] else "—"
                    # Median ΔR (primary, with stars)
                    if s.get("median_dr") is not None:
                        med_dr_str = f"{s['median_dr']:+.02f}"
                        if s["stars"]:
                            med_dr_str = f"{med_dr_str} {s['stars']}"
                    else:
                        med_dr_str = "—"
                    # Mean ΔR (secondary)
                    if s["mean_dr"] is not None:
                        mean_dr_str = f"{s['mean_dr']:+.02f}"
                        mean_dr_str = _bold_if_best(mean_dr_str, s["mean_dr"], b.get("mean_dr"))
                    else:
                        mean_dr_str = "—"
                    cells.extend([mr, mdr, imp, med_dr_str, mean_dr_str])
            lines.append("| " + " | ".join(cells) + " |")

    display(Markdown("\n".join(lines)))


def run():
    fig = plot_baseline_and_delta_r(
        save_path=str(FIGURES_DIR / "baseline_and_delta_r.png"))
    return {"baseline_and_delta_r": fig}


if __name__ == "__main__":
    run()
