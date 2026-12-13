#!/usr/bin/env python
"""
Multi-panel figure: normalization marker composition and properties.

Row 1: (a) Taxonomic composition bars, (b) Marker abundance — per-site medians,
       (c) Pairwise correlation matrix.
Row 2 (narrow band): (d) rRNA fraction time series, (e) Tobamovirus fraction
       time series, (f) Crassvirales fraction time series.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from smoothing import MGS_KERNEL
from data_loaders import (
    load_kraken_summary, load_sample_metadata, load_virus_host_summary,
)

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"
_DATA_DIR = Path(__file__).parent.parent / "data"

# Font hierarchy
_F_PANEL = 48
_F_TITLE = 38
_F_LABEL = 38
_F_TICK = 36
_F_LEGEND = 36

# Colors
TAXONOMIC_COLORS = {
    "ribosomal": "#8ed3c7", "bacteria": "#fb8072", "archaea": "#bfbadb",
    "eukaryota": "#81b1d3", "virus": "#fdb462", "unclassified": "#ffffb4",
}
VIRUS_HOST_COLORS = {
    "vertebrate": "#d95f02", "invertebrate": "#7570b3", "plant": "#66a61e",
    "bacteria_phage": "#1b9e77", "fungi": "#e7298a", "ambiguous": "#999999",
}
PLANT_VIRUS_COLORS = {"Tobamovirus": "#66a61e", "Other plant": "#b5cc8e"}
TOBAMO_SPECIES_COLORS = {
    "ToBRFV": "#E07B54", "PMMoV": "#5B8DB8", "CGMMV": "#2ECC71",
    "TMGMV": "#9B59B6", "TMV": "#F39C12", "Other": "#CCCCCC",
}
MARKER_COLORS = {
    "rrna_fraction": "#8ed3c7", "pmmov_fraction": "#5B8DB8",
    "tobrfv_fraction": "#E07B54", "tobamovirus_fraction": "#D4A03C",
    "human_nonrrna_fraction": "#C75DAB",
    "crassvirales_fraction": "#2ECC71", "sabc_fraction": "#E74C3C",
}

MARKER_ROWS = [
    ("rrna_fraction", "rRNA fraction", False),
    ("pmmov_fraction", "PMMoV fraction", True),
    ("tobrfv_fraction", "ToBRFV fraction", True),
    ("tobamovirus_fraction", "Tobamovirus fraction", True),
    ("human_nonrrna_fraction", "Human fraction", True),
    ("crassvirales_fraction", "Crassvirales fraction", True),
    ("sabc_fraction", "SABC fraction", True),
]

_GRID_KW = dict(alpha=0.5, linewidth=0.8, color="#999999", zorder=0)


def _lighten_color(color, amount=0.3):
    """Lighten a color by blending with white."""
    import colorsys
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _prepare_data():
    kr = load_kraken_summary()
    df = kr.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["nonrrna_fraction"] = 1 - df["rrna_fraction"]
    sabc_cols = ["f_prausnitzii_nonrrna_counts", "r_intestinalis_nonrrna_counts",
                 "p_dorei_nonrrna_counts", "p_vulgatus_nonrrna_counts"]
    if all(c in df.columns for c in sabc_cols):
        sabc_sum = df[sabc_cols].fillna(0).sum(axis=1)
        df["sabc_fraction"] = np.where(
            df["n_reads_profiled"] > 0, sabc_sum / df["n_reads_profiled"], np.nan)
    return df


def _get_site_lab_pairs(df):
    """Return [(site, None, site)]: one 3-tuple per site; the lab field is
    always None."""
    sites = get_sorted_sites(df["site_name"].unique())
    return [(s, None, s) for s in sites]


# ============================================================================
# Panel A: Composition bars
# ============================================================================

def _plot_panel_a(gs, fig, df):
    gs_a = gs.subgridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=1.2)
    weights = df["total_read_pairs"].values
    bar_w = 0.75
    _spine_lw = 1.2  # consistent spine/connection line width

    # Bar 1: All reads
    ax1 = fig.add_subplot(gs_a[0])
    tax_cats = ["virus", "eukaryota", "bacteria", "archaea", "unclassified", "ribosomal"]
    tax_fracs = {}
    for cat in tax_cats:
        col = "rrna_fraction" if cat == "ribosomal" else f"{'virus' if cat == 'virus' else cat}_fraction"
        tax_fracs[cat] = np.average(df[col].fillna(0).values, weights=weights) if col in df.columns else 0
    bottom = 0
    for cat in tax_cats:
        ax1.bar(0, tax_fracs[cat], bottom=bottom, width=bar_w,
                color=TAXONOMIC_COLORS[cat], edgecolor="white", linewidth=0.5)
        bottom += tax_fracs[cat]
    ax1.set_ylim(0, 1); ax1.set_xlim(-0.5, 0.5); ax1.set_xticks([])
    ax1.set_ylabel("Fraction", fontsize=_F_LABEL, labelpad=12)
    ax1.set_title("All reads", fontsize=_F_TITLE, pad=26)
    ax1.tick_params(axis="y", labelsize=_F_TICK)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["bottom"].set_visible(False)
    ax1.legend([plt.Rectangle((0,0),1,1, fc=TAXONOMIC_COLORS[c]) for c in reversed(tax_cats)],
               [c.capitalize() for c in reversed(tax_cats)],
               loc="upper center", fontsize=_F_LEGEND - 4, frameon=False,
               bbox_to_anchor=(0.4, -0.03), handlelength=1.0)

    # Bar 2: Viral host — plant at bottom, vert/invert under bacteria
    ax2 = fig.add_subplot(gs_a[1])
    try:
        vhs = load_virus_host_summary()
        vhs = vhs.merge(df[["sample_id", "total_read_pairs"]].drop_duplicates(), on="sample_id", how="inner")
        w = vhs["total_read_pairs"].values
        tv = np.sum(vhs["n_reads_virus_total"].values.astype(float) * w) / np.sum(w)
        major = ["vertebrate", "invertebrate", "plant", "bacteria_phage", "fungi"]
        host_fracs = {}; acc = 0
        for cat in major:
            col = f"n_reads_{cat}"
            if col in vhs.columns:
                host_fracs[cat] = np.sum(vhs[col].values.astype(float) * w) / np.sum(w) / tv if tv > 0 else 0
                acc += host_fracs[cat]
        host_fracs["ambiguous"] = max(0, 1 - acc)
    except FileNotFoundError:
        host_fracs = {"plant": 0.5, "ambiguous": 0.5}
    host_order = ["plant", "invertebrate", "vertebrate", "fungi", "bacteria_phage", "ambiguous"]
    bottom = 0
    host_bottoms = {}
    for cat in host_order:
        h = host_fracs.get(cat, 0)
        host_bottoms[cat] = bottom
        if h > 0.001:
            ax2.bar(0, h, bottom=bottom, width=bar_w,
                    color=VIRUS_HOST_COLORS.get(cat, "#999"), edgecolor="white", linewidth=0.5)
            bottom += h
    ax2.set_ylim(0, 1); ax2.set_xlim(-0.5, 0.5); ax2.set_xticks([])
    ax2.set_title("Viral reads\nby host", fontsize=_F_TITLE, pad=26)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False); ax2.spines["bottom"].set_visible(False)
    ax2.set_yticklabels([]); ax2.tick_params(left=False)
    host_h = [plt.Rectangle((0,0),1,1, fc=VIRUS_HOST_COLORS.get(c,"#999"))
              for c in reversed(host_order) if host_fracs.get(c,0) > 0.001]
    _host_label_map = {
        "vertebrate": "Vertebrate", "invertebrate": "Invertebrate",
        "plant": "Plant", "fungi": "Fungi",
        "bacteria_phage": "Bacteria", "ambiguous": "Ambiguous",
    }
    host_l = [_host_label_map.get(c, c.capitalize())
              for c in reversed(host_order) if host_fracs.get(c,0) > 0.001]
    ax2.legend(host_h, host_l, loc="upper center", fontsize=_F_LEGEND - 4, frameon=False,
               bbox_to_anchor=(0.5, -0.03), handlelength=1.0)

    # Bar 3: Plant viruses
    ax3 = fig.add_subplot(gs_a[2])
    tobamo_t = np.average(df["tobamovirus_fraction"].fillna(0).values, weights=weights)
    virus_t = np.average(df["virus_fraction"].fillna(0).values, weights=weights)
    plant_f = host_fracs.get("plant", 0)
    plant_reads = plant_f * virus_t
    tobamo_of_plant = min(tobamo_t / plant_reads, 1.0) if plant_reads > 0 else 0
    ax3.bar(0, tobamo_of_plant, bottom=0, width=bar_w,
            color=PLANT_VIRUS_COLORS["Tobamovirus"], edgecolor="white", linewidth=0.5)
    ax3.bar(0, 1 - tobamo_of_plant, bottom=tobamo_of_plant, width=bar_w,
            color=PLANT_VIRUS_COLORS["Other plant"], edgecolor="white", linewidth=0.5)
    ax3.set_ylim(0, 1); ax3.set_xlim(-0.5, 0.5); ax3.set_xticks([])
    ax3.set_title("Plant\nviruses", fontsize=_F_TITLE, pad=26)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False); ax3.spines["bottom"].set_visible(False)
    ax3.set_yticklabels([]); ax3.tick_params(left=False)
    ax3.legend([plt.Rectangle((0,0),1,1, fc=PLANT_VIRUS_COLORS[c]) for c in ["Tobamovirus","Other plant"]],
               ["Tobamovirus","Other"], loc="upper center", fontsize=_F_LEGEND - 4,
               frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=1.0)

    # Bar 4: Tobamovirus species
    ax4 = fig.add_subplot(gs_a[3])
    try:
        tobamo = pd.read_csv(_DATA_DIR / "tobamovirus_species.tsv", sep="\t")
        sp_totals = tobamo.groupby("species_name")["clade_reads"].sum().sort_values(ascending=False)
        top_sp = ["ToBRFV", "CGMMV", "PMMoV", "TMGMV", "TMV"]
        gt = sp_totals.sum()
        bottom = 0
        for sp in top_sp:
            f = sp_totals.get(sp, 0) / gt if gt > 0 else 0
            ax4.bar(0, f, bottom=bottom, width=bar_w,
                    color=TOBAMO_SPECIES_COLORS.get(sp, "#CCC"), edgecolor="white", linewidth=0.5)
            bottom += f
        ax4.bar(0, 1 - bottom, bottom=bottom, width=bar_w,
                color=TOBAMO_SPECIES_COLORS["Other"], edgecolor="white", linewidth=0.5)
    except FileNotFoundError:
        pass
    ax4.set_ylim(0, 1); ax4.set_xlim(-0.5, 0.5); ax4.set_xticks([])
    ax4.set_title("Tobamovirus\nspecies", fontsize=_F_TITLE, pad=26)
    ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)
    ax4.spines["left"].set_visible(False); ax4.spines["bottom"].set_visible(False)
    ax4.set_yticklabels([]); ax4.tick_params(left=False)
    ax4.legend([plt.Rectangle((0,0),1,1, fc=TOBAMO_SPECIES_COLORS[s]) for s in top_sp + ["Other"]],
               top_sp + ["Other"], loc="upper center", fontsize=_F_LEGEND - 4,
               frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=1.0)

    # Single x spine across all 4 bars
    fig.canvas.draw()
    p1 = ax1.get_position()
    p4 = ax4.get_position()
    fig.add_artist(plt.Line2D(
        [p1.x0, p4.x1], [p1.y0, p1.y0],
        transform=fig.transFigure, color="black", linewidth=_spine_lw, clip_on=False))

    # Connection lines — match spine style (solid black, same linewidth)
    # Use Line2D in figure coords instead of ConnectionPatch (which has
    # a matplotlib bug in get_tightbbox causing savefig failures).
    virus_bot = 0  # virus is first in stacking order
    virus_top = tax_fracs["virus"]
    plant_bot = host_bottoms["plant"]
    plant_top = plant_bot + host_fracs.get("plant", 0)
    for ax_f, ax_t, yb, yt in [
        (ax1, ax2, virus_bot, virus_top),
        (ax2, ax3, plant_bot, plant_top),
        (ax3, ax4, 0, tobamo_of_plant),
    ]:
        for yf, yt2 in [(yb, 0), (yt, 1)]:
            # Convert data coords to figure coords
            pt_a = ax_f.transData.transform((bar_w/2, yf))
            pt_b = ax_t.transData.transform((-bar_w/2, yt2))
            pt_a_fig = fig.transFigure.inverted().transform(pt_a)
            pt_b_fig = fig.transFigure.inverted().transform(pt_b)
            fig.add_artist(plt.Line2D(
                [pt_a_fig[0], pt_b_fig[0]], [pt_a_fig[1], pt_b_fig[1]],
                transform=fig.transFigure, color="black",
                linewidth=_spine_lw, linestyle="-", clip_on=False))

    return [ax1, ax2, ax3, ax4]


# ============================================================================
# Panel D: Marker abundance overview (all samples pooled)
# ============================================================================

def _plot_panel_d(gs, fig, df):
    """Scatter + boxplot of all marker fractions across all samples."""
    ax = fig.add_subplot(gs)
    rng = np.random.default_rng(42)
    n = len(MARKER_ROWS)

    for i, (col, label, log_scale) in enumerate(MARKER_ROWS):
        vals = df[col].dropna().values
        if log_scale:
            vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        color = MARKER_COLORS.get(col, "#888")
        jitter = rng.uniform(-0.3, 0.3, size=len(vals))
        ax.scatter(i + jitter, vals, s=8, alpha=0.3, color=color,
                   edgecolors="none", zorder=2)
        bp = ax.boxplot([vals], positions=[i], widths=0.6, vert=True,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", linewidth=1.2),
                        whiskerprops=dict(linewidth=0.8, color="#333"),
                        capprops=dict(linewidth=0.8, color="#333"),
                        boxprops=dict(linewidth=0.8, edgecolor="#333"))
        bp["boxes"][0].set_facecolor(color)
        bp["boxes"][0].set_alpha(0.3)
        # Box border sits above the jittered scatter (zorder=2) — use a
        # higher zorder than the whiskers/caps so the box edge draws cleanly.
        bp["boxes"][0].set_zorder(5)
        for el in ["whiskers", "caps", "medians"]:
            for item in bp[el]:
                item.set_zorder(4)

    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1)
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels([label.replace(" fraction", "") for _, label, _ in MARKER_ROWS],
                        fontsize=_F_TICK - 4, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=_F_TICK)
    ax.set_ylabel("Fraction of total reads", fontsize=_F_LABEL)
    ax.set_title("Marker abundance\n(all samples)", fontsize=_F_TITLE, pad=14)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(**_GRID_KW); ax.set_axisbelow(True)


# ============================================================================
# Panel C: Per-site median marker abundance (one point per site)
# ============================================================================

def _plot_panel_c_sitemedian(gs, fig, df):
    """Scatter of per-site median marker fractions, with a horizontal median bar.

    Each point is one site (median over that site's samples). Highlighted
    sites use their site colors (matching the time-series panels); other
    sites are shown in light grey for context.
    """
    ax = fig.add_subplot(gs)
    rng = np.random.default_rng(42)
    n = len(MARKER_ROWS)

    highlight_entries = list(iter_highlight_entries())
    hl_sites = {s for s, _, _ in highlight_entries}

    for i, (col, label, log_scale) in enumerate(MARKER_ROWS):
        site_meds = {}
        for site, sdf in df.groupby("site_name"):
            vals = sdf[col].dropna()
            if log_scale:
                vals = vals[vals > 0]
            if len(vals) >= 3:
                site_meds[site] = float(vals.median())
        if not site_meds:
            continue

        sites = list(site_meds.keys())
        meds = np.array([site_meds[s] for s in sites], dtype=float)
        jitter = rng.uniform(-0.3, 0.3, size=len(sites))

        # Background: non-highlight sites in grey
        bg_idx = [k for k, s in enumerate(sites) if s not in hl_sites]
        if bg_idx:
            ax.scatter(i + jitter[bg_idx], meds[bg_idx],
                       s=80, alpha=0.55, color="#BBBBBB",
                       edgecolors="none", zorder=2)

        # Foreground: highlighted sites in their site colors
        fg_idx = [k for k, s in enumerate(sites) if s in hl_sites]
        for k in fg_idx:
            ax.scatter(i + jitter[k], meds[k],
                       s=120, alpha=0.9, color=get_site_color(sites[k]),
                       edgecolors="white", linewidths=1.0, zorder=3)

        # Horizontal bar at the across-site median of medians
        med_of_meds = float(np.median(meds))
        ax.hlines(med_of_meds, i - 0.35, i + 0.35,
                  colors="black", linewidth=2.0, zorder=4)

    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1)
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels([label.replace(" fraction", "") for _, label, _ in MARKER_ROWS],
                        fontsize=_F_TICK - 4, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=_F_TICK)
    ax.set_ylabel("Per-site median fraction", fontsize=_F_LABEL)
    ax.set_title("Marker abundance", fontsize=_F_TITLE, pad=14)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(**_GRID_KW); ax.set_axisbelow(True)


# ============================================================================
# Panels D / E: Single-marker time-series panels
# ============================================================================

DISPLAY_SKIP = {"Boston DITP North, MA": 1, "Boston DITP South, MA": 1}


def _display_clip(sdf, site):
    n_skip = DISPLAY_SKIP.get(site, 0)
    if n_skip == 0:
        return sdf
    dates = sdf["date"].sort_values().unique()
    if len(dates) <= n_skip:
        return sdf.iloc[0:0]
    return sdf[~sdf["date"].isin(dates[:n_skip])]


def _plot_panel_timeseries(gs, fig, df, col, label, log_scale,
                           show_legend=False):
    """Single-marker time series: highlight sites in color, others in grey."""
    ax = fig.add_subplot(gs)
    sites = get_sorted_sites(df["site_name"].unique())
    highlight_entries = list(iter_highlight_entries())
    hl_sites = {s for s, _, _ in highlight_entries}
    hl_label = {s: lbl for s, _, lbl in highlight_entries}
    buffer = pd.Timedelta(days=7)
    date_min = df["date"].min() - buffer
    date_max = df["date"].max() + buffer

    # Background sites
    for site in sites:
        if site in hl_sites:
            continue
        sdf = df[df["site_name"] == site].sort_values("date")
        if len(sdf) >= 2:
            smoothed = calculate_mmwr_smoothed_trend(sdf, "date", col,
                                                     kernel=MGS_KERNEL)
            sdf_disp = _display_clip(sdf, site)
            if not smoothed.empty and not sdf_disp.empty:
                disp_min = pd.to_datetime(sdf_disp["date"].min())
                sm = smoothed[pd.to_datetime(smoothed["date"]) >= disp_min]
                if not sm.empty:
                    ax.plot(sm["date"], sm["smoothed_values"],
                            color="#CCCCCC", linewidth=LINE_WIDTH * 1.5,
                            alpha=0.5, zorder=1)

    # Highlighted sites
    for site in sites:
        if site not in hl_sites:
            continue
        sdf = df[df["site_name"] == site].sort_values("date")
        if sdf.empty:
            continue
        c = get_site_color(site)
        sdf_disp = _display_clip(sdf, site)
        ax.scatter(sdf_disp["date"], sdf_disp[col],
                   color=c, s=SCATTER_SIZE_SMALL * 4, alpha=0.3,
                   zorder=2, edgecolors="none")
        if len(sdf) >= 2:
            smoothed = calculate_mmwr_smoothed_trend(sdf, "date", col,
                                                     kernel=MGS_KERNEL)
            if not smoothed.empty and not sdf_disp.empty:
                disp_min = pd.to_datetime(sdf_disp["date"].min())
                sm = smoothed[pd.to_datetime(smoothed["date"]) >= disp_min]
                if not sm.empty:
                    ax.plot(sm["date"], sm["smoothed_values"],
                            color=c, linewidth=LINE_WIDTH * 2.0,
                            alpha=LINE_ALPHA, label=hl_label[site], zorder=3)

    ax.set_xlim(date_min, date_max)
    ax.tick_params(axis="both", labelsize=_F_TICK)
    ax.grid(True, **_GRID_KW); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(5e-8, 2)
        ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    else:
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel(label, fontsize=_F_LABEL, labelpad=10)
    format_date_axis(ax, date_range_days=731)
    # format_date_axis sets fontsize=FONT_SIZE_BASE; override to match panel ticks
    plt.setp(ax.xaxis.get_majorticklabels(), fontsize=_F_TICK)

    if show_legend:
        h, l = ax.get_legend_handles_labels()
        other = Line2D([0], [0], color="#CCCCCC",
                       linewidth=LINE_WIDTH * 1.5, alpha=0.5)
        if h:
            # Anchor in figure coords so date labels above don't push the
            # legend off-axis when row 2 is short.
            # Center legend under panel b (row 1 col 2 ≈ x 0.50–0.71), placed
            # in the inter-row gap directly above panel e's top spine.
            ax.legend(list(h) + [other], list(l) + ["Other sites"],
                      loc="lower center", fontsize=_F_LEGEND - 4,
                      frameon=False, ncol=3,
                      handlelength=1.2, columnspacing=1.2,
                      handletextpad=0.4,
                      bbox_to_anchor=(0.70, 0.40),
                      bbox_transform=fig.transFigure)
    return ax


# ============================================================================
# Panel F: Pairwise correlation matrix
# ============================================================================

def _within_site_corr(df, ci, cj, min_samples_per_site=3):
    """Pooled within-site Pearson R for two log10 marker fractions.

    Per-site mean is subtracted from log10(marker) before pooling, so the
    correlation reflects within-site (sample-to-sample) co-variation rather
    than between-site differences in marker abundance. Sites with fewer than
    ``min_samples_per_site`` samples are dropped (their residuals would be
    near zero and add no signal).
    """
    from scipy.stats import pearsonr
    valid = df[["site_name", ci, cj]].dropna()
    valid = valid[(valid[ci] > 0) & (valid[cj] > 0)].copy()
    if valid.empty:
        return np.nan, 0
    valid["x"] = np.log10(valid[ci])
    valid["y"] = np.log10(valid[cj])
    site_counts = valid["site_name"].value_counts()
    keep_sites = site_counts[site_counts >= min_samples_per_site].index
    valid = valid[valid["site_name"].isin(keep_sites)]
    if len(valid) <= 10:
        return np.nan, len(valid)
    valid["x_resid"] = valid["x"] - valid.groupby("site_name")["x"].transform("mean")
    valid["y_resid"] = valid["y"] - valid.groupby("site_name")["y"].transform("mean")
    r, _ = pearsonr(valid["x_resid"], valid["y_resid"])
    return float(r), len(valid)


def _plot_panel_e(gs, fig, df):
    """Pooled within-site Pearson R between log10 marker fractions.

    Per-site means are removed first so the correlation reflects within-site
    (sample-to-sample) co-variation — the variance that normalization can
    actually remove — rather than between-site marker abundance differences.
    """
    ax = fig.add_subplot(gs)
    markers = [("nonrrna_fraction", "Non-rRNA fraction")] + \
              [(col, label) for col, label, _ in MARKER_ROWS if col != "rrna_fraction"]
    n = len(markers)

    corr = np.full((n, n), np.nan)
    for i in range(n):
        corr[i, i] = 1.0
        for j in range(i + 1, n):
            r, _n = _within_site_corr(df, markers[i][0], markers[j][0])
            if not np.isnan(r):
                corr[i, j] = r
                corr[j, i] = r

    # Three-stop cream → teal → dark teal gradient with a tight vmin so the
    # full data range maps across the colormap, maximizing visible variation.
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "corr", [(0.0, "#fff5e8"), (0.5, "#7cb39d"), (1.0, "#1d4d4a")])

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    masked = np.where(mask, np.nan, corr)
    im = ax.imshow(masked, cmap=cmap, vmin=0.35, vmax=1.0, aspect="auto")

    for i in range(n):
        for j in range(n):
            if mask[i, j]:
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                             facecolor="white", edgecolor="white", zorder=2))
            elif not np.isnan(corr[i, j]):
                c = "white" if corr[i, j] > 0.75 else "black"
                ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                        fontsize=_F_TICK - 12, color=c)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    labels = [m[1].replace(" fraction", "") for m in markers]
    ax.set_xticklabels(labels, fontsize=_F_TICK - 4, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=_F_TICK - 4)
    ax.set_title("Pairwise within-site correlation\n(Pearson $R$)",
                  fontsize=_F_TITLE, pad=20)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


# ============================================================================
# Main
# ============================================================================

def plot_marker_overview(save_path=None):
    df = _prepare_data()

    fig = plt.figure(figsize=(34, 18))

    # Two rows × three columns. Row 2 is a thin horizontal band — narrower
    # (shorter) than row 1, with a clear vertical gap between rows and
    # bottom margin reserved for the legend below the date axis labels.
    row1_y1 = 0.95
    row1_y0_a = 0.68    # panel a (composition + legends) — narrower top row
    row1_y0_bc = 0.62   # panels b and c — slightly taller axes than a
    row2_y1 = 0.38      # row 2 sits with a clear gap below row 1
    row2_y0 = 0.18      # leaves room for date tick labels + legend

    # Row 1 columns: panel a is wider; b and c are narrower. Rows do not need
    # to share column boundaries.
    r1_a = (0.05, 0.41)
    r1_b = (0.50, 0.71)
    r1_c = (0.79, 0.98)

    # Row 2 columns: three equal-width time series.
    r2_d = (0.05, 0.31)
    r2_e = (0.39, 0.65)
    r2_f = (0.72, 0.98)

    # Panel a: composition bars
    gs_a = fig.add_gridspec(1, 1, left=r1_a[0], right=r1_a[1],
                             top=row1_y1, bottom=row1_y0_a)
    axes_a = _plot_panel_a(gs_a[0], fig, df)

    # Panel b: per-site median marker scatter
    gs_b = fig.add_gridspec(1, 1, left=r1_b[0], right=r1_b[1],
                             top=row1_y1, bottom=row1_y0_bc)
    _plot_panel_c_sitemedian(gs_b[0], fig, df)

    # Panel c: correlation matrix
    gs_c = fig.add_gridspec(1, 1, left=r1_c[0], right=r1_c[1],
                             top=row1_y1, bottom=row1_y0_bc)
    _plot_panel_e(gs_c[0], fig, df)

    # Panel d: rRNA fraction time series
    gs_d = fig.add_gridspec(1, 1, left=r2_d[0], right=r2_d[1],
                             top=row2_y1, bottom=row2_y0)
    ax_d = _plot_panel_timeseries(gs_d[0], fig, df,
                                   "rrna_fraction", "rRNA fraction",
                                   log_scale=False, show_legend=True)

    # Panel e: Tobamovirus fraction time series
    gs_e = fig.add_gridspec(1, 1, left=r2_e[0], right=r2_e[1],
                             top=row2_y1, bottom=row2_y0)
    ax_e = _plot_panel_timeseries(gs_e[0], fig, df,
                                   "tobamovirus_fraction", "Tobamovirus fraction",
                                   log_scale=True, show_legend=False)

    # Panel f: Crassvirales fraction time series
    gs_f = fig.add_gridspec(1, 1, left=r2_f[0], right=r2_f[1],
                             top=row2_y1, bottom=row2_y0)
    ax_f = _plot_panel_timeseries(gs_f[0], fig, df,
                                   "crassvirales_fraction", "Crassvirales fraction",
                                   log_scale=True, show_legend=False)

    # Panel labels — top-left of each panel's first axis
    fig.canvas.draw()
    _label_configs = [(axes_a[0], "a")]
    for ax in fig.axes:
        t = ax.get_title()
        if "Marker abundance" in t:
            _label_configs.append((ax, "b"))
        elif "Pairwise" in t:
            _label_configs.append((ax, "c"))
    _label_configs.append((ax_d, "d"))

    for ax_ref, label in _label_configs:
        pos = ax_ref.get_position()
        # Row 2 labels sit slightly lower than row 1 but not flush with the
        # panel top spine.
        y_off = 0.003 if label in ("d", "e", "f") else 0.012
        fig.text(pos.x0 - 0.03, pos.y1 + y_off, label,
                 fontsize=_F_PANEL + 8, fontweight="bold", va="bottom", ha="right")

    if save_path:
        # Use fixed layout (no bbox_inches='tight') to preserve panel positioning
        from pathlib import Path
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=DPI, facecolor="white")
        print(f"Saved figure to {p}")
    return fig


def print_stats():
    """Print key statistics from the marker overview figure."""
    from scipy.stats import spearmanr

    df = _prepare_data()
    n_samples = len(df)
    n_sites = df["site_name"].nunique()
    site_pairs = _get_site_lab_pairs(df)
    print(f"=== Marker Overview Statistics ===")
    print(f"Total samples: {n_samples}")
    print(f"Unique sites: {n_sites}")
    print(f"Site × lab combinations: {len(site_pairs)}")
    print()

    # --- Panel A: Taxonomic composition ---
    print("--- Panel A: Taxonomic composition (read-weighted) ---")
    weights = df["total_read_pairs"].values
    tax_cats = ["ribosomal", "bacteria", "archaea", "eukaryota", "virus", "unclassified"]
    for cat in tax_cats:
        col = "rrna_fraction" if cat == "ribosomal" else f"{cat}_fraction"
        if col in df.columns:
            frac = np.average(df[col].fillna(0).values, weights=weights)
            print(f"  {cat:15s}: {frac:.4f} ({frac*100:.2f}%)")

    # Virus host breakdown
    try:
        vhs = load_virus_host_summary()
        vhs = vhs.merge(df[["sample_id", "total_read_pairs"]].drop_duplicates(), on="sample_id", how="inner")
        w = vhs["total_read_pairs"].values
        tv = np.sum(vhs["n_reads_virus_total"].values.astype(float) * w) / np.sum(w)
        print(f"\n  Viral reads by host (fraction of viral):")
        for cat in ["plant", "invertebrate", "vertebrate", "fungi", "bacteria_phage"]:
            col = f"n_reads_{cat}"
            if col in vhs.columns:
                frac = np.sum(vhs[col].values.astype(float) * w) / np.sum(w) / tv if tv > 0 else 0
                print(f"    {cat:18s}: {frac:.4f} ({frac*100:.2f}%)")
    except FileNotFoundError:
        pass

    # Tobamovirus as a fraction of total viral reads (read-weighted)
    virus_rw = np.average(df["virus_fraction"].fillna(0).values, weights=weights)
    tobamo_rw = np.average(df["tobamovirus_fraction"].fillna(0).values, weights=weights)
    if virus_rw > 0:
        tobamo_of_virus = tobamo_rw / virus_rw
        print(f"\n  Tobamovirus / total virus (read-weighted): "
              f"{tobamo_of_virus:.4f} ({tobamo_of_virus*100:.1f}%)")
    # Per-sample (unweighted) median for context.
    per_sample = (df["tobamovirus_fraction"] / df["virus_fraction"].replace(0, np.nan)).dropna()
    if not per_sample.empty:
        print(f"  Tobamovirus / total virus (per-sample median): "
              f"{per_sample.median():.4f} ({per_sample.median()*100:.1f}%), "
              f"range=[{per_sample.min()*100:.1f}%, {per_sample.max()*100:.1f}%]")

    # Tobamovirus species
    try:
        tobamo = pd.read_csv(_DATA_DIR / "tobamovirus_species.tsv", sep="\t")
        sp_totals = tobamo.groupby("species_name")["clade_reads"].sum().sort_values(ascending=False)
        gt = sp_totals.sum()
        print(f"\n  Tobamovirus species (fraction of genus):")
        for sp, count in sp_totals.head(6).items():
            print(f"    {sp:15s}: {count/gt:.4f} ({count/gt*100:.1f}%)")
    except FileNotFoundError:
        pass

    # --- Panel B: Marker abundance across all samples ---
    print(f"\n--- Panel B: Marker abundance (fraction of total reads) ---")
    print(f"  {'Marker':<25s} {'Median':>10s} {'IQR':>20s} {'Range':>25s} {'%>0':>6s}")
    for col, label, log_scale in MARKER_ROWS:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        n_pos = (vals > 0).sum()
        pct_pos = n_pos / len(vals) * 100 if len(vals) > 0 else 0
        med = vals.median()
        q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
        vmin, vmax = vals.min(), vals.max()
        print(f"  {label:<25s} {med:>10.2e} [{q25:.2e}, {q75:.2e}] [{vmin:.2e}, {vmax:.2e}] {pct_pos:>5.1f}%")

    # Marker ratios
    print(f"\n  Marker abundance ratios (median across samples):")
    ratio_pairs = [
        ("tobamovirus_fraction", "pmmov_fraction", "Tobamovirus / PMMoV"),
        ("tobrfv_fraction", "pmmov_fraction", "ToBRFV / PMMoV"),
        ("tobamovirus_fraction", "tobrfv_fraction", "Tobamovirus / ToBRFV"),
        ("virus_fraction", "tobamovirus_fraction", "Virus / Tobamovirus"),
        ("tobamovirus_fraction", "crassvirales_fraction", "Tobamovirus / Crassvirales"),
        ("tobamovirus_fraction", "sabc_fraction", "Tobamovirus / SABC"),
    ]
    for num_col, den_col, label in ratio_pairs:
        if num_col in df.columns and den_col in df.columns:
            valid = df[[num_col, den_col]].dropna()
            valid = valid[(valid[num_col] > 0) & (valid[den_col] > 0)]
            if len(valid) > 0:
                ratios = valid[num_col] / valid[den_col]
                print(f"    {label:<30s}: median {ratios.median():.1f}x  (range {ratios.min():.1f}–{ratios.max():.1f}x)")

    print(f"\n--- Per-site marker variability (CV) ---")
    print(f"  {'Marker':<25s} {'Median CV':>10s} {'CV range':>20s}")
    for col, label, log_scale in MARKER_ROWS:
        if col not in df.columns:
            continue
        unit_cvs = []
        for site, sdf in df.groupby("site_name"):
            vals = sdf[col].dropna()
            if log_scale:
                vals = vals[vals > 0]
            if len(vals) >= 5 and vals.mean() > 0:
                cv = vals.std() / vals.mean()
                if not np.isnan(cv):
                    unit_cvs.append(cv)
        if unit_cvs:
            print(f"  {label:<25s} {np.median(unit_cvs):>10.2f} "
                  f"[{min(unit_cvs):.2f}, {max(unit_cvs):.2f}]")

    print(f"\n--- Per-site median marker fractions (range across sites) ---")
    print(f"  {'Marker':<25s} {'Min':<40s} {'Max':<40s}")
    for col, label, log_scale in MARKER_ROWS:
        if col not in df.columns:
            continue
        site_meds = {}
        for site, sdf in df.groupby("site_name"):
            vals = sdf[col].dropna()
            if log_scale:
                vals = vals[vals > 0]
            if len(vals) >= 3:
                site_meds[site] = vals.median()
        if not site_meds:
            continue
        min_key = min(site_meds, key=site_meds.get)
        max_key = max(site_meds, key=site_meds.get)
        min_label = f"{site_meds[min_key]:.2e}  {min_key}"
        max_label = f"{site_meds[max_key]:.2e}  {max_key}"
        print(f"  {label:<25s} {min_label:<40s} {max_label:<40s}")

    print(f"\n--- Per-site median rRNA fraction (all entries) ---")
    rrna_meds = {}
    for site, sdf in df.groupby("site_name"):
        vals = sdf["rrna_fraction"].dropna()
        if len(vals) >= 3:
            rrna_meds[site] = {
                "median": vals.median(),
                "min": vals.min(), "max": vals.max(), "n": len(vals),
            }
    for site in get_sorted_sites(rrna_meds):
        s = rrna_meds[site]
        print(f"  {site:<40s} median={s['median']:.3f}, "
              f"range=[{s['min']:.3f}, {s['max']:.3f}], n={s['n']}")
    if rrna_meds:
        med_only = {k: v["median"] for k, v in rrna_meds.items()}
        mn = min(med_only, key=med_only.get); mx = max(med_only, key=med_only.get)
        print(f"  ---")
        print(f"  site-level median range: "
              f"{med_only[mn]:.3f} ({mn}) to {med_only[mx]:.3f} ({mx})")

    # --- Panel C: Pairwise within-site Pearson R on log10 marker fractions ---
    # Per-site mean is removed first, so the correlation reflects within-site
    # (sample-to-sample) co-variation, not between-site differences.
    if "nonrrna_fraction" not in df.columns:
        df = df.copy()
        df["nonrrna_fraction"] = 1 - df["rrna_fraction"]
    markers = [("nonrrna_fraction", "Non-rRNA fraction")] + [
        (col, label) for col, label, _ in MARKER_ROWS if col != "rrna_fraction"]
    print(f"\n--- Panel C: Pairwise within-site Pearson R on log10 marker "
          f"fractions (per-site mean removed) ---")
    n = len(markers)
    print(f"  {'Pair':<45s} {'R':>6s} {'n':>6s}")
    for i in range(n):
        for j in range(i + 1, n):
            ci, li = markers[i]
            cj, lj = markers[j]
            r, n_obs = _within_site_corr(df, ci, cj)
            if not np.isnan(r):
                li_short = li.replace(" fraction", "")
                lj_short = lj.replace(" fraction", "")
                print(f"  {li_short + ' vs ' + lj_short:<45s} {r:>6.3f} {n_obs:>6d}")

    print()


def run():
    fig = plot_marker_overview(save_path=str(FIGURES_DIR / "marker_overview.png"))
    print_stats()
    plt.close(fig)  # ConnectionPatch causes bbox errors in IPython display

if __name__ == "__main__":
    run()
