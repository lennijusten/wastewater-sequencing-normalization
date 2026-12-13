#!/usr/bin/env python
"""SI figure: per-site time series of every normalization-marker
denominator's fold change from its per-site median.

Each (site, marker) is centred on that site's median fraction of total
library read pairs across all dates, so 1× is the site's own typical
level. Surfaces within-site temporal noise. Linear y-axis with a dashed
reference line at 1× (the per-site median).

Markers (column order, row order):
  Row 1: Tobamovirus (genus), ToBRFV, PMMoV, CGMMV
  Row 2: TMGMV, TMV, TSAMV, BPeMV
  Row 3: Human (non-rRNA), Crassvirales, SABC
  Row 4: rRNA

Genus and four species (ToBRFV, PMMoV, CGMMV, TMV) plus rRNA, human
non-rRNA, and Crassvirales come directly from the kraken_summary
fraction columns. TMGMV, TSAMV, and BPeMV come from
``data/tobamovirus_species.tsv``. SABC is the four-species sum
(F. prausnitzii + R. intestinalis + P. dorei + P. vulgatus, non-rRNA
counts) divided by the per-sample denominator.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, str(Path(__file__).parent))
from plot_config import (
    init_plotting_style, iter_highlight_entries, get_site_color,
    get_sorted_sites, add_seasonal_shading, format_date_axis,
    calculate_mmwr_smoothed_trend, save_figure,
    LINE_WIDTH, LINE_ALPHA, SCATTER_SIZE_SMALL,
    FONT_SIZE_BASE, FONT_SIZE_LARGE,
)
from data_loaders import load_kraken_summary, _DATA_DIR
from smoothing import MGS_KERNEL

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

# (label, full_name, source)
# source forms:
#   ("kraken", "<column>")  — fraction column directly from kraken_summary
#   ("species", "<species>") — clade_reads from tobamovirus_species.tsv
#   ("sabc",)                — four-species F. prausnitzii / R. intestinalis /
#                              P. dorei / P. vulgatus non-rRNA sum
MARKERS = [
    ("Tobamovirus", "Tobamovirus (genus)",                ("kraken", "tobamovirus_fraction")),
    ("ToBRFV",      "Tomato brown rugose fruit virus",    ("kraken", "tobrfv_fraction")),
    ("PMMoV",       "Pepper mild mottle virus",           ("kraken", "pmmov_fraction")),
    ("CGMMV",       "Cucumber green mottle mosaic virus", ("kraken", "cgmmv_fraction")),
    ("TMGMV",       "Tobacco mild green mosaic virus",    ("species", "TMGMV")),
    ("TMV",         "Tomato mosaic virus",                ("kraken", "tmv_fraction")),
    ("TSAMV",       "Tropical soda apple mosaic virus",   ("species", "TSAMV")),
    ("BPeMV",       "Bell pepper mottle virus",           ("species", "BPeMV")),
    ("Human",       "Human (non-rRNA)",                   ("kraken", "human_nonrrna_fraction")),
    ("Crassvirales", "Crassvirales",                      ("kraken", "crassvirales_fraction")),
    ("SABC",        "SABC (gut anaerobe composite)",      ("sabc",)),
    ("rRNA",        "Ribosomal RNA",                      ("kraken", "rrna_fraction")),
]
N_COLS = 4
DISPLAY_SKIP = {"Boston DITP North, MA": 1, "Boston DITP South, MA": 1}

def _load_marker_frame():
    """Return a long-format DataFrame keyed by (sample_id, site_name, date,
    marker) with both ``total_frac`` and ``nonrrna_frac`` columns. The
    Each row carries a ``total_frac`` column (marker counts / total
    library reads)."""
    kr = load_kraken_summary()
    kr["date"] = pd.to_datetime(kr["date"])

    # SABC = four-species non-rRNA sum / n_reads_profiled
    sabc_cols = ["f_prausnitzii_nonrrna_counts", "r_intestinalis_nonrrna_counts",
                  "p_dorei_nonrrna_counts", "p_vulgatus_nonrrna_counts"]
    sabc_sum = kr[sabc_cols].fillna(0).sum(axis=1)
    sabc_frac = np.where(kr["n_reads_profiled"] > 0,
                          sabc_sum / kr["n_reads_profiled"], np.nan)
    kr = kr.assign(sabc_fraction=sabc_frac)

    species_path = _DATA_DIR / "tobamovirus_species.tsv"
    species_df = None
    if species_path.exists():
        species_df = pd.read_csv(species_path, sep="\t")
        species_df["date"] = pd.to_datetime(species_df["date"])
        species_df = species_df.merge(
            kr[["sample_id", "n_reads_profiled"]],
            on="sample_id", how="left")
        species_df["total_frac"] = np.where(
            species_df["n_reads_profiled"] > 0,
            species_df["clade_reads"] / species_df["n_reads_profiled"],
            np.nan)

    base_cols = ["sample_id", "site_name", "date"]
    rows = []
    for label, _full, src in MARKERS:
        kind = src[0]
        if kind == "kraken":
            key = src[1]
            sub = kr[base_cols + [key]].rename(
                columns={key: "total_frac"}).copy()
        elif kind == "sabc":
            sub = kr[base_cols + ["sabc_fraction"]].rename(
                columns={"sabc_fraction": "total_frac"}).copy()
        elif kind == "species":
            if species_df is None:
                continue
            species_name = src[1]
            sp = species_df[species_df["species_name"] == species_name][
                base_cols + ["total_frac"]].copy()
            # Inject zeros for samples missing from the species table.
            present = set(sp["sample_id"])
            missing = kr[~kr["sample_id"].isin(present)][base_cols].copy()
            missing["total_frac"] = 0.0
            sub = pd.concat([sp, missing], ignore_index=True)
        else:
            continue
        sub["marker"] = label
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def _add_fold_change(data):
    """Add a ``total_fc`` column: per-(site, marker) fold change from
    that site-marker's median across all dates. Median is computed over
    positive values only so a few zero samples don't drag the centring
    down to zero (which would make every nonzero point +∞)."""
    out = data.copy()
    med = (out[out["total_frac"] > 0]
             .groupby(["site_name", "marker"])["total_frac"].median()
             .rename("med"))
    out = out.merge(med, on=["site_name", "marker"], how="left")
    out["total_fc"] = np.where(
        (out["med"] > 0) & out["total_frac"].notna(),
        out["total_frac"] / out["med"], np.nan)
    return out.drop(columns=["med"])


def _plot_marker(ax, data, short, title_full, highlight_entries, value_col,
                 log_y=False):
    sub = data[data["marker"] == short].copy()
    sub["value"] = sub[value_col]
    sub = sub[sub["value"].notna() & np.isfinite(sub["value"])]
    if log_y:
        # Drop zero / negative values; log axis can't show them and
        # leaving them as NaN keeps the smoother defined.
        sub = sub[sub["value"] > 0]
    if sub.empty:
        ax.text(0.5, 0.5, f"No data for {short}", transform=ax.transAxes,
                ha="center", va="center", fontsize=FONT_SIZE_LARGE)
        ax.set_title(title_full, fontsize=FONT_SIZE_LARGE, weight="normal")
        return

    locations = get_sorted_sites(sub["site_name"].unique())
    hl_sites = {s for s, _, _ in highlight_entries}
    hl_label_by_site = {s: lbl for s, _, lbl in highlight_entries}

    gray_items, highlight_items = [], []
    for site in locations:
        site_data = sub[sub["site_name"] == site].sort_values("date")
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

    if not sub["date"].empty:
        add_seasonal_shading(ax, sub["date"].min(), sub["date"].max())

    for _site, data_g in gray_items:
        if len(data_g) >= 2:
            sm = calculate_mmwr_smoothed_trend(data_g, "date", "value",
                                               kernel=MGS_KERNEL)
            if not sm.empty:
                ax.plot(sm["date"], sm["smoothed_values"],
                        color="#CCCCCC", linewidth=LINE_WIDTH, alpha=0.6,
                        zorder=1)

    # Smooth each highlight series once; cache for the y-limit pass below.
    hl_smoothed = {}
    for site, data_h, _legend_label in highlight_items:
        if len(data_h) >= 2:
            sm = calculate_mmwr_smoothed_trend(data_h, "date", "value",
                                               kernel=MGS_KERNEL)
            hl_smoothed[site] = sm if not sm.empty else None
        else:
            hl_smoothed[site] = None

    for site, data_h, legend_label in highlight_items:
        color = get_site_color(site)
        ax.scatter(data_h["date"], data_h["value"],
                   color=color, s=SCATTER_SIZE_SMALL * 2.5,
                   alpha=0.4, zorder=2, edgecolors="none")
        sm = hl_smoothed.get(site)
        if sm is not None:
            ax.plot(sm["date"], sm["smoothed_values"],
                    color=color, linewidth=LINE_WIDTH * 1.5,
                    alpha=LINE_ALPHA, label=legend_label, zorder=3)

    ax.set_title(title_full, fontsize=FONT_SIZE_LARGE, weight="normal")
    # Reference line at 1× (the per-site median).
    ax.axhline(1.0, color="#666666", linewidth=0.7, linestyle="--", zorder=1)
    # Build the visible-y range from highlighted sites only — their raw
    # scatter points and smoothed lines must remain on-screen. Gray
    # (other) sites may exceed it and are clipped to the panel.
    hl_values = []
    for _site, data_h, _lbl in highlight_items:
        hl_values.extend(data_h["value"].dropna().tolist())
    for sm in hl_smoothed.values():
        if sm is not None:
            hl_values.extend(sm["smoothed_values"].dropna().tolist())
    if log_y:
        ax.set_yscale("log")
        if hl_values:
            arr = np.asarray(hl_values, dtype=float)
            arr = arr[arr > 0]
            if arr.size:
                lo = max(float(np.min(arr)), 1e-3)
                hi = min(float(np.max(arr)), 1e3)
                half = max(abs(np.log10(lo)), abs(np.log10(hi)), 0.5)
                ax.set_ylim(10 ** (-half), 10 ** half)
    else:
        if hl_values:
            top = float(np.nanmax(hl_values))
            ax.set_ylim(0, max(top * 1.10, 1.2))
    ax.tick_params(axis="both", labelsize=FONT_SIZE_BASE + 6)
    ax.grid(True, axis="y", alpha=0.3, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _section_layout(markers_in_section):
    """Return list of (row, col, marker) tuples placing the given markers
    on a left-to-right, top-to-bottom 4-column grid. rRNA is placed alone
    on its own final row when present, mirroring the original figure."""
    placements = []
    row, col = 0, 0
    standard = [m for m in markers_in_section if m[0] != "rRNA"]
    rrna = [m for m in markers_in_section if m[0] == "rRNA"]
    for m in standard:
        placements.append((row, col, m))
        col += 1
        if col >= N_COLS:
            col = 0
            row += 1
    # Drop into the next row if the last grid row is partially used.
    if col != 0:
        row += 1
        col = 0
    for m in rrna:
        placements.append((row, col, m))
        col += 1
        if col >= N_COLS:
            col = 0
            row += 1
    n_rows = (row + 1) if (col == 0 and placements) else (row + 1)
    return placements, n_rows


def plot(save_path=None, highlight_entries=None):
    """Render the single-panel fold-change figure (fraction of total
    reads per sample, centred on each site's positive-value median)."""
    if highlight_entries is None:
        highlight_entries = list(iter_highlight_entries())
    data = _add_fold_change(_load_marker_frame())

    placements, n_rows = _section_layout(list(MARKERS))

    # Row height ~3.6"; small extra for legend.
    row_h = 3.6
    fig = plt.figure(figsize=(22, row_h * n_rows + 2.5))
    gs = fig.add_gridspec(
        n_rows, N_COLS, hspace=0.45, wspace=0.18,
        left=0.07, right=0.99, top=0.92, bottom=0.08)

    date_min = data["date"].min() - pd.Timedelta(days=7)
    date_max = data["date"].max() + pd.Timedelta(days=7)

    # Each column's bottom panel gets the date axis even if other columns
    # extend beyond it (e.g., the rRNA row, which only occupies column 0).
    max_row_per_col = {}
    for r, c, _ in placements:
        max_row_per_col[c] = max(max_row_per_col.get(c, -1), r)
    for r, c, (short, full, _src) in placements:
        ax = fig.add_subplot(gs[r, c])
        _plot_marker(ax, data, short, full, highlight_entries, "total_fc",
                     log_y=False)
        ax.set_xlim(date_min, date_max)
        if r == max_row_per_col[c]:
            format_date_axis(ax, date_range_days=(date_max - date_min).days)
            ax.tick_params(axis="x", labelsize=FONT_SIZE_BASE + 6)
        else:
            ax.set_xticklabels([])

    # Single shared y-label centred on the left.
    fig.canvas.draw()
    top = gs[0, 0].get_position(fig)
    bot = gs[n_rows - 1, 0].get_position(fig)
    fig.text(top.x0 - 0.045, (top.y1 + bot.y0) / 2,
             "Fold change from per-site median (fraction of total reads)",
             rotation=90, ha="center", va="center",
             fontsize=FONT_SIZE_BASE + 8)

    handles = [Line2D([0], [0], color=get_site_color(s),
                       linewidth=LINE_WIDTH * 1.5, label=lbl)
               for s, _lab, lbl in highlight_entries]
    handles.append(Line2D([0], [0], color="#CCCCCC", linewidth=LINE_WIDTH,
                           alpha=0.6, label="Other sites"))
    fig.legend(handles=handles, loc="upper center", ncol=6,
               fontsize=FONT_SIZE_BASE + 6, frameon=False,
               bbox_to_anchor=(0.5, 0.985))

    if save_path:
        save_figure(fig, save_path)
    return fig


def run():
    fig = plot(save_path=str(FIGURES_DIR
                              / "si_tobamovirus_marker_timeseries.png"))
    return {"tobamovirus_marker_timeseries": fig}


if __name__ == "__main__":
    run()
