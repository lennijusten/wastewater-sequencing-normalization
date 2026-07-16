"""
Focused summary of the normalization effect.

Panel A — forest plot of paired ΔR (Spearman) for Tobamovirus-based
normalization vs A_total baseline. One row per pathogen, with one
horizontal bar per available comparison source (PCR, Epic, NHSN)
stacked vertically within the row. Each bar shows nested 50/80/95%
bootstrap quantile intervals on the median ΔR across sites.

Panels B–D — per-pathogen scatter, per-site arrows, and selected
site time-series traces; see ``run()`` for the full layout.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import (
    FONT_SIZE_BASE, FONT_SIZE_LARGE, FONT_SIZE_SMALL,
    HIGHLIGHT_SITES, HIGHLIGHT_LABEL_BY_SITE,
    NORM_LABELS, PATHOGEN_DISPLAY, PATHOGEN_ORDER,
    SOURCE_COLORS, SOURCE_LABELS,
    add_seasonal_shading, calculate_mmwr_smoothed_trend,
    format_date_axis, get_site_color, get_state_for_site,
    init_plotting_style,
)
from data_loaders import load_abundance, load_epic_clinical, PATHOGEN_CONFIG
from inference import (
    bootstrap_median_quantile_intervals,
    cluster_bootstrap_median_quantile_intervals,
    BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED,
)
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.legend_handler import HandlerPatch
from scipy.stats import spearmanr
import warnings

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CORR_TSV = _REPO_ROOT / "tables" / "normalization_correlations.tsv"
_OUT = _REPO_ROOT / "figures" / "normalization_summary.png"

_QUANTILE_LEVELS = [0.50, 0.80, 0.95]
# Sources that use the state-clustered bootstrap (paired against a
# state-aggregated clinical series, so within-state sites share one
# comparator and ΔR values are clustered by state).
_CLUSTERED_SOURCES = {"epic", "nhsn"}

# Per-source 3-shade ramps (light → mid → dark for 95 / 80 / 50)
_SOURCE_RAMP = {
    "pcr":  {0.95: "#cdebe0", 0.80: "#6cb89c", 0.50: "#1b9e77"},
    "epic": {0.95: "#fbd9b4", 0.80: "#ec8b3e", 0.50: "#d95f02"},
    "nhsn": {0.95: "#f7c8de", 0.80: "#ed72ad", 0.50: "#e7298a"},
}
_SOURCE_MEDIAN_COLOR = {"pcr": "#0d4d3a", "epic": "#7a3501", "nhsn": "#7f1748"}

# Row-internal slot offsets (top → bottom = pcr → epic → nhsn)
_SOURCE_SLOTS = {"pcr": 0.28, "epic": 0.0, "nhsn": -0.28}
_SOURCE_ORDER = ["pcr", "epic", "nhsn"]

# Single bar height per source slot (CI levels are differentiated by shade only)
_BAR_HEIGHT = 0.22
# Fraction of the bar height to use as the below-floor open-square side
# (drawn as a true display-space square via the data→display transform).
_BELOW_FLOOR_SIDE_FRAC = 0.85
# Border line width for the below-floor open-square (in points).
_BELOW_FLOOR_LW = 1.4

_NORM_KEY = "tobamovirus"

# Uniform tick-label font size across all panels
_TICK_FS = 15

# Display order: PATHOGEN_ORDER from plot_config, with "Influenza" (combined)
# slotted in below Influenza B.
_PATHOGEN_DISPLAY_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "Influenza",
    "RSV", "HMPV", "Norovirus", "Rotavirus", "EV-D68",
]


def _load_paired_deltas(norm=_NORM_KEY):
    """Return DataFrame[pathogen, source, site_name, state, delta_r].

    ``state`` is carried so the per-(pathogen × source) bootstrap can
    cluster by state for Epic / NHSN cells, matching the main pipeline."""
    corr = pd.read_csv(_CORR_TSV, sep="\t")
    if "include" in corr.columns:
        corr = corr[corr["include"] != False]  # noqa: E712

    cols = ["pathogen", "source", "site_name", "spearman_r"]
    if "state" in corr.columns:
        cols.insert(3, "state")
    ra = corr[corr["mgs_normalization"] == "ra"][cols].rename(
        columns={"spearman_r": "r_ra"})
    nrm = corr[corr["mgs_normalization"] == norm][
        ["pathogen", "source", "site_name", "spearman_r"]
    ].rename(columns={"spearman_r": "r_n"})
    merged = ra.merge(nrm, on=["pathogen", "source", "site_name"])
    merged = merged.dropna(subset=["r_ra", "r_n"])
    merged["delta_r"] = merged["r_n"] - merged["r_ra"]
    merged["pathogen"] = merged["pathogen"].replace(PATHOGEN_DISPLAY)
    keep = ["pathogen", "source", "site_name", "delta_r"]
    if "state" in merged.columns:
        keep.insert(3, "state")
    return merged[keep]


def _bootstrap_for_cell(sub, source, levels=_QUANTILE_LEVELS):
    """Source-aware multi-level percentile bootstrap on the median ΔR.

    WW-PCR cells use the per-site bootstrap (each site has its own
    paired PCR series, so ΔR values are independent). Epic and NHSN
    cells use the state-clustered bootstrap (within-state sites share
    one comparator series). Returns ``(median, {level: (lo, hi)})``;
    every CI is ``(NaN, NaN)`` when the cell falls below the bootstrap
    floor (n_sites < 6 for PCR, n_states < 6 for Epic / NHSN)."""
    values = sub["delta_r"].values
    if source in _CLUSTERED_SOURCES and "state" in sub.columns:
        return cluster_bootstrap_median_quantile_intervals(
            values, sub["state"].values, levels=levels,
            n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)
    return bootstrap_median_quantile_intervals(
        values, levels=levels,
        n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED)


def _plot_panel_a(ax, norm=_NORM_KEY):
    long_df = _load_paired_deltas(norm=norm)

    # Bootstrap per (pathogen, source) using the source-appropriate
    # estimator (per-site for WW-PCR, state-clustered for Epic / NHSN).
    rows = []
    for (pathogen, source), sub in long_df.groupby(["pathogen", "source"]):
        med, cis = _bootstrap_for_cell(sub, source)
        rows.append({
            "pathogen": pathogen, "source": source,
            "median": med, "n_sites": len(sub),
            **{f"ci{int(lvl * 100)}": cis[lvl] for lvl in _QUANTILE_LEVELS},
        })
    df = pd.DataFrame(rows)

    # Pathogen ordering: follow _PATHOGEN_DISPLAY_ORDER, then anything else alpha
    order_map = {p: i for i, p in enumerate(_PATHOGEN_DISPLAY_ORDER)}
    df["_p_order"] = df["pathogen"].map(lambda p: order_map.get(p, 99))
    pathogens = (df.sort_values(["_p_order", "pathogen"])
                   ["pathogen"].drop_duplicates().tolist())

    y_positions = {p: y for p, y in zip(pathogens,
                                          np.arange(len(pathogens))[::-1])}

    # Draw bars: widest (95%) lowest zorder, narrowest (50%) on top.
    # Cells with NaN CI (below the bootstrap floor) are drawn as a thin
    # point marker at the median only — collected here and deferred so
    # they can be rendered after the axes are sized (we need
    # display-space dimensions to pick a true square in data coords).
    below_floor = []
    z_by_lvl = {0.95: 2, 0.80: 3, 0.50: 4}
    for row in df.itertuples():
        if row.source not in _SOURCE_SLOTS:
            continue
        y = y_positions[row.pathogen] + _SOURCE_SLOTS[row.source]
        ramp = _SOURCE_RAMP[row.source]
        ci95_lo, ci95_hi = getattr(row, "ci95")
        if np.isnan(ci95_lo) or np.isnan(ci95_hi):
            below_floor.append((row.median, y, ramp[0.50]))
            continue
        for lvl in _QUANTILE_LEVELS:
            lo, hi = getattr(row, f"ci{int(lvl * 100)}")
            ax.add_patch(mpatches.Rectangle(
                (lo, y - _BAR_HEIGHT / 2), hi - lo, _BAR_HEIGHT,
                facecolor=ramp[lvl], edgecolor="none", zorder=z_by_lvl[lvl],
            ))

    ax.axvline(0, color="black", lw=1.0, ls="--", alpha=0.6, zorder=1)

    # y-axis: pathogen names only
    ys = list(y_positions.values())
    ax.set_yticks(ys)
    ax.set_yticklabels(pathogens, fontsize=FONT_SIZE_BASE + 2)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(pathogens) - 0.3)

    # x-axis (ignore NaN CI rows)
    ci95_los = df["ci95"].apply(
        lambda t: t[0] if not np.isnan(t[0]) else np.nan)
    ci95_his = df["ci95"].apply(
        lambda t: t[1] if not np.isnan(t[1]) else np.nan)
    fallback_lo = df["median"].min()
    fallback_hi = df["median"].max()
    all_lo = np.nanmin(np.concatenate([ci95_los.values, [fallback_lo]]))
    all_hi = np.nanmax(np.concatenate([ci95_his.values, [fallback_hi]]))
    pad = 0.04
    ax.set_xlim(min(0, all_lo) - pad, max(0, all_hi) + pad)
    ax.set_xlabel(r"$\Delta R$", fontsize=FONT_SIZE_BASE + 4)
    ax.set_title("Tobamovirus normalization", fontsize=FONT_SIZE_BASE + 6, pad=12)
    # Set explicit ticks at clean increments so we can draw matching tick marks
    xlo, xhi = ax.get_xlim()
    xticks = [t for t in np.arange(-0.4, 0.61, 0.2) if xlo <= t <= xhi]
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", labelsize=_TICK_FS, length=0)

    # Drop all spines and gridlines
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    # Light horizontal separator lines between pathogen rows
    for i in range(len(pathogens) - 1):
        ax.axhline(i + 0.5, color="#dddddd", lw=0.6, zorder=0)
    # Bottom separator below the last row, drawn slightly thicker as the x-tick spine
    bottom_sep_y = -0.5
    ax.axhline(bottom_sep_y, color="#888888", lw=1.2, zorder=0)

    # Tick marks on the bottom separator line at each x-tick label position
    for x in xticks:
        ax.plot([x, x], [bottom_sep_y - 0.14, bottom_sep_y],
                color="#888888", lw=1.2, zorder=7, clip_on=False)

    # Below-floor markers — draw as Rectangles in data coords with the
    # same display height as the chosen side fraction of the CI bar, and
    # a data-x width chosen so they render as true squares in pixels.
    if below_floor:
        ax.figure.canvas.draw()
        # Display height (px) equivalent to side_frac * _BAR_HEIGHT in y-data.
        side_y = _BAR_HEIGHT * _BELOW_FLOOR_SIDE_FRAC
        y0_disp = ax.transData.transform((0, 0))[1]
        y1_disp = ax.transData.transform((0, side_y))[1]
        side_px = abs(y1_disp - y0_disp)
        # Convert that pixel side back to a data-x width.
        x0_disp = ax.transData.transform((0, 0))[0]
        x_to = ax.transData.inverted().transform((x0_disp + side_px, 0))[0]
        side_x = abs(x_to)
        for med, y, color in below_floor:
            ax.add_patch(mpatches.Rectangle(
                (med - side_x / 2, y - side_y / 2), side_x, side_y,
                facecolor="white", edgecolor=color,
                linewidth=_BELOW_FLOOR_LW, zorder=5))

    # Legend: source × CI level (one nested-bar swatch per source)
    legend_sources = [s for s in _SOURCE_ORDER if s in df["source"].unique()]
    handles = []
    labels = []
    for s in legend_sources:
        ramp = _SOURCE_RAMP[s]
        # Build a composite swatch by stacking three patches via HandlerTuple? Simpler: 3 separate patches.
        for lvl in _QUANTILE_LEVELS:
            handles.append(mpatches.Patch(facecolor=ramp[lvl], edgecolor="none"))
            labels.append("")
        handles[-1] = mpatches.Patch(facecolor=ramp[0.50], edgecolor="none",
                                       label=SOURCE_LABELS[s])
        labels[-1] = SOURCE_LABELS[s]
    # Replace above with a cleaner one-column legend: one entry per source
    # (color = 50% shade) + small spacer + one stacked-shade key for CI levels.
    handles = [
        mpatches.Patch(facecolor=_SOURCE_RAMP[s][0.50], edgecolor="none",
                       label=SOURCE_LABELS[s])
        for s in legend_sources
    ]
    handles.append(mpatches.Patch(facecolor="none", edgecolor="none", label=" "))
    gray_ramp = {0.95: "#dcdcdc", 0.80: "#9c9c9c", 0.50: "#444444"}
    handles += [
        mpatches.Patch(facecolor=gray_ramp[lvl], edgecolor="none",
                       label=f"{int(lvl * 100)}% CI")
        for lvl in _QUANTILE_LEVELS
    ]
    # Open-square swatch for cells below the bootstrap floor. The
    # custom handler insets the rectangle by half the border linewidth
    # on each side so the outer edge of the border aligns with the
    # CI-swatch handlebox edge (otherwise the border draws outside the
    # handlebox and the swatch looks visibly larger).
    below_floor_handle = mpatches.Patch(facecolor="white",
                                          edgecolor="#444444",
                                          linewidth=_BELOW_FLOOR_LW,
                                          label=f"n < 6 (median only)")
    handles.append(below_floor_handle)
    class _InsetBorderHandler(HandlerPatch):
        """Renders a Patch handle inset by half its border linewidth so
        the OUTER edge of the border lines up with the handlebox edge."""
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            lw = orig_handle.get_linewidth()
            inset = lw / 2.0
            r = mpatches.Rectangle(
                (-xdescent + inset, -ydescent + inset),
                width - 2 * inset, height - 2 * inset,
                facecolor=orig_handle.get_facecolor(),
                edgecolor=orig_handle.get_edgecolor(),
                linewidth=lw)
            r.set_transform(trans)
            return [r]

    leg = ax.legend(handles=handles, loc="center left",
                     bbox_to_anchor=(0.62, 0.62),
                     frameon=True, fontsize=FONT_SIZE_SMALL, ncol=1,
                     handlelength=1.2, handleheight=1.0,
                     labelspacing=0.5,
                     handler_map={below_floor_handle: _InsetBorderHandler()})
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#888888")
    leg.get_frame().set_linewidth(0.7)
    leg.get_frame().set_alpha(0.9)

    return df


# Pathogen palette: ColorBrewer Set2 (7 colors, medium saturation) +
# Pastel1 supplement, matching the scheme used by
# notebook/posts/2026-03-09-ongoing-casper-analysis/code/plot_vv_family_timeseries_all.py.
_PANEL_A2_PATHOGEN_PALETTE = {
    "SARS-CoV-2":  "#66c2a5",  # Set2 teal
    "Influenza A": "#fc8d62",  # Set2 orange
    "Influenza B": "#8da0cb",  # Set2 periwinkle
    "Influenza":   "#e78ac3",  # Set2 pink
    "RSV":         "#a6d854",  # Set2 apple green
    "HMPV":        "#ffd92f",  # Set2 yellow
    "Norovirus":   "#e5c494",  # Set2 beige
    "Rotavirus":   "#fbb4ae",  # Pastel1 salmon
    "EV-D68":      "#b3cde3",  # Pastel1 light blue
}


def _plot_panel_a2(axes, sources=_SOURCE_ORDER, norm=_NORM_KEY):
    """One scatter per comparison source: R(A_total) vs R(A_Tobamovirus),
    one point per (site × pathogen). Points colored by pathogen.
    Diagonal y=x line."""
    corr = pd.read_csv(_CORR_TSV, sep="\t")
    if "include" in corr.columns:
        corr = corr[corr["include"] != False]  # noqa: E712

    ra = corr[corr["mgs_normalization"] == "ra"][
        ["site_name", "pathogen", "source", "spearman_r"]
    ].rename(columns={"spearman_r": "r_ra"})
    nrm = corr[corr["mgs_normalization"] == norm][
        ["site_name", "pathogen", "source", "spearman_r"]
    ].rename(columns={"spearman_r": "r_n"})
    merged = ra.merge(
        nrm, on=["site_name", "pathogen", "source"]
    ).dropna(subset=["r_ra", "r_n"])
    merged["pathogen"] = merged["pathogen"].replace(PATHOGEN_DISPLAY)

    lo, hi = -1.0, 1.0
    for ax, source in zip(axes, sources):
        sub = merged[merged["source"] == source]
        for pathogen in _PATHOGEN_DISPLAY_ORDER:
            sub_p = sub[sub["pathogen"] == pathogen]
            if sub_p.empty:
                continue
            color = _PANEL_A2_PATHOGEN_PALETTE.get(pathogen, "#888888")
            ax.scatter(sub_p["r_ra"], sub_p["r_n"], s=24,
                        color=color, alpha=0.8,
                        edgecolor="white", linewidth=0.4, zorder=3,
                        clip_on=False)
        ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.8,
                 ls="--", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("E")  # push the square box to the right of its cell
        ax.set_title(SOURCE_LABELS[source],
                      fontsize=FONT_SIZE_BASE + 1, pad=10)
        ticks = [t for t in [-1.0, -0.5, 0.0, 0.5, 1.0] if lo <= t <= hi]
        labels = [f"{t:g}" if t not in (-0.5, 0.5) else "" for t in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.tick_params(labelsize=_TICK_FS)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_ylabel(r"$R(A_{Tobamovirus})$", fontsize=FONT_SIZE_BASE)

    axes[-1].set_xlabel(r"$R(A_{total})$", fontsize=FONT_SIZE_BASE)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)

    handles = [
        plt.Line2D([0], [0], marker="o",
                    color=_PANEL_A2_PATHOGEN_PALETTE.get(p, "#888888"),
                    markersize=9, lw=0, markeredgecolor="white",
                    markeredgewidth=0.5, label=p)
        for p in _PATHOGEN_DISPLAY_ORDER
        if not merged[merged["pathogen"] == p].empty
    ]
    return handles


def _plot_panel_b(axes, pathogens=("SARS-CoV-2", "RSV", "Norovirus"),
                   norm=_NORM_KEY):
    """Per-site arrow plot: highlighted sites on x, Spearman R on y.

    For each (site × pathogen × source), draw a dot at R(A_total) and a
    vertical arrow ending at R(A_Tobamovirus). Three sources are horizontally
    offset within each site slot.
    """
    corr = pd.read_csv(_CORR_TSV, sep="\t")
    if "include" in corr.columns:
        corr = corr[corr["include"] != False]  # noqa: E712
    corr["pathogen"] = corr["pathogen"].replace(PATHOGEN_DISPLAY)

    ra = corr[corr["mgs_normalization"] == "ra"]
    nrm = corr[corr["mgs_normalization"] == norm]

    sites = list(HIGHLIGHT_SITES)
    site_x = {s: i for i, s in enumerate(sites)}
    src_offsets = {"pcr": -0.22, "epic": 0.0, "nhsn": 0.22}

    for ax, pathogen in zip(axes, pathogens):
        for source in _SOURCE_ORDER:
            color = SOURCE_COLORS[source]
            for site in sites:
                ra_row = ra[(ra["site_name"] == site)
                            & (ra["pathogen"] == pathogen)
                            & (ra["source"] == source)]
                nrm_row = nrm[(nrm["site_name"] == site)
                               & (nrm["pathogen"] == pathogen)
                               & (nrm["source"] == source)]
                if ra_row.empty or nrm_row.empty:
                    continue
                r_ra = ra_row["spearman_r"].iloc[0]
                r_n = nrm_row["spearman_r"].iloc[0]
                if pd.isna(r_ra) or pd.isna(r_n):
                    continue
                x = site_x[site] + src_offsets[source]
                ax.scatter([x], [r_ra], s=22, color=color,
                            edgecolor="white", linewidth=0.5, zorder=4)
                ax.annotate(
                    "", xy=(x, r_n), xytext=(x, r_ra),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                     lw=2.2, mutation_scale=12,
                                     shrinkA=2, shrinkB=0),
                    zorder=3,
                )

        ax.axhline(0, color="#888888", lw=0.6, ls=":", zorder=0)
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels(
            [HIGHLIGHT_LABEL_BY_SITE.get(s, s) for s in sites],
            rotation=30, ha="right", fontsize=_TICK_FS,
        )
        ax.set_xlim(-0.6, len(sites) - 0.4)
        # Title rendered manually below (so we can put a full-width gray bar behind it)
        ax._panel_b_title = pathogen
        ax.tick_params(axis="x", length=5, width=0.8, color="#666666")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(axis="y", color="#eeeeee", lw=0.5, zorder=0)

    # Shared y-axis settings
    axes[0].set_ylabel("$R$", fontsize=FONT_SIZE_BASE + 4)
    axes[0].set_ylim(-0.6, 1.0)
    axes[0].set_yticks([-0.5, 0.0, 0.5, 1.0])
    axes[0].tick_params(axis="y", labelsize=_TICK_FS)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False, length=0)

    # Legend: source colors + marker/arrow style entries
    class _ArrowHandler(HandlerPatch):
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                            width, height, fontsize, trans):
            p = FancyArrowPatch(
                (-xdescent, height / 2 - ydescent),
                (width - xdescent, height / 2 - ydescent),
                arrowstyle="-|>", mutation_scale=12,
                color=orig_handle.get_edgecolor(), lw=2.2,
            )
            p.set_transform(trans)
            return [p]

    source_handles = [
        plt.Line2D([0], [0], marker="o", color=SOURCE_COLORS[s],
                   markersize=8, lw=0, label=SOURCE_LABELS[s])
        for s in _SOURCE_ORDER
    ]
    style_handles = [
        plt.Line2D([0], [0], marker="o", color="black",
                   markersize=8, lw=0,
                   label=r"$R(A_{total})$"),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>",
                         color="#666666", lw=2.2, mutation_scale=12,
                         label=r"$\Delta R\ (A_{Tobamovirus})$"),
    ]
    # Two separate legends:
    #   - Comparison sources → bottom-left of the RSV panel (axes[1])
    #   - R(A_total) dot + ΔR(A_Tobamovirus) arrow → bottom-left of Norovirus (axes[2])
    if len(axes) > 1:
        axes[1].legend(
            handles=source_handles,
            loc="lower left", frameon=False, fontsize=FONT_SIZE_BASE,
            handlelength=1.2, labelspacing=0.4,
        )
    if len(axes) > 2:
        axes[2].legend(
            handles=style_handles,
            handler_map={FancyArrowPatch: _ArrowHandler()},
            loc="lower left", frameon=False, fontsize=FONT_SIZE_SMALL,
            handlelength=1.2, labelspacing=0.4,
        )


_PANEL_C_DISPLAY_SKIP_FIRST = {"Boston DITP North, MA"}
_PANEL_C_PATHOGENS = [
    ("sars-cov-2", "SARS-CoV-2"),
    ("influenza_combined", "Influenza"),
]
_PANEL_C_NORMS = [("ra_total", r"$A_{total}$"),
                   ("ra_tobamovirus", r"$A_{Tobamovirus}$")]
_PANEL_C_COMP_COLOR = "#666666"


def _panel_c_load_data():
    return {"abundance": load_abundance(), "epic": load_epic_clinical()}


def _panel_c_mgs_smoothed(path_key, site_name, norm_col, data):
    abundance = data["abundance"]
    taxids = PATHOGEN_CONFIG[path_key]["taxids"]
    sub = abundance[(abundance["site_name"] == site_name)
                     & (abundance["taxid"].isin(taxids))]
    if sub.empty or norm_col not in sub.columns:
        return None, None
    # Sum across taxids per (date, sample) when pathogen is multi-taxid
    # (e.g., influenza_combined = Flu A + Flu B).
    if len(taxids) > 1:
        sub = (sub.groupby("date", as_index=False)[norm_col]
                  .sum(min_count=1))
    valid = sub[sub[norm_col].notna()].sort_values("date")
    if valid.empty:
        return None, None
    sm = calculate_mmwr_smoothed_trend(valid, "date", norm_col)
    if sm.empty:
        return None, None
    display_min = None
    if site_name in _PANEL_C_DISPLAY_SKIP_FIRST:
        uds = sorted(pd.to_datetime(valid["date"]).unique())
        if len(uds) > 1:
            display_min = uds[1]
    return sm, display_min


def _panel_c_epic_smoothed(path_key, site_name, data):
    label = PATHOGEN_CONFIG[path_key]["label"]
    state = get_state_for_site(site_name)
    if not state:
        return None
    sub = data["epic"][(data["epic"]["state"] == state)
                        & (data["epic"]["pathogen"] == label)]
    if sub.empty:
        return None
    sm = calculate_mmwr_smoothed_trend(sub, "date", "encounters")
    return sm if not sm.empty else None


def _panel_c_format_r(r, p):
    if np.isnan(r) or np.isnan(p):
        return ""
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    return f"{r:.2f}{stars}"


def _panel_c_nice_ylim(ax_t, disp):
    if disp is None or disp.empty:
        ax_t.set_ylim(-0.05, 1)
        ax_t.set_yticks([0])
        return
    vm = disp["smoothed_values"].max()
    if vm <= 0:
        ax_t.set_ylim(-0.05, 1)
        ax_t.set_yticks([0])
        return
    ax_t.set_ylim(-vm * 0.05, vm * 1.15)
    exp = np.floor(np.log10(vm))
    unit = 10 ** exp
    m = vm / unit
    step = 1 if m <= 2 else 2 if m <= 5 else 3
    ticks = [0]
    t = step * unit
    while t <= vm * 1.15:
        ticks.append(t)
        t += step * unit
    if len(ticks) > 3:
        ticks = [ticks[0], ticks[len(ticks) // 2], ticks[-1]]
    ax_t.set_yticks(ticks)
    fmt = mticker.ScalarFormatter(useMathText=False)
    fmt.set_scientific(True)
    fmt.set_powerlimits((0, 0))
    fmt.set_useOffset(False)
    ax_t.yaxis.set_major_formatter(fmt)


def _plot_panel_c(axes_2d, sites, data):
    """axes_2d: list of [ax for col in cols] for each site row.

    cols layout: SARS2-A_total, SARS2-A_Tobamovirus, RSV-A_total, RSV-A_Tobamovirus.
    """
    abundance = data["abundance"]
    all_dates = []
    for path_key, _ in _PANEL_C_PATHOGENS:
        taxids = PATHOGEN_CONFIG[path_key]["taxids"]
        for site_name in sites:
            sd = abundance[(abundance["site_name"] == site_name)
                            & (abundance["taxid"].isin(taxids))]["date"]
            if not sd.empty:
                all_dates.extend([sd.min(), sd.max()])
    if all_dates:
        gd_min, gd_max = min(all_dates), max(all_dates)
    else:
        gd_min = pd.Timestamp("2024-01-01")
        gd_max = pd.Timestamp("2026-01-01")
    buf = pd.Timedelta(days=14)
    xlim_lo, xlim_hi = gd_min - buf, gd_max + buf

    n_sites = len(sites)
    n_pathogens = len(_PANEL_C_PATHOGENS)
    n_norms = len(_PANEL_C_NORMS)
    last_row = n_sites - 1

    for row, site_name in enumerate(sites):
        site_color = get_site_color(site_name)
        for pcol, (path_key, _path_label) in enumerate(_PANEL_C_PATHOGENS):
            epic_sm = _panel_c_epic_smoothed(path_key, site_name, data)
            for ncol, (norm_col, _norm_label) in enumerate(_PANEL_C_NORMS):
                col = pcol * n_norms + ncol
                ax1 = axes_2d[row][col]
                ax2 = ax1.twinx()

                mgs_sm, display_min = _panel_c_mgs_smoothed(
                    path_key, site_name, norm_col, data)
                clip_lo = (max(pd.Timestamp(display_min), xlim_lo)
                            if display_min else xlim_lo)

                add_seasonal_shading(ax1, gd_min, gd_max)

                mgs_disp = pd.DataFrame()
                epic_disp = pd.DataFrame()
                if (mgs_sm is not None and epic_sm is not None
                        and not mgs_sm.empty and not epic_sm.empty):
                    md = pd.to_datetime(mgs_sm["date"])
                    cd = pd.to_datetime(epic_sm["date"])
                    os_ = max(md.min(), cd.min(), clip_lo)
                    oe_ = min(md.max(), cd.max(), xlim_hi)
                    if os_ <= oe_:
                        mgs_disp = mgs_sm[(md >= os_) & (md <= oe_)]
                        epic_disp = epic_sm[(cd >= os_) & (cd <= oe_)]

                if not mgs_disp.empty:
                    ax1.plot(pd.to_datetime(mgs_disp["date"]),
                              mgs_disp["smoothed_values"],
                              color=site_color, linewidth=1.8, alpha=0.95,
                              zorder=4)
                if not epic_disp.empty:
                    ax2.plot(pd.to_datetime(epic_disp["date"]),
                              epic_disp["smoothed_values"],
                              color=_PANEL_C_COMP_COLOR, linewidth=1.6,
                              linestyle="--", alpha=0.8, zorder=2)

                if mgs_sm is not None and epic_sm is not None:
                    merged = pd.merge(
                        mgs_sm[["mmwr_year", "mmwr_week", "smoothed_values"]]
                            .rename(columns={"smoothed_values": "mgs"}),
                        epic_sm[["mmwr_year", "mmwr_week", "smoothed_values"]]
                            .rename(columns={"smoothed_values": "comp"}),
                        on=["mmwr_year", "mmwr_week"], how="inner",
                    )
                    if len(merged) >= 3:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            r, p = spearmanr(merged["mgs"], merged["comp"])
                        rt = _panel_c_format_r(r, p)
                        if rt:
                            ax1.text(0.03, 0.93, rt, transform=ax1.transAxes,
                                      ha="left", va="top", fontsize=_TICK_FS,
                                      zorder=10,
                                      bbox=dict(facecolor="white",
                                                  edgecolor="none",
                                                  alpha=0.85,
                                                  pad=1.0))

                ax1.set_xlim(xlim_lo, xlim_hi)
                _panel_c_nice_ylim(ax1, mgs_disp)
                _panel_c_nice_ylim(ax2, epic_disp)
                ax1.tick_params(labelsize=_TICK_FS, width=0.6, length=3, pad=2)
                ax2.tick_params(labelsize=_TICK_FS, width=0.6, length=3, pad=2)
                ax1.yaxis.get_offset_text().set_fontsize(_TICK_FS)
                ax2.yaxis.get_offset_text().set_fontsize(_TICK_FS)
                ax1.spines["top"].set_visible(False)
                ax2.spines["top"].set_visible(False)
                for sp in list(ax1.spines.values()) + list(ax2.spines.values()):
                    sp.set_linewidth(0.4)

                if row == last_row:
                    format_date_axis(ax1, interval_months=8,
                                     date_format="%b %Y", labelsize=_TICK_FS)
                else:
                    ax1.set_xticklabels([])
                    ax1.tick_params(axis="x", length=0)
                ax1.tick_params(axis="y", colors="black")
                ax2.tick_params(axis="y", colors="black")


def run():
    init_plotting_style()
    fig = plt.figure(figsize=(20, 11.5))
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.0, 1.05], wspace=0.14,
        left=0.05, right=0.97, top=0.93, bottom=0.08,
    )
    # Left column: Panel A on top, Panel B below
    # Wrap the left column in an empty leading row so its top aligns with
    # Panel D's top (which also has an empty leading row in gs_d_outer)
    gs_left_outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0],
        height_ratios=[0.10, 1.0], hspace=0,
    )
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_left_outer[1],
        height_ratios=[2.0, 0.70], hspace=0.32,
    )
    # Top row of left column: Panel A (wide) | (scatter + legend group)
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_left[0],
        width_ratios=[2.3, 2.0], wspace=0.20,
    )
    ax_a = fig.add_subplot(gs_top[0])
    _plot_panel_a(ax_a)

    # Inner split for the scatter (Panel A2) and its legend
    gs_top_right = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_top[1],
        width_ratios=[1.0, 0.7], wspace=0.02,
    )
    gs_a2 = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_top_right[0], hspace=0.25,
    )
    ax_a2_top = fig.add_subplot(gs_a2[0])
    ax_a2_mid = fig.add_subplot(gs_a2[1], sharex=ax_a2_top, sharey=ax_a2_top)
    ax_a2_bot = fig.add_subplot(gs_a2[2], sharex=ax_a2_top, sharey=ax_a2_top)
    panel_a2_handles = _plot_panel_a2([ax_a2_top, ax_a2_mid, ax_a2_bot])

    # Legend axis (invisible) — provides a positioning slot for the legend
    ax_legend = fig.add_subplot(gs_top_right[1])
    ax_legend.axis("off")

    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_left[1], wspace=0.08,
    )
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharey=ax_b1)
    ax_b3 = fig.add_subplot(gs_b[2], sharey=ax_b1)
    _plot_panel_b([ax_b1, ax_b2, ax_b3])

    # Gray bar behind Panel B pathogen titles
    fig_w_in_b, fig_h_in_b = fig.get_size_inches()
    b_bar_h = 0.36 / fig_h_in_b
    for ax_b in (ax_b1, ax_b2, ax_b3):
        bb = ax_b.get_position()
        # Place the gray strip just above the axes top spine
        y0 = bb.y1 + 0.004
        fig.patches.append(Rectangle(
            (bb.x0, y0),
            bb.x1 - bb.x0, b_bar_h,
            transform=fig.transFigure, facecolor="#DDDDDD",
            edgecolor="none", clip_on=False,
        ))
        fig.text((bb.x0 + bb.x1) / 2, y0 + b_bar_h / 2,
                  getattr(ax_b, "_panel_b_title", ""),
                  ha="center", va="center",
                  fontsize=FONT_SIZE_BASE + 4)

    # Right column: Panel C — 5 site rows × 4 cols (2 pathogen × 2 norm)
    sites = list(HIGHLIGHT_SITES)
    n_rows = len(sites)
    n_cols = len(_PANEL_C_PATHOGENS) * len(_PANEL_C_NORMS)
    # Wrap Panel D in a 2-row gridspec to push it down slightly so its
    # pathogen header bar lines up with Panel A's title row
    gs_d_outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1],
        height_ratios=[0.22, 1.0], hspace=0,
    )
    gs_c = gridspec.GridSpecFromSubplotSpec(
        n_rows, n_cols, subplot_spec=gs_d_outer[1],
        hspace=0.55, wspace=0.32,
    )
    axes_2d = [[fig.add_subplot(gs_c[r, c]) for c in range(n_cols)]
                for r in range(n_rows)]
    data = _panel_c_load_data()
    _plot_panel_c(axes_2d, sites, data)

    # Column headers (norm labels) + pathogen group bars
    bbox_c = gs_c.get_grid_positions(fig)
    bottoms, tops, lefts, rights = bbox_c

    # Geometry for surrounding gray frame.
    fig_w_in, fig_h_in = fig.get_size_inches()
    bar_thickness_in = 0.30
    bar_h = bar_thickness_in / fig_h_in
    top_y = tops[0]
    col_title_y = top_y + 0.055
    bar_y = top_y + 0.075  # pathogen-group bar
    bar_top = bar_y + bar_h
    y1_label_x = lefts[0] - 0.028  # white, left of leftmost subplot
    plot_y_lo = bottoms[-1]
    plot_y_hi = top_y

    # 1) Norm column titles
    for col in range(n_cols):
        _, norm_label = _PANEL_C_NORMS[col % len(_PANEL_C_NORMS)]
        fig.text((lefts[col] + rights[col]) / 2, col_title_y,
                  norm_label, ha="center", va="bottom",
                  fontsize=FONT_SIZE_BASE)

    # 2) Pathogen group bar — one segment per pathogen with a small split
    #    between them (no longer one continuous strip)
    for pcol, (_path_key, path_label) in enumerate(_PANEL_C_PATHOGENS):
        c_lo = pcol * len(_PANEL_C_NORMS)
        c_hi = c_lo + len(_PANEL_C_NORMS) - 1
        x0 = lefts[c_lo]
        x1 = rights[c_hi]
        fig.patches.append(Rectangle(
            (x0, bar_y), x1 - x0, bar_h,
            transform=fig.transFigure, facecolor="#DDDDDD",
            edgecolor="none", clip_on=False))
        fig.text((x0 + x1) / 2, bar_y + bar_h / 2,
                  path_label, ha="center", va="center",
                  fontsize=FONT_SIZE_BASE + 3)

    # 3) Site labels — horizontal text above each row's leftmost subplot
    for r, site_name in enumerate(sites):
        ax_first = axes_2d[r][0]
        ax_first.set_title(
            HIGHLIGHT_LABEL_BY_SITE.get(site_name, site_name),
            fontsize=FONT_SIZE_BASE + 1, loc="left", pad=10,
        )

    # 4) y1 axis label (white background, left of leftmost subplot)
    fig.text(y1_label_x, (plot_y_lo + plot_y_hi) / 2,
              "Wastewater metagenomic sequencing",
              ha="center", va="center",
              fontsize=FONT_SIZE_BASE + 4, rotation=90)

    # 5) y2 axis label (Epic Cosmos clinical encounters) on the right edge of Panel C
    y2_label_x = rights[-1] + 0.024
    fig.text(y2_label_x, (plot_y_lo + plot_y_hi) / 2,
              "Epic Cosmos clinical encounters",
              ha="center", va="center",
              fontsize=FONT_SIZE_BASE + 4, rotation=270)

    # Panel D legend (below date labels): MGS solid + Epic dashed
    legend_y = bottoms[-1] - 0.140
    legend_handles = [
        Line2D([0], [0], color="#333333", lw=1.8,
                linestyle="-",
                label="Wastewater metagenomic sequencing"),
        Line2D([0], [0], color=_PANEL_C_COMP_COLOR, lw=1.6,
                linestyle="--", label="Epic Cosmos clinical encounters"),
    ]
    fig.legend(handles=legend_handles,
                loc="lower center", bbox_to_anchor=(0.76, legend_y),
                fontsize=FONT_SIZE_BASE + 3, frameon=False, ncol=2,
                handlelength=1.6, handletextpad=0.6, columnspacing=2.0)

    # Panel labels
    label_kw = dict(fontsize=FONT_SIZE_LARGE + 2, fontweight="bold",
                     ha="left", va="top")
    pa_bbox = ax_a.get_position()
    pa2_bbox = ax_a2_top.get_position()
    pb_bbox = ax_b1.get_position()
    fig.text(pa_bbox.x0 - 0.040, pa_bbox.y1 + 0.034, "a", **label_kw)
    fig.text(pa2_bbox.x0 - 0.032, pa2_bbox.y1 + 0.026, "b", **label_kw)
    fig.text(pb_bbox.x0 - 0.040, pb_bbox.y1 + 0.022, "c", **label_kw)
    fig.text(y1_label_x - 0.012, bar_top + 0.005, "d", **label_kw)

    # Panel A2 legend (no separate panel label — belongs with Panel B)
    ax_legend.legend(
        handles=panel_a2_handles,
        loc="upper left", bbox_to_anchor=(0.0, 1.0),
        frameon=False, fontsize=FONT_SIZE_BASE, ncol=1,
        handletextpad=0.5, labelspacing=0.45,
        title="Pathogen", title_fontsize=FONT_SIZE_BASE,
    )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT, dpi=300, bbox_inches="tight")
    print(f"Wrote {_OUT}")
    return {"normalization_summary": fig}


if __name__ == "__main__":
    result = run()
    plt.close(result["normalization_summary"])
