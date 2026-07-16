#!/usr/bin/env python
"""
SI Figure: Comparison signal abundance over time.

Two major rows of pathogens (5 pathogens each) × three source
sub-rows (WW-PCR, Epic clinical encounters, NHSN hospital admissions).
Each row shares a common time x-axis. Within each cell we plot the
MMWR-smoothed comparison time series for every contributing site
(WW-PCR sub-row, colored by site) or state (clinical sub-rows, colored
by state). Each line is drawn twice: once in light grey across the
full available period, and once in color over the date window where
WW-MGS data exists for the corresponding site/state and pathogen. The
colored portion is the data that actually feeds into the WW-MGS vs.
comparison correlation estimates, so its visual amplitude and
smoothness convey how much noise the comparison signal contributes on
top of any MGS-side variability.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import (
    init_plotting_style,
    get_site_color,
    get_state_color,
    get_state_for_site,
    FONT_SIZE_BASE,
    FONT_SIZE_SMALL,
    FONT_SIZE_LARGE,
    LINE_WIDTH,
    LINE_WIDTH_THIN,
    save_figure,
)
from smoothing import smooth_for_source
from data_loaders import (
    load_abundance,
    load_nwss_pcr,
    load_wwscan_pcr,
    load_epic_clinical,
    load_nhsn_clinical,
)

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"
TABLES_DIR = Path(__file__).parent.parent / "tables"


def _load_inclusion_index():
    """Return {(source, pathogen_label): set(site_name)} of manuscript-included
    entries, parsed from tables/normalization_correlations.tsv. Pathogen labels
    here match the per-source labels used in that table (e.g. "Norovirus GII"
    for source="pcr", "Norovirus" for source="epic"). Returns None if the
    correlation table doesn't exist (no filtering will be applied)."""
    path = TABLES_DIR / "normalization_correlations.tsv"
    if not path.exists():
        return None
    df = pd.read_csv(path, sep="\t")
    df = df[df["include"].astype(bool)]
    out = {}
    for (src, pat), grp in df.groupby(["source", "pathogen"]):
        out[(src, pat)] = set(grp["site_name"].unique())
    return out

# Pathogen columns (canonical order + combined influenza).
PATHOGEN_COLUMNS = [
    "SARS-CoV-2",
    "Influenza A",
    "Influenza B",
    "Influenza (combined)",
    "RSV",
    "HMPV",
    "Norovirus",
    "Rotavirus",
    "Enterovirus D68",
]

# WW-PCR labels per source (WW-SCAN preferred; NWSS fallback).
PCR_PATHOGEN_MAP = {
    "SARS-CoV-2": "SARS-CoV-2",
    "Influenza A": "Influenza A",
    "Influenza B": "Influenza B",
    "RSV": "RSV",
    "HMPV": "HMPV",
    "Norovirus": "Norovirus GII",
    "Rotavirus": "Rotavirus",
    "Enterovirus D68": "Enterovirus D68",
}

EPIC_PATHOGEN_MAP = {
    "SARS-CoV-2": "SARS-CoV-2",
    "Influenza A": "Influenza A",
    "Influenza B": "Influenza B",
    "Influenza (combined)": "Influenza (combined)",
    "RSV": "RSV",
    "HMPV": "HMPV",
    "Norovirus": "Norovirus",
    "Rotavirus": "Rotavirus",
    # Adenovirus F deliberately omitted: Epic only has genus-level
    # ICD-10 ("Adenovirus") which is not used for correlations in the
    # manuscript (see compute_correlations.PATHOGEN_SOURCES).
}

NHSN_PATHOGEN_MAP = {
    "SARS-CoV-2": "SARS-CoV-2",
    "Influenza (combined)": "Influenza (combined)",
    "RSV": "RSV",
}

# Abundance pathogens that define the MGS-overlap window for each column.
MGS_PATHOGEN_MAP = {
    "SARS-CoV-2": ["SARS-CoV-2"],
    "Influenza A": ["Influenza A"],
    "Influenza B": ["Influenza B"],
    "Influenza (combined)": ["Influenza A", "Influenza B"],
    "RSV": ["RSV"],
    "HMPV": ["HMPV"],
    "Norovirus": ["Norovirus", "Norovirus GII"],
    "Rotavirus": ["Rotavirus"],
    "Enterovirus D68": ["Enterovirus D68"],
}

# States with sites in the analysis.
ANALYSIS_STATES = ["California", "Florida", "Idaho", "Illinois", "Iowa",
                   "Massachusetts", "Missouri", "Oklahoma"]

ROW_LABELS = [
    "Wastewater PCR\n(concentration, per site)",
    "Epic Cosmos\nclinical encounters (per state)",
    "NHSN HRD\nhospital admissions (per state)",
]


def _smooth(df, value_col, source="pcr"):
    """Smooth a per-sample series with the kernel appropriate to
    ``source`` (looked up in ``smoothing.SOURCE_KERNELS``), returning a
    chronologically sorted frame. Preserves the sort-by-date /
    reset-index convention this script relies on for drawing."""
    s = smooth_for_source(df, "date", value_col, source)
    if s is None:
        return None
    return s.sort_values("date").reset_index(drop=True)


def _mgs_window_for_site(abundance, mgs_pathogens, site_name):
    df = abundance[abundance["pathogen"].isin(mgs_pathogens)
                   & (abundance["site_name"] == site_name)]
    if df.empty:
        return None, None
    return df["date"].min(), df["date"].max()


def _mgs_window_for_state(abundance, mgs_pathogens, state):
    df = abundance[abundance["pathogen"].isin(mgs_pathogens)]
    df = df[df["site_name"].map(get_state_for_site) == state]
    if df.empty:
        return None, None
    return df["date"].min(), df["date"].max()


def _draw_line(ax, dates, values, color, lo, hi, lw=LINE_WIDTH_THIN):
    """Plot full series in grey and re-draw the MGS-overlap portion in color."""
    d = pd.to_datetime(dates).values
    v = np.asarray(values, dtype=float)
    ax.plot(d, v, color="#bbbbbb", linewidth=lw * 0.7, alpha=0.55, zorder=1)
    if lo is None or hi is None:
        return
    in_win = (d >= np.datetime64(pd.Timestamp(lo))) & (
        d <= np.datetime64(pd.Timestamp(hi)))
    if not in_win.any():
        return
    v_masked = np.where(in_win, v, np.nan)
    ax.plot(d, v_masked, color=color, linewidth=lw, alpha=0.9, zorder=3)


def _build_pcr_series(wwscan, nwss, fig_pathogen):
    """Per-site smoothed PCR series: prefer WW-SCAN, fallback to NWSS."""
    pcr_label = PCR_PATHOGEN_MAP.get(fig_pathogen)
    if pcr_label is None:
        return {}

    out = {}
    if not wwscan.empty:
        ww_p = wwscan[wwscan["pathogen"] == pcr_label]
        for site in ww_p["site_name"].unique():
            sm = _smooth(ww_p[ww_p["site_name"] == site], "concentration")
            if sm is not None:
                out[site] = sm

    if not nwss.empty:
        nw_p = nwss[nwss["pathogen"] == pcr_label]
        for site in nw_p["site_name"].unique():
            if site in out:
                continue
            sm = _smooth(nw_p[nw_p["site_name"] == site], "pcr_conc_raw")
            if sm is not None:
                out[site] = sm
    return out


def _build_clinical_series(clinical, fig_pathogen, source):
    pmap = EPIC_PATHOGEN_MAP if source == "epic" else NHSN_PATHOGEN_MAP
    label = pmap.get(fig_pathogen)
    if label is None:
        return {}
    val_col = "encounters" if source == "epic" else "admissions"
    df = clinical[clinical["pathogen"] == label]
    out = {}
    for state in ANALYSIS_STATES:
        s = df[df["state"] == state]
        if s.empty:
            continue
        sm = _smooth(s, val_col, source=source)
        if sm is not None:
            out[state] = sm
    return out


def _format_empty(ax):
    """Render an empty panel as pure whitespace (no spines, ticks, or text)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="both", which="both", length=0,
                   labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")


def _human_readable(x, pos):
    """Format clinical y-axis values: 1, 10, 100, 1k, 10k, 100k, 1M ..."""
    if x <= 0 or not np.isfinite(x):
        return ""
    if x < 1000:
        return f"{int(round(x))}"
    if x < 1_000_000:
        v = x / 1000
        return f"{int(round(v))}k" if abs(v - round(v)) < 1e-6 else f"{v:.1f}k"
    v = x / 1_000_000
    return f"{int(round(v))}M" if abs(v - round(v)) < 1e-6 else f"{v:.1f}M"


# Visual layout: pathogens are split into 2 chunks of 5, stacked vertically.
PATHOGEN_CHUNKS = [PATHOGEN_COLUMNS[:5], PATHOGEN_COLUMNS[5:]]
SOURCES = ["pcr", "epic", "nhsn"]


def plot_si_comparison_signal_abundance(save_path=None):
    abundance = load_abundance()
    nwss = load_nwss_pcr()
    wwscan = load_wwscan_pcr()
    epic = load_epic_clinical()
    nhsn = load_nhsn_clinical()

    cols_per_chunk = max(len(c) for c in PATHOGEN_CHUNKS)

    # Pre-compute series.
    pcr_series = {p: _build_pcr_series(wwscan, nwss, p) for p in PATHOGEN_COLUMNS}
    epic_series = {p: _build_clinical_series(epic, p, "epic") for p in PATHOGEN_COLUMNS}
    nhsn_series = {p: _build_clinical_series(nhsn, p, "nhsn") for p in PATHOGEN_COLUMNS}
    series_by_source = {"pcr": pcr_series, "epic": epic_series, "nhsn": nhsn_series}

    # Drop sites/states without a corresponding MGS-overlap window, then
    # filter out (site/state, pathogen, source) entries that the manuscript's
    # correlation pipeline excludes (n_weeks < MIN_OVERLAP_WEEKS, constant
    # comparison signal, etc.). This keeps the figure aligned with the
    # data that actually feeds the reported Spearman R statistics.
    inclusion = _load_inclusion_index()

    def _included_sites(source, fig_pathogen):
        if inclusion is None:
            return None
        pat_map = {"pcr": PCR_PATHOGEN_MAP, "epic": EPIC_PATHOGEN_MAP,
                   "nhsn": NHSN_PATHOGEN_MAP}[source]
        pat = pat_map.get(fig_pathogen)
        if pat is None:
            return set()
        return inclusion.get((source, pat), set())

    for p in PATHOGEN_COLUMNS:
        mgs_pathogens = MGS_PATHOGEN_MAP[p]
        pcr_keep = _included_sites("pcr", p)
        epic_keep_sites = _included_sites("epic", p)
        nhsn_keep_sites = _included_sites("nhsn", p)
        epic_keep_states = (
            None if epic_keep_sites is None
            else {get_state_for_site(s) for s in epic_keep_sites if s})
        nhsn_keep_states = (
            None if nhsn_keep_sites is None
            else {get_state_for_site(s) for s in nhsn_keep_sites if s})

        pcr_series[p] = {
            s: sm for s, sm in pcr_series[p].items()
            if _mgs_window_for_site(abundance, mgs_pathogens, s)[0] is not None
            and (pcr_keep is None or s in pcr_keep)
        }
        epic_series[p] = {
            st: sm for st, sm in epic_series[p].items()
            if _mgs_window_for_state(abundance, mgs_pathogens, st)[0] is not None
            and (epic_keep_states is None or st in epic_keep_states)
        }
        nhsn_series[p] = {
            st: sm for st, sm in nhsn_series[p].items()
            if _mgs_window_for_state(abundance, mgs_pathogens, st)[0] is not None
            and (nhsn_keep_states is None or st in nhsn_keep_states)
        }

    # Per-chunk source list: only include a sub-row if at least one pathogen
    # in that chunk has any data for that source.
    chunk_sources = []
    for chunk in PATHOGEN_CHUNKS:
        srcs = [s for s in SOURCES
                if any(series_by_source[s].get(p) for p in chunk)]
        chunk_sources.append(srcs)
    total_sub_rows = sum(len(s) for s in chunk_sources)

    # Shared y-limits per source: pool the smoothed values across every
    # site/state and every pathogen for that source, so the absolute
    # abundance level is comparable cell-to-cell.
    y_bounds = {}
    for source, ser_by_path in series_by_source.items():
        vals = []
        for sm_dict in ser_by_path.values():
            for sm in sm_dict.values():
                v = sm["smoothed_values"].to_numpy()
                v = v[np.isfinite(v) & (v > 0)]
                if len(v):
                    vals.append(v)
        if not vals:
            continue
        all_vals = np.concatenate(vals)
        # 1st/99th percentile clamps stop a single zero-floor or spike from
        # forcing 6+ orders of magnitude on the log axis.
        lo_v = max(np.percentile(all_vals, 1.0), all_vals.min())
        hi_v = np.percentile(all_vals, 99.5)
        # Pad a half-decade for breathing room on log scale.
        y_bounds[source] = (lo_v / np.sqrt(10), hi_v * np.sqrt(10))

    # Figure scaffolding (height scales with number of sub-rows).
    fig = plt.figure(figsize=(2.9 * cols_per_chunk + 3.6,
                              2.4 * total_sub_rows + 1.7))
    gs = GridSpec(
        total_sub_rows, cols_per_chunk, figure=fig,
        hspace=0.38, wspace=0.32,
        left=0.090, right=0.79, top=0.95, bottom=0.06,
    )

    # Map (chunk_idx, src_idx_within_chunk) → absolute sub-row index.
    sub_row_by_chunk_src = {}
    abs_row = 0
    for ci, srcs in enumerate(chunk_sources):
        for sj, _src in enumerate(srcs):
            sub_row_by_chunk_src[(ci, sj)] = abs_row
            abs_row += 1

    # Build axes (one global sharex group across all panels).
    axes = {}
    sharex_master = None
    for (ci, sj), sr in sub_row_by_chunk_src.items():
        pathogens = PATHOGEN_CHUNKS[ci]
        for c in range(cols_per_chunk):
            kwargs = {} if sharex_master is None else {"sharex": sharex_master}
            ax = fig.add_subplot(gs[sr, c], **kwargs)
            if sharex_master is None:
                sharex_master = ax
            axes[(sr, c)] = ax
            if c >= len(pathogens):
                ax.axis("off")

    # Track source for each axis so we can apply shared y-limits later.
    ax_source = {}
    empty_axes = set()

    # Render each cell.
    for ci, srcs in enumerate(chunk_sources):
        pathogens = PATHOGEN_CHUNKS[ci]
        for sj, source in enumerate(srcs):
            sr = sub_row_by_chunk_src[(ci, sj)]
            for c in range(cols_per_chunk):
                if c >= len(pathogens):
                    continue
                ax = axes[(sr, c)]
                fig_path = pathogens[c]
                series_for_path = series_by_source[source].get(fig_path, {})

                # Pathogen title above the top sub-row of the chunk.
                if sj == 0:
                    ax.set_title(fig_path, fontsize=FONT_SIZE_BASE + 2, pad=4)

                if not series_for_path:
                    _format_empty(ax)
                    empty_axes.add((sr, c))
                    continue

                mgs_pathogens = MGS_PATHOGEN_MAP[fig_path]
                for key, sm in series_for_path.items():
                    if source == "pcr":
                        color = get_site_color(key)
                        lo, hi = _mgs_window_for_site(abundance, mgs_pathogens, key)
                    else:
                        color = get_state_color(key)
                        lo, hi = _mgs_window_for_state(abundance, mgs_pathogens, key)
                    _draw_line(ax, sm["date"], sm["smoothed_values"],
                               color, lo, hi)

                ax.set_yscale("log")
                ax.tick_params(axis="y", labelsize=FONT_SIZE_BASE - 1)
                if source in ("epic", "nhsn"):
                    ax.yaxis.set_major_formatter(FuncFormatter(_human_readable))
                ax_source[(sr, c)] = source

                if c == 0:
                    ax.set_ylabel(ROW_LABELS[SOURCES.index(source)],
                                  fontsize=FONT_SIZE_BASE + 1,
                                  labelpad=4)

    # Apply shared y-limits per source.
    for (sr, c), source in ax_source.items():
        if source in y_bounds:
            axes[(sr, c)].set_ylim(*y_bounds[source])

    # X-range: pad MGS-overlap union by 180 days on each side.
    x_min, x_max = None, None
    for source, finder in [
        ("pcr", _mgs_window_for_site),
        ("epic", _mgs_window_for_state),
        ("nhsn", _mgs_window_for_state),
    ]:
        for fig_path, mp in series_by_source[source].items():
            mgs_pathogens = MGS_PATHOGEN_MAP[fig_path]
            for key in mp:
                lo, hi = finder(abundance, mgs_pathogens, key)
                if lo is None:
                    continue
                lo_ts, hi_ts = pd.Timestamp(lo), pd.Timestamp(hi)
                x_min = lo_ts if x_min is None else min(x_min, lo_ts)
                x_max = hi_ts if x_max is None else max(x_max, hi_ts)
    if x_min is None or x_max is None:
        x_min = pd.Timestamp("2023-01-01")
        x_max = pd.Timestamp("2026-01-01")
    pad = pd.Timedelta(days=180)
    x_lo, x_hi = x_min - pad, x_max + pad

    # X-axis formatting: tick labels only at the bottom sub-row of each chunk.
    # Empty panels are left as pure whitespace.
    chunk_bottom_rows = {
        sub_row_by_chunk_src[(ci, len(srcs) - 1)]
        for ci, srcs in enumerate(chunk_sources)
    }
    for (sr, c), ax in axes.items():
        if not ax.get_visible() or (sr, c) in empty_axes:
            continue
        ax.set_xlim(x_lo, x_hi)
        # Year-level ticks (no rotation) — distinct from plot_config's
        # format_date_axis which targets month-level ticks for narrower panels.
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if sr in chunk_bottom_rows:
            ax.tick_params(axis="x", labelsize=FONT_SIZE_BASE - 1, rotation=0)
        else:
            plt.setp(ax.get_xticklabels(), visible=False)

    # Legends: state legend (clinical), site legend (PCR), and a small
    # reference legend (grey vs colored). All in the right-side gutter.
    states_used = set()
    for ser in list(epic_series.values()) + list(nhsn_series.values()):
        states_used.update(ser.keys())
    state_handles = [
        Line2D([0], [0], color=get_state_color(s), lw=2.5, label=s)
        for s in ANALYSIS_STATES if s in states_used
    ]

    sites_used = set()
    for ser in pcr_series.values():
        sites_used.update(ser.keys())
    sites_sorted = sorted(
        sites_used, key=lambda s: (get_state_for_site(s) or "ZZZ", s))
    site_handles = [
        Line2D([0], [0], color=get_site_color(s), lw=2.5, label=s)
        for s in sites_sorted
    ]

    if site_handles:
        fig.legend(
            handles=site_handles, title="WW-PCR sites",
            loc="upper left", bbox_to_anchor=(0.80, 0.95),
            fontsize=FONT_SIZE_BASE - 1,
            title_fontsize=FONT_SIZE_BASE + 1,
            frameon=False, handlelength=1.5,
            labelspacing=0.35, borderaxespad=0.0,
        )
    if state_handles:
        fig.legend(
            handles=state_handles, title="States (clinical)",
            loc="upper left", bbox_to_anchor=(0.80, 0.42),
            fontsize=FONT_SIZE_BASE - 1,
            title_fontsize=FONT_SIZE_BASE + 1,
            frameon=False, handlelength=1.5,
            labelspacing=0.35, borderaxespad=0.0,
        )

    ref_handles = [
        Line2D([0], [0], color="#bbbbbb", lw=1.5,
               label="Full comparison series"),
        Line2D([0], [0], color="#444444", lw=2.5,
               label="Overlapping WW-MGS period"),
    ]
    fig.legend(
        handles=ref_handles, loc="lower left",
        bbox_to_anchor=(0.80, 0.07),
        fontsize=FONT_SIZE_BASE - 1,
        frameon=False, handlelength=1.5,
        labelspacing=0.35, borderaxespad=0.0,
    )

    if save_path is None:
        save_path = FIGURES_DIR / "si_comparison_signal_abundance.png"
    save_figure(fig, save_path)
    return fig


def run():
    return {
        "si_comparison_signal_abundance": plot_si_comparison_signal_abundance(),
    }


if __name__ == "__main__":
    plot_si_comparison_signal_abundance()
