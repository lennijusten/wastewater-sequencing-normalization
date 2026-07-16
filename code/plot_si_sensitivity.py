#!/usr/bin/env python
"""SI figure: sensitivity of the headline ΔR endpoint to analysis knobs.

3×3 grid of panels, one row per comparison source (WW-PCR, Epic Cosmos,
NHSN).

  Column a — Smoothing window {1, 3, 5, 7} MMWR weeks. Window=1 is
             unsmoothed.
  Column b — Minimum comparison-side non-zero weeks {5, 10, 15}.
  Column c — Minimum total overlapping MMWR weeks {5, 10, 15}.

Within each subplot, one line per pathogen tracks median ΔR for A_Tobamovirus
across the sweep. Marker size encodes the number of sites contributing
to each median (larger marker = more sites).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_config import init_plotting_style, DPI
from compute_correlations import load_correlations
from compute_summary_stats import compute_from_corr
from sensitivity_smoothing_window import _run_window

init_plotting_style()

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

_F_PANEL = 38
_F_TITLE = 28
_F_LABEL = 24
_F_TICK = 22
_F_LEGEND = 20

WINDOWS = [1, 3, 5, 7]
NONZERO_THRESHOLDS = [0, 2, 5, 10, 15]
OVERLAP_THRESHOLDS = [5, 10, 15]


def _marker_size_for_n(n):
    """Linear-in-n marker radius so a 1-site change is visible."""
    n = float(n) if pd.notna(n) else 0
    return 3.0 + 0.7 * max(n, 0)


SOURCE_ORDER = [
    ("pcr",  "WW-PCR"),
    ("epic", "Epic Cosmos"),
    ("nhsn", "NHSN HRD"),
]

HEADLINE_NORM = "tobamovirus"  # A_Tobamovirus — manuscript's headline normalization

PATHOGEN_ORDER = [
    "SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)",
    "RSV", "HMPV", "Norovirus", "Rotavirus", "Enterovirus D68",
]
PATHOGEN_DISPLAY = {"Enterovirus D68": "EV-D68",
                    "Influenza (combined)": "Flu A+B"}

# 9 distinct hues spanning the pathogen list; consistent ordering with
# main-text figures. Colorblind-safe Wong-style palette.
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
_GRID_KW = dict(alpha=0.4, linewidth=0.7, color="#BBBBBB", zorder=0)


def _extract_headline(summary):
    """Return long DataFrame: (pathogen, source, median_delta_r) for the
    A_Tobamovirus row of a summary-stats table."""
    sub = summary[summary["normalization"] == HEADLINE_NORM][
        ["pathogen", "source", "median_delta_r", "n_sites"]].copy()
    return sub


_SMOOTHING_CACHE = (Path(__file__).resolve().parent.parent
                    / "tables" / "sensitivity_smoothing_window_wide.tsv")


def _sweep_smoothing(use_cache=True):
    """Collect headline median ΔR per window. Reads the cached wide table
    from sensitivity_smoothing_window.py if present (fast); falls back to
    rerunning compute_all_correlations() once per window otherwise."""
    if use_cache and _SMOOTHING_CACHE.exists():
        print(f"  reading cached {_SMOOTHING_CACHE.name}")
        return _load_smoothing_from_cache()
    rows = []
    for w in WINDOWS:
        print(f"  smoothing window = {w}")
        _, summary = _run_window(w)
        h = _extract_headline(summary)
        h["sweep"] = w
        rows.append(h)
    return pd.concat(rows, ignore_index=True)


def _load_smoothing_from_cache():
    """Parse the two-row-header wide table into the long format
    ``_extract_headline`` would produce."""
    # Skip the merged "N-week smoothing" header row; keep the metric row.
    df = pd.read_csv(_SMOOTHING_CACHE, sep="\t", skiprows=1)
    df = df.rename(columns={
        "Pathogen": "pathogen", "Source": "source",
        "Normalization": "normalization",
    })

    # A_Tobamovirus rows only; align source names with internal keys.
    df = df[df["normalization"].str.strip() == "A_Tobamovirus"].copy()
    source_map = {
        "Wastewater PCR": "pcr",
        "Epic Cosmos clinical encounters": "epic",
        "NHSN HRD hospital admissions": "nhsn",
    }
    df["source"] = df["source"].map(source_map)
    pathogen_unmap = {"EV-D68": "Enterovirus D68"}
    df["pathogen"] = df["pathogen"].map(lambda p: pathogen_unmap.get(p, p))
    df["pathogen"] = df["pathogen"].replace({"Flu A+B": "Influenza (combined)"})

    # The duplicated "Median ΔR" columns get a numeric suffix from pandas
    # (Median ΔR, Median ΔR.1, ...). Order matches WINDOWS.
    median_cols = [c for c in df.columns if c.startswith("Median ΔR")]
    improved_cols = [c for c in df.columns if c.startswith("Improved")]
    assert len(median_cols) == len(WINDOWS), \
        f"Cache has {len(median_cols)} median ΔR columns, expected {len(WINDOWS)}"

    long_rows = []
    for _, r in df.iterrows():
        for w, mcol, icol in zip(WINDOWS, median_cols, improved_cols):
            dr = r[mcol]
            n_sites = np.nan
            imp = r[icol] if pd.notna(r[icol]) else ""
            imp = str(imp).strip()
            if "/" in imp:
                n_sites = float(imp.split("/")[1])
            try:
                dr_val = float(str(dr).strip()) if pd.notna(dr) else np.nan
            except ValueError:
                dr_val = np.nan
            long_rows.append({
                "pathogen": r["pathogen"], "source": r["source"],
                "median_delta_r": dr_val, "n_sites": n_sites,
                "sweep": w,
            })
    return pd.DataFrame(long_rows)


def _sweep_nonzero_weeks():
    """Apply comp_nonzero_weeks thresholds to the full correlation table
    while holding the other two headline criteria fixed (n_weeks and
    mgs_nonzero_weeks). Bypasses the include flag so k=0 surfaces the
    pre-floor state on the comp side."""
    from smoothing import MIN_OVERLAP_WEEKS
    from compute_correlations import MIN_NONZERO_WEEKS
    corr = load_correlations(included_only=False)
    corr = corr[corr["spearman_r"].notna()
                & (corr["n_weeks"] >= MIN_OVERLAP_WEEKS)
                & (corr["mgs_nonzero_weeks"] >= MIN_NONZERO_WEEKS)].copy()
    rows = []
    for k in NONZERO_THRESHOLDS:
        sub = corr[corr["comp_nonzero_weeks"] >= k]
        summ = compute_from_corr(sub)
        h = _extract_headline(summ)
        h["sweep"] = k
        rows.append(h)
    return pd.concat(rows, ignore_index=True)


def _sweep_overlap_weeks():
    """Apply n_weeks (total overlap, zero or non-zero) thresholds to the
    full correlation table, holding the headline non-zero-weeks floors
    fixed (both sides), and collect headline median ΔR at each."""
    from compute_correlations import MIN_NONZERO_WEEKS
    corr = load_correlations(included_only=False)
    corr = corr[corr["spearman_r"].notna()
                & (corr["comp_nonzero_weeks"] >= MIN_NONZERO_WEEKS)
                & (corr["mgs_nonzero_weeks"] >= MIN_NONZERO_WEEKS)].copy()
    rows = []
    for k in OVERLAP_THRESHOLDS:
        sub = corr[corr["n_weeks"] >= k]
        summ = compute_from_corr(sub)
        h = _extract_headline(summ)
        h["sweep"] = k
        rows.append(h)
    return pd.concat(rows, ignore_index=True)


def _plot_sweep(ax, long_df, source_key, sweep_values, xlabel, ylabel, title):
    """Render one subplot: median ΔR per pathogen for a single source,
    across a sweep dimension. Marker size encodes n_sites."""
    sub_src = long_df[long_df["source"] == source_key]
    for pathogen in PATHOGEN_ORDER:
        sub = sub_src[sub_src["pathogen"] == pathogen].sort_values("sweep")
        if sub.empty:
            continue
        color = PATHOGEN_COLORS[pathogen]
        ax.plot(sub["sweep"], sub["median_delta_r"],
                color=color, linestyle="-", linewidth=1.4,
                alpha=0.85, zorder=2)
        sizes = [_marker_size_for_n(n) for n in sub["n_sites"]]
        ax.scatter(sub["sweep"], sub["median_delta_r"],
                   s=[s ** 2 for s in sizes],
                   color=color, alpha=0.9, edgecolors="white",
                   linewidths=0.6, zorder=3)

    ax.axhline(0, color="#666666", linewidth=0.8, linestyle="-", zorder=1)
    ax.set_xticks(sweep_values)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=_F_LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=_F_LABEL)
    if title:
        ax.set_title(title, fontsize=_F_TITLE, pad=10)
    ax.tick_params(labelsize=_F_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(**_GRID_KW)
    ax.set_axisbelow(True)


def _build_legend(fig):
    """Fig-level legends: pathogen colours and marker-size encoding."""
    pathogen_handles = [
        Line2D([0], [0], color=PATHOGEN_COLORS[p], linestyle="-",
               linewidth=2.4, marker="o", markersize=7,
               label=PATHOGEN_DISPLAY.get(p, p))
        for p in PATHOGEN_ORDER
    ]
    fig.legend(handles=pathogen_handles,
               loc="lower center", bbox_to_anchor=(0.36, 0.005),
               ncol=5, frameon=False, fontsize=_F_LEGEND,
               handlelength=1.8, columnspacing=1.6, handletextpad=0.4,
               title="Pathogen", title_fontsize=_F_LEGEND)

    size_handles = [
        Line2D([0], [0], color="#666666", linestyle="",
               marker="o", markersize=_marker_size_for_n(n),
               markeredgecolor="white", markeredgewidth=0.6,
               label=f"n = {n}")
        for n in (1, 10, 25)
    ]
    fig.legend(handles=size_handles,
               loc="lower right", bbox_to_anchor=(0.98, 0.005),
               ncol=3, frameon=False, fontsize=_F_LEGEND,
               handlelength=1.6, columnspacing=1.8, handletextpad=0.6,
               title="Sites contributing to median",
               title_fontsize=_F_LEGEND)


def plot(save_path=None):
    print("Building smoothing-window sweep:")
    smoothing_long = _sweep_smoothing()
    print("Building comp-nonzero-weeks sweep:")
    nonzero_long = _sweep_nonzero_weeks()
    print("Building min-overlap-weeks sweep:")
    overlap_long = _sweep_overlap_weeks()

    sweeps = [
        ("smoothing", smoothing_long, WINDOWS,
         "Smoothing window (MMWR weeks)", "Smoothing window"),
        ("nonzero",   nonzero_long, NONZERO_THRESHOLDS,
         "Min non-zero MMWR weeks", "Min non-zero MMWR weeks"),
        ("overlap",   overlap_long, OVERLAP_THRESHOLDS,
         "Min overlapping MMWR weeks", "Min overlapping MMWR weeks"),
    ]

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(
        3, 3, left=0.08, right=0.98, top=0.94, bottom=0.20,
        wspace=0.22, hspace=0.65)

    axes = {}
    for i, (src_key, src_label) in enumerate(SOURCE_ORDER):
        for j, (sweep_key, df, sweep_vals, xlabel_full, title) in enumerate(sweeps):
            ax = fig.add_subplot(gs[i, j])
            axes[(src_key, sweep_key)] = ax
            is_top = (i == 0)
            is_bottom = (i == len(SOURCE_ORDER) - 1)
            is_left = (j == 0)
            _plot_sweep(
                ax, df, src_key, sweep_vals,
                xlabel=xlabel_full if is_bottom else "",
                ylabel=f"{src_label}\nMedian ΔR (A_Tobamovirus)" if is_left else "",
                title="",
            )

    # Tie y-limits across all subplots for visual comparability.
    all_y = pd.concat([s[1]["median_delta_r"] for s in sweeps]).dropna()
    pad = 0.03
    ylim = (all_y.min() - pad, all_y.max() + pad)
    for ax in axes.values():
        ax.set_ylim(*ylim)

    # Panel letters — top of each row's left subplot.
    fig.canvas.draw()
    for i, (src_key, _) in enumerate(SOURCE_ORDER):
        ax = axes[(src_key, "smoothing")]
        pos = ax.get_position()
        fig.text(pos.x0 - 0.05, pos.y1 + 0.005, chr(ord("a") + i),
                 fontsize=_F_PANEL, fontweight="bold",
                 va="bottom", ha="right")

    _build_legend(fig)

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=DPI, facecolor="white")
        print(f"Saved figure to {p}")
    return fig, smoothing_long, nonzero_long


def print_stats(smoothing_long, nonzero_long):
    print(f"\n--- A_Tobamovirus median ΔR across smoothing windows ---")
    pivot = smoothing_long.pivot_table(
        index=["pathogen", "source"], columns="sweep",
        values="median_delta_r")
    print(pivot.to_string(float_format=lambda v: f"{v:+.3f}"))

    print(f"\n--- A_Tobamovirus median ΔR across non-zero-weeks thresholds ---")
    pivot = nonzero_long.pivot_table(
        index=["pathogen", "source"], columns="sweep",
        values="median_delta_r")
    print(pivot.to_string(float_format=lambda v: f"{v:+.3f}"))


def print_stats():
    """Print headline ΔR movements across the three sensitivity sweeps."""
    smoothing = _sweep_smoothing()
    nonzero = _sweep_nonzero_weeks()
    overlap = _sweep_overlap_weeks()

    def _row(label, df, sweep_vals):
        piv = df.pivot_table(index=["pathogen", "source"],
                              columns="sweep", values="median_delta_r")
        n_piv = df.pivot_table(index=["pathogen", "source"],
                                columns="sweep", values="n_sites")
        print(f"\n--- {label} (ΔR by sweep step) ---")
        print(piv[sweep_vals].to_string(
            float_format=lambda v: f"{v:+.3f}"))
        print(f"\n--- {label} (n_sites by sweep step) ---")
        print(n_piv[sweep_vals].fillna(0).astype(int).to_string())

    _row("Smoothing window", smoothing, WINDOWS)
    _row("Min non-zero MMWR weeks", nonzero, NONZERO_THRESHOLDS)
    _row("Min overlapping MMWR weeks", overlap, OVERLAP_THRESHOLDS)


def run():
    fig, _smoothing_long, _nonzero_long = plot(
        save_path=str(FIGURES_DIR / "si_sensitivity.png"))
    print_stats()
    return {"sensitivity": fig}


if __name__ == "__main__":
    run()
