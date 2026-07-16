#!/usr/bin/env python
"""SI figure: normalization-marker abundance, three views × two aggregations.

Three columns share the per-marker scatter layout from main-text Figure 2b:

  a / d — Read pairs from the Kraken profiling subsample (kraken_summary.tsv).
  b / e — Read pairs scaled to full library depth
          (marker * total_read_pairs / n_reads_profiled), the denominator
          scale used by every marker-based ra_* formula in normalize.py.
  c / f — Library marker fraction (matches main-text Figure 2b).

Top row (a–c) — one point per site (per-site median across that site's
samples). Bottom row (d–f) — one point per sample, with a zero-count
tally row reporting how many samples have zero marker reads (identical
across all three views).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import (
    init_plotting_style, iter_highlight_entries, get_site_color, DPI,
)
from data_loaders import load_kraken_summary

init_plotting_style()

FIGURES_DIR = Path(__file__).parent.parent / "figures"

_F_PANEL = 48
_F_TITLE = 38
_F_LABEL = 38
_F_TICK = 36
_F_LEGEND = 32

MARKERS = [
    ("rrna",        "rRNA"),
    ("pmmov",       "PMMoV"),
    ("tobrfv",      "ToBRFV"),
    ("tobamovirus", "Tobamovirus"),
    ("human",       "Human"),
    ("crassvirales", "Crassvirales"),
    ("sabc",        "SABC"),
]

_GRID_KW = dict(alpha=0.5, linewidth=0.8, color="#999999", zorder=0)


def _build_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-sample marker fractions, raw counts, and scaled counts.

    Fractions come directly from kraken_summary.tsv except SABC, which is
    the four-species sum divided by ``n_reads_profiled``. Raw counts come
    from the same file; rRNA is recovered from
    ``rrna_fraction * n_reads_profiled`` since the raw count is not stored.
    Scaled counts apply the per-sample factor
    ``total_read_pairs / n_reads_profiled``.
    """
    df = df.copy()
    profiled = df["n_reads_profiled"].astype(float)
    total = df["total_read_pairs"].astype(float)
    scale = total / profiled.where(profiled > 0)

    sabc_cols = [
        "f_prausnitzii_nonrrna_counts", "r_intestinalis_nonrrna_counts",
        "p_dorei_nonrrna_counts", "p_vulgatus_nonrrna_counts",
    ]
    sabc_sum = df[sabc_cols].astype(float).sum(axis=1)

    raw = pd.DataFrame({
        "rrna":         df["rrna_fraction"].astype(float) * profiled,
        "pmmov":        df["pmmov_counts"].astype(float),
        "tobrfv":       df["tobrfv_counts"].astype(float),
        "tobamovirus":  df["tobamovirus_counts"].astype(float),
        "human":        df["human_nonrrna_counts"].astype(float),
        "crassvirales": df["crassvirales_counts"].astype(float),
        "sabc":         sabc_sum,
    })
    scaled = raw.multiply(scale, axis=0)

    frac = pd.DataFrame({
        "rrna":         df["rrna_fraction"].astype(float),
        "pmmov":        df["pmmov_fraction"].astype(float),
        "tobrfv":       df["tobrfv_fraction"].astype(float),
        "tobamovirus":  df["tobamovirus_fraction"].astype(float),
        "human":        df["human_nonrrna_fraction"].astype(float),
        "crassvirales": df["crassvirales_fraction"].astype(float),
        "sabc":         np.where(profiled > 0, sabc_sum / profiled, np.nan),
    })

    out = df[["sample_id", "site_name"]].reset_index(drop=True)
    out = pd.concat(
        [out,
         frac.add_prefix("frac_").reset_index(drop=True),
         raw.add_prefix("raw_").reset_index(drop=True),
         scaled.add_prefix("scaled_").reset_index(drop=True)],
        axis=1,
    )
    return out


def _plot_persite_median(ax, counts, prefix, ylabel, title):
    """Top-row panel: one point per site (median over that site's samples)."""
    rng = np.random.default_rng(42)
    n = len(MARKERS)
    hl_sites = {s for s, _, _ in iter_highlight_entries()}

    for i, (key, _label) in enumerate(MARKERS):
        col = f"{prefix}_{key}"
        site_meds = {}
        for site, sdf in counts.groupby("site_name"):
            vals = sdf[col].dropna()
            vals = vals[vals > 0]
            if len(vals) >= 3:
                site_meds[site] = float(vals.median())
        if not site_meds:
            continue
        sites = list(site_meds.keys())
        meds = np.array([site_meds[s] for s in sites], dtype=float)
        jitter = rng.uniform(-0.3, 0.3, size=len(sites))

        bg_idx = [k for k, s in enumerate(sites) if s not in hl_sites]
        if bg_idx:
            ax.scatter(i + jitter[bg_idx], meds[bg_idx],
                       s=80, alpha=0.55, color="#BBBBBB",
                       edgecolors="none", zorder=2)
        fg_idx = [k for k, s in enumerate(sites) if s in hl_sites]
        for k in fg_idx:
            ax.scatter(i + jitter[k], meds[k],
                       s=140, alpha=0.95, color=get_site_color(sites[k]),
                       edgecolors="white", linewidths=1.0, zorder=3)

        med_of_meds = float(np.median(meds))
        ax.hlines(med_of_meds, i - 0.35, i + 0.35,
                  colors="black", linewidth=2.0, zorder=4)

    _format_marker_axis(ax, ylabel, title)


def _plot_persample(ax, counts, prefix, ylabel, title):
    """Bottom-row panel: one point per sample. Zeros excluded from log axis
    and reported separately in the zero-count tally row."""
    rng = np.random.default_rng(42)
    n = len(MARKERS)
    hl_sites = {s for s, _, _ in iter_highlight_entries()}

    for i, (key, _label) in enumerate(MARKERS):
        col = f"{prefix}_{key}"
        sub = counts[["site_name", col]].dropna()
        sub = sub[sub[col] > 0]
        if sub.empty:
            continue
        is_hl = sub["site_name"].isin(hl_sites).values
        vals = sub[col].values
        sites = sub["site_name"].values
        jitter = rng.uniform(-0.32, 0.32, size=len(sub))

        bg_mask = ~is_hl
        if bg_mask.any():
            ax.scatter(i + jitter[bg_mask], vals[bg_mask],
                       s=22, alpha=0.18, color="#999999",
                       edgecolors="none", zorder=2)
        if is_hl.any():
            fg_colors = [get_site_color(s) for s in sites[is_hl]]
            ax.scatter(i + jitter[is_hl], vals[is_hl],
                       s=22, alpha=0.55, c=fg_colors,
                       edgecolors="none", zorder=3)

        med = float(np.median(vals))
        ax.hlines(med, i - 0.35, i + 0.35,
                  colors="black", linewidth=2.0, zorder=4)

    _format_marker_axis(ax, ylabel, title)


def _format_marker_axis(ax, ylabel, title):
    n = len(MARKERS)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels([label for _, label in MARKERS],
                       fontsize=_F_TICK - 4, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=_F_TICK)
    ax.set_ylabel(ylabel, fontsize=_F_LABEL)
    if title:
        ax.set_title(title, fontsize=_F_TITLE, pad=26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(**_GRID_KW)
    ax.set_axisbelow(True)


def _annotate_zero_counts(axes, counts):
    """Render a single row of zero-count labels along the top of each
    panel, x-aligned with the marker tick positions, prefixed by a
    "Zero counts" header at the left. Zero counts are identical across
    frac/raw/scaled views (scale > 0 preserves zeros)."""
    zero_counts = {key: int((counts[f"raw_{key}"] == 0).sum())
                   for key, _ in MARKERS}
    for ax in axes:
        ax.text(0.0, 1.06, "Zero counts:",
                transform=ax.transAxes,
                ha="right", va="bottom",
                fontsize=_F_TICK - 8, color="black", fontstyle="italic")
        for i, (key, _label) in enumerate(MARKERS):
            ax.text(i, 1.06, str(zero_counts[key]),
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom",
                    fontsize=_F_TICK - 8, color="black")


def _build_legend(fig, axes_bottom):
    """Single figure-level legend showing the highlighted sites."""
    entries = list(iter_highlight_entries())
    handles = [Line2D([0], [0], marker="o", linestyle="",
                       markerfacecolor=get_site_color(s),
                       markeredgecolor="white", markeredgewidth=1.0,
                       markersize=14, label=lbl)
               for s, _, lbl in entries]
    handles.append(Line2D([0], [0], marker="o", linestyle="",
                           markerfacecolor="#BBBBBB", markeredgecolor="none",
                           markersize=12, label="Other sites"))
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.005),
               ncol=len(handles), frameon=False,
               fontsize=_F_LEGEND, columnspacing=2.0,
               handletextpad=0.4)


def plot(save_path=None):
    df = load_kraken_summary()
    df = df.dropna(subset=["total_read_pairs", "n_reads_profiled"]).copy()
    counts = _build_counts(df)

    fig = plt.figure(figsize=(33, 22))
    gs = fig.add_gridspec(
        2, 3,
        left=0.06, right=0.98,
        top=0.93, bottom=0.18,
        wspace=0.32, hspace=0.55,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    _plot_persite_median(ax_a, counts, "raw",
                         "Per-site median read pairs",
                         "Read pairs in Kraken2 shallow profile")
    _plot_persite_median(ax_b, counts, "scaled",
                         "Per-site median read pairs",
                         "Read pairs scaled to full library depth")
    _plot_persite_median(ax_c, counts, "frac",
                         "Per-site median fraction",
                         "Library marker fraction")

    _plot_persample(ax_d, counts, "raw",
                    "Per-sample read pairs", title="")
    _plot_persample(ax_e, counts, "scaled",
                    "Per-sample read pairs", title="")
    _plot_persample(ax_f, counts, "frac",
                    "Per-sample fraction", title="")

    # y-axis ranges: raw counts ~1 to 1e8; scaled counts ~10 to 1e11;
    # fractions ~10^-7 to 1. Per-sample axes mirror the per-site axes so
    # the visual mapping between rows is direct.
    for ax in (ax_a, ax_d):
        ax.set_ylim(0.5, 1e8)
        ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8])
    for ax in (ax_b, ax_e):
        ax.set_ylim(1e1, 1e11)
        ax.set_yticks([1e2, 1e4, 1e6, 1e8, 1e10])
    for ax in (ax_c, ax_f):
        ax.set_ylim(1e-7, 1)
        ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])

    # Panel letters
    fig.canvas.draw()
    for ax, lbl in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
                    (ax_d, "d"), (ax_e, "e"), (ax_f, "f")]:
        pos = ax.get_position()
        fig.text(pos.x0 - 0.045, pos.y1 + 0.045, lbl,
                 fontsize=_F_PANEL, fontweight="bold", va="bottom", ha="right")

    _annotate_zero_counts([ax_d], counts)
    _build_legend(fig, [ax_d, ax_e, ax_f])

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=DPI, facecolor="white")
        print(f"Saved figure to {p}")
    return fig


def print_stats():
    df = load_kraken_summary()
    df = df.dropna(subset=["total_read_pairs", "n_reads_profiled"]).copy()
    counts = _build_counts(df)
    print(f"Samples: {len(counts)};  sites: {counts['site_name'].nunique()}\n")
    print(f"{'Marker':<14} {'frac median':>14} "
          f"{'raw median':>14} {'scaled median':>16} "
          f"{'n_zero':>8}")
    for key, label in MARKERS:
        f = counts[f"frac_{key}"]
        r = counts[f"raw_{key}"]
        s = counts[f"scaled_{key}"]
        f_pos = f[f > 0]
        r_pos = r[r > 0]
        s_pos = s[s > 0]
        if r_pos.empty:
            continue
        nz = int((r == 0).sum())
        print(f"  {label:<12} "
              f"{f_pos.median():>14.2e} "
              f"{r_pos.median():>14.2e} "
              f"{s_pos.median():>16.2e} "
              f"{nz:>8}")


def run():
    fig = plot(save_path=str(FIGURES_DIR / "si_marker_read_counts.png"))
    print_stats()
    return {"marker_read_counts": fig}


if __name__ == "__main__":
    run()
