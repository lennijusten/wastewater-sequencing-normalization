#!/usr/bin/env python
"""
Normalization motivation figure.

3 columns × 2 rows:
  Col 1: Toy model — (a) absolute abundance, (b) relative abundance
  Col 2: Compositional context — (c) rRNA & PMMoV fraction, (d) correlation
  Col 3: Real data — (e) raw RA vs clinical, (f) PMMoV-norm vs clinical
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.8   # sub/superscripts at 80% of the base size (matplotlib default 70%)
# At the 7.2 in print width (this figure is drawn 16 in wide, scale 0.45): titles about 9 pt and
# panel letters about 12 pt, matching Figures 3 and 4.
FONT_SIZE_TITLE = 20
FONT_SIZE_LETTER = 26
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from smoothing import MGS_KERNEL
from data_loaders import load_abundance, load_kraken_summary, load_sample_metadata, load_epic_clinical

init_plotting_style()

SITE = "Boston DITP North, MA"
SARS2_TAXIDS = [2697049]
CLINICAL_STATE = "Massachusetts"

# Complementary color pairs
COLOR_TAXON_A = "#E07B54"   # warm coral
COLOR_TAXON_B = "#5B8DB8"   # cool steel blue
COLOR_RRNA = "#7B68AE"      # muted purple
COLOR_PMMOV_REAL = "#4DAF4A" # green
COLOR_CLINICAL = "#666666"

FIGURES_DIR = Path(__file__).parent.parent / "figures"


def _format_r(r):
    """R annotation in mathtext (italic), no significance stars — the p-value
    on the next line carries the significance information explicitly."""
    if np.isnan(r):
        return ""
    return rf"$R = {r:.2f}$"


def _format_p(p):
    """p-value annotation in mathtext (italic). Scientific notation for
    p < 0.01, decimal otherwise."""
    if np.isnan(p):
        return ""
    if p == 0:
        return r"$p < 10^{-300}$"
    if p >= 0.01:
        return rf"$p = {p:.3f}$"
    mant, exp = f"{p:.1e}".split("e")
    return rf"$p = {mant} \times 10^{{{int(exp)}}}$"


def _format_corr_block(r, p, n):
    """Three-line annotation (R / p / n) for panels d, e, f. All lines use
    mathtext so the italic style is consistent across panels regardless of
    whether p falls in the decimal or scientific-notation branch."""
    if np.isnan(r) or np.isnan(p):
        return ""
    return "\n".join([_format_r(r), _format_p(p), rf"$n = {int(n)}$"])


def generate_toy_model_data():
    t = np.linspace(0, 20, 200)
    a = np.full_like(t, 100, dtype=float)
    b = 2000 + 1500 * np.sin(2 * np.pi * t / 20)
    total = a + b
    idx = np.array([25, 100, 175])
    return {"t": t, "taxon_a": a, "taxon_b": b, "total": total,
            "ra_a": a / total, "ra_b": b / total,
            "sample_idx": idx, "sample_labels": ["T1", "T2", "T3"]}


def _plot_toy_panels(axes, toy):
    t = toy["t"]
    ax_a, ax_a_bar, ax_b, ax_b_bar = axes
    si = toy["sample_idx"]
    st = t[si]; sa = toy["taxon_a"][si]; sb = toy["taxon_b"][si]
    sra = toy["ra_a"][si]; srb = toy["ra_b"][si]
    bx = np.arange(len(st)); bw = 0.34

    ax_a.plot(t, toy["taxon_a"], color=COLOR_TAXON_A, linewidth=LINE_WIDTH, label="Taxon A", zorder=4)
    ax_a.plot(t, toy["taxon_b"], color=COLOR_TAXON_B, linewidth=LINE_WIDTH, label="Taxon B", zorder=3)
    ax_a.set_yscale("log"); ax_a.set_ylim(15, 8000)
    ax_a.legend(fontsize=FONT_SIZE_BASE, loc="lower left", bbox_to_anchor=(0, 0.88), ncol=2, frameon=False)
    ax_a.set_xlabel("Time", fontsize=FONT_SIZE_LARGE); ax_a.set_ylabel("Abundance (arb. units)", fontsize=FONT_SIZE_LARGE)
    ax_a.set_title("")  # set via fig.text for alignment
    ax_a.set_xticks(st); ax_a.set_xticklabels(toy["sample_labels"])
    ax_a.scatter(st, sa, color="black", s=18, zorder=5); ax_a.scatter(st, sb, color="black", s=18, zorder=5)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(labelsize=FONT_SIZE_BASE)
    ax_a.text(-0.15, 1.08, "a", transform=ax_a.transAxes, fontsize=FONT_SIZE_LETTER, fontweight="bold", va="top")

    ax_a_bar.bar(bx - bw/2, sa, width=bw, color=COLOR_TAXON_A)
    ax_a_bar.bar(bx + bw/2, sb, width=bw, color=COLOR_TAXON_B)
    ax_a_bar.set_yscale("log"); ax_a_bar.set_ylim(ax_a.get_ylim())
    ax_a_bar.set_xticks(bx); ax_a_bar.set_xticklabels(toy["sample_labels"])
    ax_a_bar.set_yticks([]); ax_a_bar.yaxis.set_minor_locator(plt.NullLocator())
    ax_a_bar.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, length=0)
    ax_a_bar.tick_params(axis="x", length=0)
    ax_a_bar.patch.set_alpha(0)  # transparent background so legend text shows through
    for s in ["top", "right", "left"]: ax_a_bar.spines[s].set_visible(False)

    ax_b.plot(t, toy["ra_a"], color=COLOR_TAXON_A, linewidth=LINE_WIDTH, zorder=4)
    ax_b.plot(t, toy["ra_b"], color=COLOR_TAXON_B, linewidth=LINE_WIDTH, zorder=3)
    ax_b.set_yscale("log"); ax_b.set_ylim(0.01, 1.5)
    ax_b.set_xlabel("Time", fontsize=FONT_SIZE_LARGE); ax_b.set_ylabel("Relative abundance\n(reads / total reads)", fontsize=FONT_SIZE_LARGE)
    ax_b.set_title("")  # set via fig.text
    ax_b.set_xticks(st); ax_b.set_xticklabels(toy["sample_labels"])
    ax_b.scatter(st, sra, color="black", s=18, zorder=5); ax_b.scatter(st, srb, color="black", s=18, zorder=5)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
    ax_b.tick_params(labelsize=FONT_SIZE_BASE)
    ax_b.text(-0.15, 1.08, "b", transform=ax_b.transAxes, fontsize=FONT_SIZE_LETTER, fontweight="bold", va="top")

    ax_b_bar.bar(bx, sra, width=0.7, color=COLOR_TAXON_A)
    ax_b_bar.bar(bx, srb, width=0.7, bottom=sra, color=COLOR_TAXON_B)
    ax_b_bar.set_ylim(0, 1); ax_b_bar.set_xticks(bx); ax_b_bar.set_xticklabels(toy["sample_labels"])
    ax_b_bar.tick_params(axis="y", labelleft=False, left=False); ax_b_bar.tick_params(axis="x", length=0)
    for s in ["top", "right", "left"]: ax_b_bar.spines[s].set_visible(False)


def _prepare_site_data():
    kraken = load_kraken_summary()
    meta = load_sample_metadata()
    abundance = load_abundance()
    epic = load_epic_clinical()

    site_kraken = kraken[kraken["site_name"] == SITE].copy().sort_values("date")
    site_kraken = site_kraken.merge(meta[["sample_id", "total_read_pairs"]],
                                     on="sample_id", how="left")

    site_mgs = abundance[
        (abundance["site_name"] == SITE) &
        (abundance["taxid"].isin(SARS2_TAXIDS))
    ].copy().sort_values("date")

    clinical = epic[(epic["state"] == CLINICAL_STATE) &
                     (epic["pathogen"] == "SARS-CoV-2")].copy()
    clinical_smoothed = None
    if not clinical.empty:
        cs = calculate_mmwr_smoothed_trend(clinical, "date", "encounters",
                                            kernel="arithmetic")
        if not cs.empty:
            clinical_smoothed = cs

    unique_dates = sorted(site_mgs["date"].unique())
    display_min = unique_dates[1] if len(unique_dates) > 1 else unique_dates[0]

    return {
        "site_kraken": site_kraken,
        "site_mgs": site_mgs,
        "clinical_smoothed": clinical_smoothed,
        "display_date_min": display_min,
        "date_max": site_mgs["date"].max(),
        "site_color": get_site_color(SITE),
    }


def _compute_corr(mgs_sm, clin_sm):
    if mgs_sm is None or clin_sm is None:
        return np.nan, np.nan, 0
    merged = pd.merge(
        mgs_sm[["mmwr_year", "mmwr_week", "smoothed_values"]].rename(columns={"smoothed_values": "v1"}),
        clin_sm[["mmwr_year", "mmwr_week", "smoothed_values"]].rename(columns={"smoothed_values": "v2"}),
        on=["mmwr_year", "mmwr_week"], how="inner")
    n = len(merged)
    if n < 3:
        return np.nan, np.nan, n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, p = spearmanr(merged["v1"], merged["v2"])
    return r, p, n


def _plot_rrna_pmmov(ax, prep):
    d_min, d_max = prep["display_date_min"], prep["date_max"]
    sk = prep["site_kraken"]
    buf = pd.Timedelta(days=14)
    ax2 = ax.twinx()
    add_seasonal_shading(ax, d_min, d_max)

    disp = sk[sk["date"] >= d_min]
    if not disp.empty:
        ax.scatter(disp["date"], disp["rrna_fraction"], color=COLOR_RRNA, s=20, alpha=0.4, edgecolors="none", zorder=3)
        sm = calculate_mmwr_smoothed_trend(sk, "date", "rrna_fraction", kernel=MGS_KERNEL)
        if not sm.empty:
            s = sm[pd.to_datetime(sm["date"]) >= pd.Timestamp(d_min)]
            if not s.empty:
                ax.plot(pd.to_datetime(s["date"]), s["smoothed_values"], color=COLOR_RRNA, linewidth=LINE_WIDTH*1.5, alpha=LINE_ALPHA, zorder=4)

        ax2.scatter(disp["date"], disp["pmmov_fraction"], color=COLOR_PMMOV_REAL, s=20, alpha=0.3, edgecolors="none", zorder=3, marker="s")
        sm2 = calculate_mmwr_smoothed_trend(sk[sk["pmmov_fraction"].notna()], "date", "pmmov_fraction",
                                             kernel=MGS_KERNEL)
        if not sm2.empty:
            s = sm2[pd.to_datetime(sm2["date"]) >= pd.Timestamp(d_min)]
            if not s.empty:
                ax2.plot(pd.to_datetime(s["date"]), s["smoothed_values"], color=COLOR_PMMOV_REAL, linewidth=LINE_WIDTH*1.5, alpha=LINE_ALPHA, zorder=4)

    ax.set_ylabel("rRNA fraction", fontsize=FONT_SIZE_LARGE, color=COLOR_RRNA)
    ax2.set_ylabel("PMMoV fraction", fontsize=FONT_SIZE_LARGE, color=COLOR_PMMOV_REAL)
    ax.set_title("")  # set via fig.text for alignment
    ax.tick_params(labelsize=FONT_SIZE_BASE + 1)
    ax2.tick_params(labelsize=FONT_SIZE_BASE + 1)
    ax.set_xlim(d_min - buf, d_max + buf)
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
    ax2.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
    ax2.ticklabel_format(axis="y", style="scientific", scilimits=(-2,2), useMathText=True)
    format_date_axis(ax, date_range_days=(d_max - d_min).days)
    ax.text(-0.15, 1.08, "c", transform=ax.transAxes, fontsize=FONT_SIZE_LETTER, fontweight="bold", va="top")
    return ax.get_ylim()


def _plot_scatter(ax, prep, rrna_xlim=None):
    sk = prep["site_kraken"]
    valid = sk[sk["rrna_fraction"].notna() & sk["pmmov_fraction"].notna()]
    if not valid.empty:
        x, y = valid["rrna_fraction"].values, valid["pmmov_fraction"].values
        ax.scatter(x, y, color="#888888", s=30, alpha=0.6, edgecolors="none", zorder=3)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 2:
            c = np.polyfit(x[m], y[m], 1)
            xf = np.linspace(x[m].min(), x[m].max(), 100)
            ax.plot(xf, np.polyval(c, xf), color="gray", linewidth=LINE_WIDTH_THIN, linestyle="--", alpha=0.7, zorder=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r, p = spearmanr(x, y)
        if not np.isnan(r):
            ax.text(0.97, 0.95, _format_corr_block(r, p, len(valid)),
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=FONT_SIZE_BASE + 1, linespacing=1.25)
    ax.set_xlabel("rRNA fraction", fontsize=FONT_SIZE_LARGE); ax.set_ylabel("PMMoV fraction", fontsize=FONT_SIZE_LARGE)
    if rrna_xlim: ax.set_xlim(rrna_xlim)
    else: ax.set_xlim(0, 1)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FONT_SIZE_BASE + 1)
    ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(-2,2), useMathText=True)
    ax.text(-0.19, 1.08, "d", transform=ax.transAxes, fontsize=FONT_SIZE_LETTER, fontweight="bold", va="top")


def _plot_mgs_vs_clinical(ax, prep, mgs_col, y_label, title, letter, title_pad=6, show_x=True):
    d_min, d_max = prep["display_date_min"], prep["date_max"]
    site_mgs, clin_sm = prep["site_mgs"], prep["clinical_smoothed"]
    buf = pd.Timedelta(days=14)
    ax2 = ax.twinx()
    add_seasonal_shading(ax, d_min, d_max)

    mgs_sm = None
    valid = site_mgs[site_mgs[mgs_col].notna()]
    if not valid.empty:
        mgs_sm = calculate_mmwr_smoothed_trend(valid, "date", mgs_col, kernel=MGS_KERNEL)
        if not mgs_sm.empty:
            disp = mgs_sm[(pd.to_datetime(mgs_sm["date"]) >= pd.Timestamp(d_min)) &
                          (pd.to_datetime(mgs_sm["date"]) <= pd.Timestamp(d_max))]
            if not disp.empty:
                ax.plot(pd.to_datetime(disp["date"]), disp["smoothed_values"],
                        color=prep["site_color"], linewidth=LINE_WIDTH*1.5, alpha=LINE_ALPHA, zorder=4)
                ax.set_ylim(bottom=-disp["smoothed_values"].max()*0.03, top=disp["smoothed_values"].max()*1.35)

    if clin_sm is not None:
        cd = clin_sm[(pd.to_datetime(clin_sm["date"]) >= pd.Timestamp(d_min)) &
                     (pd.to_datetime(clin_sm["date"]) <= pd.Timestamp(d_max))]
        if not cd.empty:
            ax2.plot(pd.to_datetime(cd["date"]), cd["smoothed_values"],
                     color=COLOR_CLINICAL, linewidth=LINE_WIDTH*1.5, linestyle="--", alpha=LINE_ALPHA, zorder=2)
            ax2.set_ylim(bottom=-cd["smoothed_values"].max()*0.05, top=cd["smoothed_values"].max()*1.1)

    r, p, n = _compute_corr(mgs_sm, clin_sm)
    if not np.isnan(r):
        ax.text(0.97, 0.95, _format_corr_block(r, p, n),
                transform=ax.transAxes, ha="right", va="top",
                fontsize=FONT_SIZE_BASE + 1, linespacing=1.25)

    ax.set_xlim(d_min - buf, d_max + buf)
    ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(-2,2), useMathText=True)
    # Set clinical y ticks to round 1k intervals
    clin_max = ax2.get_ylim()[1]
    if clin_max > 2000:
        ax2.set_yticks([0, 1000, 2000, 3000][:int(clin_max/1000) + 1])
    elif clin_max > 1000:
        ax2.set_yticks([0, 1000, 2000])
    else:
        ax2.set_yticks([0, 500, 1000])

    # Clinical encounters: use k-format (5k, 10k)
    from matplotlib.ticker import FuncFormatter
    def _k_formatter(x, pos):
        if x == 0:
            return "0"
        elif abs(x) >= 1000:
            return f"{x/1000:.0f}k"
        return f"{x:.0f}"
    ax2.yaxis.set_major_formatter(FuncFormatter(_k_formatter))

    ax.set_ylabel(y_label, fontsize=FONT_SIZE_LARGE, color=prep["site_color"])
    ax2.set_ylabel("Clinical encounters", fontsize=FONT_SIZE_LARGE, color="black")
    # Title set via fig.text for cross-panel alignment
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    ax.tick_params(labelsize=FONT_SIZE_BASE + 1)
    ax2.tick_params(labelsize=FONT_SIZE_BASE + 1, colors="black")
    if show_x: format_date_axis(ax, date_range_days=(d_max - d_min).days)
    else: ax.set_xticklabels([])
    ax.text(-0.15, 1.08, letter, transform=ax.transAxes, fontsize=FONT_SIZE_LETTER, fontweight="bold", va="top")


def plot_normalization_motivation(save_path=None):

    prep = _prepare_site_data()
    toy = generate_toy_model_data()

    fig = plt.figure(figsize=(16, 8))
    outer = gridspec.GridSpec(1, 5, figure=fig, wspace=0.0,
        left=0.06, right=0.94, top=0.90, bottom=0.08,
        width_ratios=[1.0, 0.25, 1.0, 0.38, 1.0])
    gs_toy = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], hspace=0.50, wspace=0.14, width_ratios=[3.1, 1.2])
    gs_mid = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], hspace=0.50)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[4], hspace=0.50)

    _plot_toy_panels([fig.add_subplot(gs_toy[0,0]), fig.add_subplot(gs_toy[0,1]),
                      fig.add_subplot(gs_toy[1,0]), fig.add_subplot(gs_toy[1,1])], toy)

    rrna_ylim = _plot_rrna_pmmov(fig.add_subplot(gs_mid[0,0]), prep)
    _plot_scatter(fig.add_subplot(gs_mid[1,0]), prep, rrna_xlim=rrna_ylim)

    ax_e = fig.add_subplot(gs_right[0,0])
    _plot_mgs_vs_clinical(ax_e, prep, "ra_total", "$\\mathregular{A_{total}}$",
                          "SARS-CoV-2 $\\mathregular{A_{total}}$", "e", title_pad=10, show_x=False)
    ax_f = fig.add_subplot(gs_right[1,0])
    _plot_mgs_vs_clinical(ax_f, prep, "ra_pmmov",
                          "$\\mathregular{A_{PMMoV}}$", "SARS-CoV-2 $\\mathregular{A_{PMMoV}}$", "f")

    legend_elements = [
        Line2D([0], [0], color=prep["site_color"], linewidth=LINE_WIDTH, label="Boston DITPN WW-MGS"),
        Line2D([0], [0], color=COLOR_CLINICAL, linewidth=LINE_WIDTH, linestyle="--", label="MA clinical encounters (Epic Cosmos)"),
    ]
    # Position legend centered between panels e and f
    fig.canvas.draw()
    pos_e = ax_e.get_position()
    pos_f = ax_f.get_position()
    legend_y = (pos_e.y0 + pos_f.y1) / 2 + 0.035
    fig.legend(handles=legend_elements, loc="center left",
               bbox_to_anchor=(pos_e.x0, legend_y),
               ncol=1, fontsize=FONT_SIZE_BASE, frameon=False)

    # Add aligned titles via fig.text
    # Top row titles (panels a, c, e)
    top_y = 0.93
    fig.text(0.18, top_y, "Absolute abundance", fontsize=FONT_SIZE_TITLE,
             ha="center", va="bottom")
    fig.text(0.48, top_y, "rRNA and PMMoV fraction", fontsize=FONT_SIZE_TITLE,
             ha="center", va="bottom")
    fig.text(0.82, top_y, "SARS-CoV-2 $\\mathregular{A_{total}}$", fontsize=FONT_SIZE_TITLE,
             ha="center", va="bottom")
    # Bottom row titles
    bot_y = 0.44
    fig.text(0.18, bot_y, "Relative abundance", fontsize=FONT_SIZE_TITLE,
             ha="center", va="bottom")
    fig.text(0.82, bot_y, "SARS-CoV-2 $\\mathregular{A_{PMMoV}}$", fontsize=FONT_SIZE_TITLE,
             ha="center", va="bottom")

    if save_path:
        save_figure(fig, save_path)
    return fig


def _panel_correlations(prep):
    """Compute Spearman R + p-value + n for every panel that shows a stat.

    Returns a list of dicts ordered by panel letter, used by print_stats()
    for the console output rendered in the Quarto notebook.
    """
    site_kraken = prep["site_kraken"]
    site_mgs = prep["site_mgs"]
    clin_sm = prep["clinical_smoothed"]

    def _spearman_smoothed(mgs_col):
        valid = site_mgs[site_mgs[mgs_col].notna()]
        if valid.empty:
            return np.nan, np.nan, 0
        mgs_sm = calculate_mmwr_smoothed_trend(valid, "date", mgs_col, kernel=MGS_KERNEL)
        if mgs_sm.empty or clin_sm is None:
            return np.nan, np.nan, 0
        merged = pd.merge(
            mgs_sm[["mmwr_year", "mmwr_week", "smoothed_values"]].rename(
                columns={"smoothed_values": "v1"}),
            clin_sm[["mmwr_year", "mmwr_week", "smoothed_values"]].rename(
                columns={"smoothed_values": "v2"}),
            on=["mmwr_year", "mmwr_week"], how="inner")
        if len(merged) < 3:
            return np.nan, np.nan, len(merged)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r, p = spearmanr(merged["v1"], merged["v2"])
        return r, p, len(merged)

    # Panel d: per-sample Spearman rRNA vs PMMoV fraction at DITPN
    valid_d = site_kraken[
        site_kraken["rrna_fraction"].notna()
        & site_kraken["pmmov_fraction"].notna()]
    if len(valid_d) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_d, p_d = spearmanr(valid_d["rrna_fraction"],
                                  valid_d["pmmov_fraction"])
    else:
        r_d, p_d = np.nan, np.nan
    n_d = int(len(valid_d))

    # Panels e, f: MMWR-smoothed WW-MGS vs MA clinical encounters
    r_e, p_e, n_e = _spearman_smoothed("ra_total")
    r_f, p_f, n_f = _spearman_smoothed("ra_pmmov")

    return [
        {"panel": "d",
         "description": "rRNA fraction vs PMMoV fraction (Boston DITPN; per-sample)",
         "r": float(r_d), "p": float(p_d), "n": n_d},
        {"panel": "e",
         "description": ("SARS-CoV-2 $A_{total}$ vs Massachusetts Epic clinical "
                         "encounters (MMWR-smoothed weeks)"),
         "r": float(r_e), "p": float(p_e), "n": n_e},
        {"panel": "f",
         "description": ("SARS-CoV-2 $A_{PMMoV}$ vs Massachusetts Epic clinical "
                         "encounters (MMWR-smoothed weeks)"),
         "r": float(r_f), "p": float(p_f), "n": n_f},
    ]


def print_stats():
    """Print Spearman R + p-value + n for each data panel of the motivation figure.

    P-values are reported in scientific notation alongside the standard star
    annotations used in the manuscript.
    """
    prep = _prepare_site_data()
    rows = _panel_correlations(prep)

    print("=" * 70)
    print("NORMALIZATION MOTIVATION PANEL CORRELATIONS")
    print("=" * 70)
    for row in rows:
        stars = ""
        p = row["p"]
        if not np.isnan(p):
            if p < 0.001: stars = " ***"
            elif p < 0.01: stars = " **"
            elif p < 0.05: stars = " *"
        r_str = f"{row['r']:+.3f}" if not np.isnan(row["r"]) else "NA"
        p_str = f"{p:.2e}" if not np.isnan(p) else "NA"
        print(f"  Panel {row['panel']}: {row['description']}")
        print(f"            R = {r_str}, p = {p_str}{stars}, n = {row['n']}")
    print()


def run():
    fig = plot_normalization_motivation(
        save_path=str(FIGURES_DIR / "normalization_motivation_original.png"))  # Figure 1 is rendered by revisions/ncomms-2026-11/scripts/r2r_fig1_v2.py --final
    print_stats()
    return {"normalization_motivation": fig}


if __name__ == "__main__":
    run()
