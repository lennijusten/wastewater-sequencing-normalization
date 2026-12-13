"""Figure 3: baseline concordance on top, gain from each normalization below.

Run with --dr-text for Figure 3 and with --si --dr-text for Supplementary Figure S7, which draws
the remaining four series in the same format. Output goes to figures_draft/.
One column per pathogen.
Top band: per-site Spearman R with A_total (one pale point per site) with the median and
its 95% bootstrap interval, drawn like the estimates below.
Below: median per-site delta-R against A_total for each of the seven normalizations,
with 95% bootstrap intervals (sites for WW-PCR, states for Cosmos and NHSN), as in
Supplementary Table S4. Filled = BH-adjusted p < 0.05; open = not significant; open
with no interval = fewer than six sites or states.

Reads tables/normalization_correlations.tsv and tables/normalization_summary_stats.tsv.
Rotavirus against Epic Cosmos is excluded.
"""
import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.8   # sub/superscripts at 80% of the base size (matplotlib default 70%)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
from inference import bootstrap_median_ci, cluster_bootstrap_median_ci  # noqa: E402

OUT = REPO / "revisions" / "ncomms-2026-11" / "figures_draft"
MIN_UNITS = 6

NORMS = ["rrna", "pmmov", "tobrfv", "tobamovirus", "human", "crassvirales", "sabc"]
LABEL = {"ra": "$\\mathregular{A_{total}}$", "rrna": "$\\mathregular{A_{non\\text{-}rRNA}}$", "pmmov": "$\\mathregular{A_{PMMoV}}$",
         "tobrfv": "$\\mathregular{A_{ToBRFV}}$", "tobamovirus": "$\\mathregular{A_{Tobamovirus}}$", "human": "$\\mathregular{A_{human}}$",
         "crassvirales": "$\\mathregular{A_{Crassvirales}}$", "sabc": "$\\mathregular{A_{SABC}}$"}
YPOS = {"rrna": 0, "pmmov": 1.3, "tobrfv": 2.3, "tobamovirus": 3.3,
        "human": 4.6, "crassvirales": 5.6, "sabc": 6.6}
SOURCES = ["pcr", "epic", "nhsn"]
SRC_LABEL = {"pcr": "WW-PCR", "epic": "Epic Cosmos", "nhsn": "NHSN"}
SRC_COLOR = {"pcr": "#1b9e77", "epic": "#d95f02", "nhsn": "#e7298a"}
RENAME = {"Norovirus GII": "Norovirus", "Enterovirus D68": "EV-D68", "Influenza (combined)": "Influenza A and B"}
PANELS = ["SARS-CoV-2", "Norovirus", "HMPV", "Influenza A", "RSV"]           # Figure 3
SI_PANELS = ["Influenza B", "Influenza A and B", "Rotavirus", "EV-D68"]  # Supplementary Figure S18
COL_IN, LEFT_IN, RIGHT_IN = 1.22, 0.92, 0.18   # column pitch and side margins, inches
GAP_IN = 0.11                                    # gap between columns, inches
R_LIM = (-0.5, 1.0)
D_LIM = (-0.5, 1.0)
LANE = 0.335
DX = 0.048   # half-gap between the A_total and best-normalization markers in panel a
SHORT = {"rrna": "non-rRNA", "pmmov": "PMMoV", "tobrfv": "ToBRFV", "tobamovirus": "Tobamo.",
         "human": "Human", "crassvirales": "Crass.", "sabc": "SABC"}


FS_TICK, FS_LAB, FS_TITLE, FS_LET, FS_LEG = 7.0, 8.5, 9.0, 12.0, 7.5   # as in Figure 4


def clean(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="x", length=2.5, width=0.7, labelsize=FS_TICK, pad=1.5)
    ax.tick_params(axis="y", length=0, labelsize=FS_LAB, pad=3)


DELTA = "line"
DR_TEXT = False   # the final Figure 3 and S18 are rendered with --dr-text
SHADE_IMPROVED = True    # beige "improved" region in panel b
VGRID_B = False          # vertical gridlines in panel b
GRID_LW = 0.5   # one thickness for every gridline, separator and table rule
FADE = 0.35   # alpha for not-significant medians in panel b
MK_TOB = "s"   # A_Tobamovirus marker in panel a (triangles mean off-axis sites in panel b)


def main(show_sig=True, si=False):
    panels = SI_PANELS if si else PANELS
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
                         "font.size": FS_TICK, "text.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a",
                         "xtick.color": "#333333", "ytick.color": "#1a1a1a", "pdf.fonttype": 42})
    d = pd.read_csv(REPO / "tables" / "normalization_correlations.tsv", sep="\t")
    d = d[d.include]
    d = d[~((d.pathogen == "Rotavirus") & (d.source == "epic"))].copy()
    d["panel"] = d.pathogen.replace(RENAME)
    r0 = d[d.mgs_normalization == "ra"].set_index(["site_name", "pathogen", "source"]).spearman_r
    d = d.join(r0.rename("r0"), on=["site_name", "pathogen", "source"])
    d["dr"] = d.spearman_r - d.r0
    sites = d[d.mgs_normalization != "ra"]
    d = d[d.mgs_normalization == "ra"]
    s = pd.read_csv(REPO / "tables" / "normalization_summary_stats.tsv", sep="\t")
    s = s[~((s.pathogen == "Rotavirus") & (s.source == "epic"))].copy()
    s["panel"] = s.pathogen.replace(RENAME)
    s["sig"] = s.stars.fillna("").astype(str).str.len() > 0
    rng = np.random.default_rng(5)
    # order b rows by average rank: rank the seven within each pathogen x source by median dR, then average
    shown = s[s.panel.isin(PANELS) & s.normalization.isin(NORMS)].copy()   # Figure 3's order, also for S18
    shown["rank"] = shown.groupby(["panel", "source"]).median_delta_r.rank(ascending=False)
    overall = shown.groupby("normalization")["rank"].mean().sort_values()
    NORMS[:] = list(overall.index)
    YPOS.clear(); YPOS.update({n: float(i) for i, n in enumerate(NORMS)})
    print("b row order (mean rank):", {n: round(v, 2) for n, v in overall.items()})
    base_med = {p: np.median([d[(d.panel == p) & (d.source == k)].spearman_r.median() for k in SOURCES
                              if ((d.panel == p) & (d.source == k)).any()]) for p in panels}
    panels = sorted(panels, key=lambda p: base_med[p])
    if si:   # S18: influenza B before influenza A and B
        ib, iab = panels.index("Influenza B"), panels.index("Influenza A and B")
        if ib > iab:
            panels[ib], panels[iab] = panels[iab], panels[ib]
    print('baseline order:', {p: round(base_med[p], 2) for p in panels})

    fw = LEFT_IN + COL_IN * len(panels) + RIGHT_IN   # 7.2 in for five columns
    fh = 5.65 + (0.22 if si else 0) + (0.37 if DR_TEXT else 0)
    fig = plt.figure(figsize=(fw, fh))
    X = lambda inch: inch / fw
    Y = lambda inch: 1 - inch / fh   # inches from the top
    SI_EXTRA = 0.22 if si else 0   # S18 is narrower: its source key goes in a row under the panel a legend
    a_top, a_h, b_top = 0.84 + SI_EXTRA, 1.10, 3.08 + SI_EXTRA + (0.37 if DR_TEXT else 0)
    TROW = (a_top + a_h + 0.21, a_top + a_h + 0.37)   # centres of the two table rows, inches from top
    TINT = "#f8f5ee"   # improved by normalization (dR > 0), as in Figure 4 panel a
    b_h = fh - b_top - 0.47
    cw = COL_IN - GAP_IN
    for c, panel in enumerate(panels):
        x0 = LEFT_IN + c * COL_IN
        axb = fig.add_axes([X(x0), Y(a_top + a_h), X(cw), a_h / fh])
        axf = fig.add_axes([X(x0), Y(b_top + b_h), X(cw), b_h / fh])
        clean(axb)
        clean(axf)
        base = d[d.panel == panel]
        ss = s[s.panel == panel]
        srcs = [k for k in SOURCES if (ss.source == k).any()]
        off_a = {k: (i - 1) * LANE for i, k in enumerate(SOURCES)}   # fixed lane per source in every column
        off = {k: v * 0.85 for k, v in off_a.items()}                 # panel b uses the same fixed lanes, within each row

        # panel a: per source, the A_total median (circle) and, beside it, the median under the best
        # normalization (triangle; best = highest median per-site R), each with its 95% CI and named above.
        axb.spines["left"].set_visible(c == 0)
        axb.spines["left"].set_color("#333333"); axb.spines["left"].set_linewidth(0.7)
        axb.spines["bottom"].set_visible(False)
        for yg in (-0.5, 0, 0.5, 1.0):
            axb.axhline(yg, color="#e6e6e6" if yg else "#9a9a9a", lw=GRID_LW, zorder=0)   # light gridlines at -0.5, 0.5 and 1
        def median_ci(vals, states, k):
            if k == "pcr":
                return bootstrap_median_ci(vals)[1:]
            return cluster_bootstrap_median_ci(vals, states)[1:]

        for k in srcs:
            bk = base[base.source == k]
            units = bk.site_name.nunique() if k == "pcr" else bk.state.nunique()
            few_units = units < MIN_UNITS
            sk = sites[(sites.panel == panel) & (sites.source == k) & (sites.mgs_normalization == "tobamovirus")]
            meds = []
            for xk, vals, states, mk in ((off_a[k] - DX, bk.spearman_r.values, bk.state.values, "o"),
                                         (off_a[k] + DX, sk.spearman_r.values, sk.state.values, MK_TOB)):
                med = np.median(vals)
                if not (DELTA == "arrow" and mk == MK_TOB and not few_units):
                    meds.append((xk, med))
                axb.scatter(xk + rng.uniform(-0.02, 0.02, len(vals)), np.clip(vals, R_LIM[0] + 0.02, None),
                            s=2.6 if mk == "o" else 3.2, marker=mk, color=SRC_COLOR[k], alpha=0.28, linewidths=0, zorder=3)
                if not few_units:
                    lo, hi = median_ci(vals, states, k)
                    axb.plot([xk, xk], [max(lo, R_LIM[0]), min(hi, R_LIM[1])], color=SRC_COLOR[k], lw=1.2,
                             alpha=0.85, solid_capstyle="butt", zorder=4)
                m = mk
                if DELTA == "arrow" and mk == MK_TOB and not few_units:
                    meds.append((xk, med)); continue
                axb.scatter(xk, med, s=20 - (3 if mk == MK_TOB else 0), marker=m,
                            facecolors="white" if few_units else SRC_COLOR[k], edgecolors=SRC_COLOR[k],
                            linewidths=0.9, zorder=5)
            if DR_TEXT:
                rt = ss[(ss.source == k) & (ss.normalization == "tobamovirus")].iloc[0]
                stars = "" if few_units else str(rt.stars if isinstance(rt.stars, str) else "")
                n_sites = bk.site_name.nunique()
                n_txt = f"{n_sites} ({bk.state.nunique()})"   # states for every source, for parallel display
                xt = X(x0 + (off_a[k] + 0.5) * cw)   # lane centre in figure coordinates
                fig.text(xt, Y(TROW[0]), f"{rt.median_delta_r:+.2f}{stars}", fontsize=FS_TICK + 0.5,
                         color=SRC_COLOR[k], ha="center", va="center")
                fig.text(xt, Y(TROW[1]), n_txt, fontsize=FS_TICK + 0.5, color="#444444", ha="center", va="center")
            (x0_, m0), (x1_, m1) = meds   # same series before and after normalization
            if DELTA == "line":
                axb.plot([x0_, x1_], [m0, m1], color=SRC_COLOR[k], lw=0.8, zorder=5.5,   # above the markers: centre to centre
                         solid_capstyle="butt")
            elif DELTA == "arrow":
                axb.annotate("", xy=(x1_, m1), xytext=(x0_, m0), zorder=6,
                             arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=SRC_COLOR[k],
                                             lw=1.0, shrinkA=3.2, shrinkB=0))
            elif DELTA == "band":
                lo_, hi_ = sorted((m0, m1))
                axb.add_patch(mpl.patches.Rectangle((x0_ - 0.035, lo_), x1_ - x0_ + 0.07, hi_ - lo_, color=SRC_COLOR[k],
                                                    alpha=0.20, lw=0, zorder=2.5))
        axb.set_xlim(-0.5, 0.5)
        if DR_TEXT:   # a small table under panel a: rules span each column like its axes, labels left of the spine
            for yl in (TROW[0] - 0.085, (TROW[0] + TROW[1]) / 2, TROW[1] + 0.085):
                fig.add_artist(Line2D([X(x0), X(x0 + cw)], [Y(yl), Y(yl)], color="#9a9a9a", lw=GRID_LW))
            for k in SOURCES:   # a hyphen where a comparison source has no data for this pathogen
                if k not in srcs:
                    for yy in TROW:
                        fig.text(X(x0 + (off_a[k] + 0.5) * cw), Y(yy), "-", fontsize=FS_TICK + 0.5, color="#666666",
                                 ha="center", va="center")
            if c == 0:
                for yy, lab in zip(TROW, ("Median ΔR", "Sites (states)")):
                    fig.text(X(LEFT_IN - 0.06), Y(yy), lab, fontsize=FS_TICK + 0.5, color="#1a1a1a", ha="right", va="center")
        axb.set_ylim(R_LIM[0], 1.06)   # y axis line ends exactly at -0.5   # room above 1 for the normalization names
        axb.set_xticks([])
        axb.set_yticks([-0.5, 0, 0.5, 1.0])
        axb.set_yticklabels(["-0.5", "0", "0.5", "1"] if c == 0 else [])
        axb.tick_params(axis="y", length=2.5 if c == 0 else 0, width=0.7, labelsize=FS_TICK)
        axb.set_title(panel, fontsize=FS_TITLE, pad=3)
        if c == 0:
            axb.set_ylabel("Spearman R", fontsize=FS_LAB, labelpad=3)

        # below: median delta-R with 95% CI per normalization
        axf.axvline(0, color="#333333", lw=0.7, ls=(0, (3, 2)), zorder=1)
        if SHADE_IMPROVED:
            axf.axvspan(0, D_LIM[1], color=TINT, lw=0, zorder=0)
        for i_row in range(1, len(NORMS), 2):   # alternate rows banded, so rows read as categories, not a y scale
            axf.axhspan(i_row - 0.5, i_row + 0.5, color="#000000", alpha=0.045, lw=0, zorder=0.4)
        for xg in ((-0.5, 0.5, 1.0) if VGRID_B else ()):   # light vertical gridlines at the ticks
            axf.axvline(xg, color="#d8d0bd" if (xg > 0 and SHADE_IMPROVED) else "#dcdcdc", lw=GRID_LW, zorder=0.5)
        for k in srcs:
            g = ss[ss.source == k].set_index("normalization").reindex(NORMS)
            col = SRC_COLOR[k]
            sk = sites[(sites.panel == panel) & (sites.source == k)]
            for n in NORMS:
                r = g.loc[n]
                y = YPOS[n] + off[k]
                v = sk[sk.mgs_normalization == n].dr.values
                inside = (v >= D_LIM[0]) & (v <= D_LIM[1])
                axf.scatter(v[inside], y + rng.uniform(-0.07, 0.07, inside.sum()), s=3.2, color=col,
                            alpha=0.26, linewidths=0, zorder=1.5, clip_on=False)
                for mask, xe, mk in ((v < D_LIM[0], D_LIM[0], "<"), (v > D_LIM[1], D_LIM[1], ">")):   # centred on the axis edge
                    if mask.any():  # sites beyond the axis range, drawn at the edge
                        axf.scatter(np.full(mask.sum(), xe), y + rng.uniform(-0.07, 0.07, mask.sum()),
                                    marker=mk, s=4, color=col, alpha=0.22, linewidths=0, zorder=1.5, clip_on=False)
                tested = pd.notna(r.median_delta_r_ci95_low)
                ns = tested and show_sig and not r.sig   # open = < 6 units (both panels); half-filled = not significant
                if tested:
                    axf.plot([max(r.median_delta_r_ci95_low, D_LIM[0]),
                              min(r.median_delta_r_ci95_high, D_LIM[1])], [y, y], color=col, lw=1.2, alpha=0.85,
                             solid_capstyle="butt", zorder=2)
                axf.plot([r.median_delta_r], [y], ls="", marker="o", ms=5.0, mec=col, mew=0.9,
                         mfc=col if tested else "white", fillstyle="left" if ns else "full",
                         markerfacecoloralt="white", zorder=3, clip_on=False)
        axf.set_title(panel, fontsize=FS_TITLE, pad=3)   # same size and colour as panel a
        axf.set_xlim(*D_LIM)   # axis line runs exactly from -0.5 to +1
        axf.set_ylim(max(YPOS.values()) + 0.55, -0.55)
        axf.set_xticks([-0.5, 0, 0.5, 1.0])
        axf.set_xticklabels(["-0.5", "0", "+0.5", "+1"])
        tl = axf.get_xticklabels()   # end labels aligned inward so neighbouring columns' labels do not collide
        tl[0].set_horizontalalignment("left"); tl[-1].set_horizontalalignment("right")
        axf.set_yticks([YPOS[n] for n in NORMS])
        axf.set_yticklabels([LABEL[n] for n in NORMS] if c == 0 else [])
        if c == 0:
            first = (axb, axf)
        last = (axb, axf)

    # panel letters with titles, and a legend under each title (Figure 4 style)
    kw = dict(frameon=False, fontsize=FS_LEG, handletextpad=0.4, borderaxespad=0)
    xl = X(LEFT_IN - 0.02)
    for y_in, letter_, title in ((0.16, "a", "WW-MGS correlation before (" + LABEL["ra"] + ") and after (" + LABEL["tobamovirus"] + ") normalization"),
                                 (b_top - 0.72, "b", "Change in WW-MGS correlation by normalization")):
        fig.text(X(0.04), Y(y_in), letter_, fontsize=FS_LET, fontweight="bold", ha="left", va="center")
        fig.text(X(LEFT_IN), Y(y_in), title, fontsize=FS_TITLE + 1, ha="left", va="center")
    # panel a legend in columns, like panel b: the medians stacked on the left, the sources on the right
    ha2 = [Line2D([], [], marker="o", ls="-", lw=1.2, ms=4.2, color="#666666", label=LABEL["ra"] + " median, 95% CI"),
           (Line2D([], [], marker=">", ls="-", lw=1.0, ms=4.5, color="#666666", label="Arrow to " + LABEL["tobamovirus"] + " median; 95% CI")
            if DELTA == "arrow" else
            Line2D([], [], marker=MK_TOB, ls="-", lw=1.2, ms=4.0, color="#666666", label=LABEL["tobamovirus"] + " median, 95% CI")),
           (Line2D([], [], marker="o", ls="", ms=4.2, color="#666666", mfc="white"),
            Line2D([], [], marker=MK_TOB, ls="", ms=3.9, color="#666666", mfc="white"))]
    ha2_labels = [h.get_label() for h in ha2[:2]] + ["< 6 sites or states (no CI)"]
    if DELTA == "band":
        ha2.append(Patch(facecolor="#9a9a9a", alpha=0.35, lw=0, label="Change from " + LABEL["ra"]))
    leg_a = fig.legend(handles=ha2, labels=ha2_labels + [h.get_label() for h in ha2[3:]], loc="upper left",
                       bbox_to_anchor=(xl, Y(0.30)), ncol=len(ha2), handlelength=1.6, columnspacing=1.0,
                       handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)}, **{**kw, "labelspacing": 0.3})
    x_a = leg_a.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
    ha_ = [Line2D([], [], marker="s", ls="", ms=5, mfc=SRC_COLOR[k], mec=SRC_COLOR[k], label=SRC_LABEL[k]) for k in SOURCES]
    if si:
        fig.legend(handles=ha_, loc="upper left", bbox_to_anchor=(xl, Y(0.50)), ncol=3, handlelength=1.3,
                   title="Comparison source", title_fontsize=FS_LEG, alignment="left", columnspacing=1.0,
                   **{**kw, "labelspacing": 0.3})
    else:
        fig.legend(handles=ha_, loc="upper right", bbox_to_anchor=(X(fw - RIGHT_IN), Y(0.035)), ncol=1, handlelength=1.3,
                   title="Comparison source", title_fontsize=FS_LEG, alignment="left",
                   **{**kw, "labelspacing": 0.3})   # applies to both panels, so it sits at the right
    hb_ = [Line2D([], [], marker="o", ls="-", lw=1.2, ms=4.2, color="#666666", label="95% CI, adjusted p < 0.05"),
           Line2D([], [], marker="o", ls="-", lw=1.2, ms=4.6, color="#666666", fillstyle="left", markerfacecoloralt="white",
                  label="95% CI, not significant"),
           Line2D([], [], marker="o", ls="", ms=4.2, color="#666666", mfc="white", label="< 6 sites or states (no CI)")]
    leg_b = fig.legend(handles=hb_, loc="upper left", bbox_to_anchor=(xl, Y(b_top - 0.60)), ncol=3, columnspacing=1.0,
                       handlelength=1.6, **{**kw, "labelspacing": 0.3})
    tri = (Line2D([], [], marker="<", ls="", ms=3.6, color="#9a9a9a"), Line2D([], [], marker=">", ls="", ms=3.6, color="#9a9a9a"))
    fig.legend(handles=([Patch(facecolor=TINT, edgecolor="none", lw=0)] if SHADE_IMPROVED else []) + [tri],
               labels=(["Improved by normalization"] if SHADE_IMPROVED else []) + ["Site value beyond axis range"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.05)},  # off-axis key
               loc="upper left", bbox_to_anchor=(xl, Y(b_top - 0.42)), handlelength=1.6, ncol=2, columnspacing=1.0,
               **{**kw, "labelspacing": 0.3})
    fig.text(X(LEFT_IN + (COL_IN * len(panels) - GAP_IN) / 2), Y(fh - 0.12),
             "Change in Spearman R relative to " + LABEL["ra"] + " (ΔR)", fontsize=FS_LAB, ha="center", va="center")
    OUT.mkdir(exist_ok=True)
    stem = OUT / (("si_fig_S18_v2_draft" if si else "fig3_v2_draft") + ("" if DELTA == "line" else f"_{DELTA}") + ("_drtext" if DR_TEXT else ""))
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.pdf")
    print("wrote", f"{stem}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sig", action="store_true", help="do not encode significance in tier b")
    ap.add_argument("--si", action="store_true", help="Supplementary Figure S18: the series not in Figure 3")
    ap.add_argument("--delta", choices=["line", "arrow", "band"], default="line", help="how panel a shows the change")
    ap.add_argument("--dr-text", action="store_true", help="write median dR, stars and n under each pair in panel a")
    a = ap.parse_args()
    DELTA = a.delta
    DR_TEXT = a.dr_text
    main(show_sig=not a.no_sig, si=a.si)
