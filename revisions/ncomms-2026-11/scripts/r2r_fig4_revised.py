"""Figure 4: tobamovirus genus-normalized WW-MGS as a trend-monitoring tool.

Styled to match Figures 1 and 2: bold lowercase panel letters, short regular-weight
titles only where they name what a subplot shows, frameless legends, Arial, sized for
a 7.2 in (two-column) print width.

a  Per-site Spearman R with A_Tobamovirus against R with A_total, one scatter per comparison
   source, coloured by pathogen; every site x
   pathogen (rotavirus vs Cosmos excluded). Points in the shaded region above the diagonal
   improved.
b  At sites with both WW-MGS and WW-PCR, on shared weeks: per-site Spearman R with the same
   clinical comparator for raw WW-PCR, PMMoV-normalized WW-PCR (sites reporting PMMoV only),
   WW-MGS A_total and WW-MGS A_Tobamovirus, median with 95% state-clustered bootstrap interval
   where at least six states contribute (r2r_paired_mgs_vs_pcr_detail.tsv, the data behind
   Supplementary Table S13). Light vertical gridlines at the x ticks.
c  SARS-CoV-2 time series at three of the five highlighted sites (lowest, middle and
   highest baseline concordance with Cosmos), five-week smoothed, each divided by its
   maximum over the plotted period.

Writes figures_draft/fig4_revised_draft.{png,pdf}.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.8   # sub/superscripts at 80% of the base size (matplotlib default 70%)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import r2r_engine as e  # noqa: E402
from inference import cluster_bootstrap_median_ci  # noqa: E402  (r2r_engine puts code/ on the path)

REV = REPO / "revisions" / "ncomms-2026-11"
OUT = REV / "figures_draft"
SRC_LABEL = {"pcr": "Wastewater PCR", "epic": "Epic Cosmos clinical encounters",
             "nhsn": "NHSN hospital admissions"}
SRC_SHORT = {"pcr": "WW-PCR", "epic": "Epic Cosmos", "nhsn": "NHSN"}
SRC_COLOR = {"pcr": "#1b9e77", "epic": "#d95f02", "nhsn": "#e7298a"}
# Pathogen palette: Set2 + Pastel1, avoiding the comparison-source colours (teal, orange,
# pink). The two pathogens
# the text discusses most (SARS-CoV-2, norovirus) get the strongest hues.
PATH_COLOR = {"SARS-CoV-2": "#3471ae", "Influenza A": "#9f7d4b", "Influenza B": "#8da0cb",
              "Influenza (combined)": "#d4b483", "RSV": "#a6d854", "HMPV": "#ffd92f",
              "Norovirus": "#8a629d", "Norovirus GII": "#8a629d", "Rotavirus": "#bdbdbd",
              "Enterovirus D68": "#b3cde3"}
PATH_ORDER = ["SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)", "RSV", "HMPV",
              "Norovirus", "Rotavirus", "Enterovirus D68"]
PATH_LABEL = {"Influenza (combined)": "Influenza A and B", "Enterovirus D68": "EV-D68"}
PCR_RAW, PCR_PMMOV = "$\\mathregular{_{raw}}$", "$\\mathregular{_{PMMoV}}$"
A_TOTAL, A_TOB = "$\\mathregular{A_{total}}$", "$\\mathregular{A_{Tobamovirus}}$"
SITES = ["Boston DITP North, MA", "Columbia WWTP, MO", "Riverside WQCP, CA"]
PAIRED = ["SARS-CoV-2", "Influenza A", "RSV"]   # --flu-ab adds influenza A and B
R_LIM = (-0.5, 1.0)
B_LIM = (-0.4, 1.04)   # a little room past 1 so the gridline and points at R = 1 are not clipped
MIN_UNITS = 6
TINT = "#f8f5ee"   # pale shading for the improved region in panel a (shared with Figure 3)
FS_TICK, FS_LAB, FS_TITLE, FS_LET, FS_LEG = 7.0, 8.5, 9.0, 12.0, 7.5   # shared with Figure 3




def add_pcr_pmmov(det, data):
    """Per-site Spearman R of PMMoV-normalized WW-PCR with the same clinical series, on the weeks
    of the paired analysis (r2r_analyses.paired_pcr) where PMMoV-normalized values exist. The
    Missouri NWSS sites report no PMMoV, so they drop out of this row."""
    by = {(cc["site_name"], cc["pathogen"], cc["source"]): cc for cc in data.cells}
    out = []
    for _, row in det.iterrows():
        cell, pcr = by[(row.site_name, row.pathogen, row.source)], by[(row.site_name, row.pathogen, "pcr")]
        if row.pcr_source == "wwscan":
            s = data.wwscan[(data.wwscan.site_name == row.site_name) & (data.wwscan.pathogen == row.pathogen)]
            wk = e.weekly(s.date.values, s.concentration_pmmov_norm.values, "log1p")
        else:
            s = data.nwss[(data.nwss.site_name == row.site_name) & (data.nwss.pathogen == row.pathogen)]
            wk = e.weekly(s.date.values, s.pcr_conc_pmmov_norm.values, "log1p")
        r = np.nan
        if wk is not None:
            mg = e.smooth(e.weekly_from_ids(cell["weeks"], e.ra_values(cell["mgs"], "ra")), kernel=e.MGS_KERNEL)
            j = pd.concat([e.smooth(cell["comp_wk"], kernel="arithmetic").rename("clin"), e.smooth(pcr["comp_wk"]).rename("pcr"),
                           mg.rename("ra"), e.smooth(wk).rename("pn")], axis=1, join="inner")
            if len(j) >= e.MIN_OVERLAP_WEEKS:
                r = e.spearman(j.pn.values, j.clin.values)
        out.append(r)
    det = det.assign(r_pcr_pmmov=out)
    det.to_csv(REV / "tables" / "r2r_fig4_paired_pcr_pmmov_detail.tsv", sep="\t", index=False)
    return det


def clean(ax, left=False):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_visible(left)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#333333")
        ax.spines[sp].set_linewidth(0.7)
    ax.tick_params(axis="x", length=2.5, width=0.7, labelsize=FS_TICK, pad=1.5)
    ax.tick_params(axis="y", length=2.5 if left else 0, width=0.7, labelsize=FS_TICK if left else FS_LAB, pad=2)


def three_ticks(ax, lo, hi):
    """Three date ticks on January/July month starts, spread across [lo, hi]."""
    best = None
    for step in (6, 12):
        months = pd.date_range(lo.to_period("M").to_timestamp(), hi, freq="MS")
        cand = [m for m in months if m >= lo and (m.month - 1) % step == 0]
        if len(cand) >= 3 and (best is None or len(cand) < len(best)):
            best = cand
    if best is None:
        best = cand
    k = len(best)
    ticks = [best[0], best[k // 2], best[-1]] if k > 3 else best
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))


def main(raw=False, cosmos_only=False, flu_ab=False):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
                         "font.size": FS_TICK, "text.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a",
                         "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a", "pdf.fonttype": 42})
    rng = np.random.default_rng(11)
    fw, fh = 7.2, 5.92
    fig = plt.figure(figsize=(fw, fh))
    X = lambda inch: inch / fw
    Y = lambda inch: 1 - inch / fh   # inches from the top
    kw = dict(frameon=False, fontsize=FS_LEG, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)

    def letter(x_in, y_in, s):
        fig.text(X(x_in), Y(y_in), s, fontsize=FS_LET, fontweight="bold", ha="left", va="center")

    # ---------------------------------------------------------------- a: site-level scatter, by source
    c = pd.read_csv(REPO / "tables" / "normalization_correlations.tsv", sep="\t")
    c = c[c.include & ~((c.pathogen == "Rotavirus") & (c.source == "epic"))]
    w = (c[c.mgs_normalization.isin(["ra", "tobamovirus"])]
         .pivot_table(index=["site_name", "pathogen", "source"], columns="mgs_normalization", values="spearman_r")
         .dropna().reset_index())
    LET_Y = 0.22   # line of the panel letters a and b
    a_left, a_size, a_top = 0.47, 1.38, 0.84
    a_pitch = (5.56 - a_top - a_size) / 2   # bottom scatter ends level with the bottom of panel c
    stats = {}
    for i, k in enumerate(("pcr", "epic", "nhsn")):
        ax = fig.add_axes([X(a_left), Y(a_top + i * a_pitch + a_size), X(a_size), a_size / fh])
        clean(ax, left=True)
        g = w[w.source == k]
        dr = g.tobamovirus - g.ra
        up, down, n = int((dr > 0).sum()), int((dr < 0).sum()), len(g)
        stats[k] = (up, down, n, dr[dr > 0].median(), dr[dr < 0].median())
        ax.fill_between(R_LIM, R_LIM, [R_LIM[1]] * 2, color=TINT, lw=0, zorder=0)
        ax.plot(R_LIM, R_LIM, color="#333333", lw=0.7, ls=(0, (3, 2)), zorder=1)
        for pth in reversed(PATH_ORDER + ["Norovirus GII"]):   # SARS-CoV-2 drawn last, on top
            q = g[g.pathogen == pth]
            if len(q):
                ax.scatter(q.ra, q.tobamovirus, s=9, color=PATH_COLOR[pth], alpha=0.9, linewidths=0.25,
                           edgecolors="white", zorder=3)
        ax.set_xlim(*R_LIM)
        ax.set_ylim(*R_LIM)
        ax.set_xticks([-0.5, 0, 0.5, 1])
        ax.set_yticks([-0.5, 0, 0.5, 1])
        ax.set_xticklabels(["-0.5", "0", "0.5", "1"] if i == 2 else [])
        ax.set_yticklabels(["-0.5", "0", "0.5", "1"])
        ax.set_aspect("equal")
        ax.set_title("WW-MGS vs " + SRC_SHORT[k], fontsize=FS_TITLE, pad=3)
        ax.text(1.04, 0.02,
                f"n = {n} ({g.site_name.nunique()} sites)\n"
                f"ΔR > 0: {100 * up / n:.0f}% (median {stats[k][3]:+.2f})\n"
                f"ΔR < 0: {100 * down / n:.0f}% (median {stats[k][4]:+.2f})",
                transform=ax.transAxes, fontsize=6.3, ha="right", va="bottom", linespacing=1.4)
        if i == 1:
            ax.set_ylabel(f"Spearman R with {A_TOB}", fontsize=FS_LAB, labelpad=2)
        if i == 2:
            ax.set_xlabel(f"Spearman R with {A_TOTAL}", fontsize=FS_LAB, labelpad=2)
    letter(0.02, LET_Y, "a")
    fig.text(X(a_left), Y(LET_Y), "Tobamovirus normalization", fontsize=FS_TITLE + 1, ha="left", va="center")
    ha_ = [Line2D([], [], marker="o", ls="", ms=4, mfc=PATH_COLOR[p], mec="white", mew=0.3,
                  label=PATH_LABEL.get(p, p)) for p in PATH_ORDER]
    key = [Line2D([], [], marker="o", ls="", ms=4, mfc="#1a1a1a", mec="white", mew=0.3,
                  label="One site, one pathogen"),
           Patch(facecolor=TINT, edgecolor="none", lw=0, label="Improved by normalization")]
    lx = X(a_left + a_size + 0.04)
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(X(a_left - 0.03), Y(LET_Y + 0.13)), ncol=1,
               **{**kw, "labelspacing": 0.35})
    fig.legend(handles=ha_, loc="upper left", bbox_to_anchor=(lx, Y(a_top - 0.02)),
               ncol=1, title="Pathogen", title_fontsize=FS_LEG, alignment="left",
               **{**kw, "labelspacing": 0.45})

    # ---------------------------------------------------------------- b: WW-PCR and WW-MGS against clinical data
    det = pd.read_csv(REV / "tables" / "r2r_paired_mgs_vs_pcr_detail.tsv", sep="\t")
    det = det[~((det.pathogen == "Rotavirus") & (det.source == "epic"))]
    data = e.Data()
    det = add_pcr_pmmov(det[det.pathogen.isin(PAIRED)], data)
    paired = list(PAIRED)
    if flu_ab:   # trial: influenza A and B (WW-PCR A + B summed at WastewaterSCAN sites) beside influenza A
        paired.insert(2, "Influenza A and B")
        fab = pd.read_csv(REV / "tables" / "r2r_fig4_paired_flu_combined_detail.tsv", sep="\t")
        det = pd.concat([det, fab], ignore_index=True)
    if cosmos_only:
        det = det[det.source == "epic"]
    rows = [("r_pcr_raw", "WW-PCR" + PCR_RAW), ("r_pcr_pmmov", "WW-PCR" + PCR_PMMOV), ("r_mgs_total", "WW-MGS, " + A_TOTAL), ("r_mgs_tobamovirus", "WW-MGS, " + A_TOB)]
    ypos = {"r_pcr_raw": 0.0, "r_pcr_pmmov": 1.0, "r_mgs_total": 2.2, "r_mgs_tobamovirus": 3.2}
    b_left, b_w, b_gap, b_h, b_top = 4.16, 0.95, 0.07, 1.55, 0.98
    if flu_ab:
        b_w = (3 * 0.95 + 2 * 0.07 - 3 * b_gap) / 4
    for i, path in enumerate(paired):
        ax = fig.add_axes([X(b_left + i * (b_w + b_gap)), Y(b_top + b_h), X(b_w), b_h / fh])
        clean(ax)
        ax.axhline((ypos["r_pcr_pmmov"] + ypos["r_mgs_total"]) / 2, color="#9a9a9a", lw=0.6, zorder=1)
        for xg in (0, 0.5, 1):   # light vertical gridlines at the x ticks
            ax.axvline(xg, color="#e3e3e3", lw=0.6, zorder=0)
        srcs = [k for k in ("epic", "nhsn") if ((det.pathogen == path) & (det.source == k)).any()]
        # fixed slots so Epic Cosmos and NHSN sit at the same height in every column, even when one is missing
        off = {"epic": -0.14, "nhsn": 0.14} if not cosmos_only else {k: 0.0 for k in srcs}
        for k in srcs:
            g = det[(det.pathogen == path) & (det.source == k)]
            col = SRC_COLOR[k]
            tested = g.state.nunique() >= MIN_UNITS
            for key, _ in rows:
                y = ypos[key] + off[k]
                gk = g.dropna(subset=[key])
                v = gk[key].values
                tested = gk.state.nunique() >= MIN_UNITS
                ax.scatter(np.clip(v, B_LIM[0] + 0.03, None), y + rng.uniform(-0.07, 0.07, len(v)), s=3.5,
                           color=col, alpha=0.30, linewidths=0, zorder=2)
                if tested:
                    _, lo, hi = cluster_bootstrap_median_ci(v, gk.state.values)
                    ax.plot([max(lo, B_LIM[0]), min(hi, B_LIM[1])], [y, y], color=col, lw=1.2, alpha=0.85,
                            solid_capstyle="butt", zorder=3)
                ax.scatter(np.median(v), y, s=20 if tested else 17, marker="o" if tested else "D",
                           facecolors=col if tested else "white", edgecolors=col, linewidths=1.0, zorder=4)
        ax.set_xlim(*B_LIM)
        ax.set_ylim(3.82, -0.6)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([ypos[k] for k, _ in rows])
        ax.set_yticklabels([lab for _, lab in rows] if i == 0 else [])
        ax.set_title("Influenza\nA and B" if (path == "Influenza A and B" and flu_ab) else path, fontsize=FS_TITLE, pad=3)
    bx_mid = b_left + (len(paired) * b_w + (len(paired) - 1) * b_gap) / 2
    fig.text(X(bx_mid), Y(b_top + b_h + 0.30), "Spearman R with Epic Cosmos" if cosmos_only else "Spearman R with clinical data",
             fontsize=FS_LAB, ha="center", va="center")
    letter(2.92, LET_Y, "b")
    b_hdr = 5.30   # title and legend share one centre line, over the panel b columns
    fig.text(X(b_hdr), Y(LET_Y), "WW-MGS and WW-PCR concordance with " + ("Epic Cosmos" if cosmos_only else "clinical data"),
             fontsize=FS_TITLE + 1, ha="center", va="center")
    h = [Line2D([], [], marker="s", ls="", ms=5, mfc=SRC_COLOR[k], mec=SRC_COLOR[k], label=SRC_SHORT[k])
         for k in (() if cosmos_only else ("epic", "nhsn"))]
    h += [Line2D([], [], marker="o", ls="-", lw=1.2, ms=4.2, color="#666666", label="median, 95% CI"),
          Line2D([], [], marker="D", ls="", ms=3.8, color="#666666", mfc="white", label="< 6 states")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(X(b_hdr), Y(LET_Y + 0.35)), ncol=2,
               **{**kw, "columnspacing": 0.9, "handlelength": 1.6, "labelspacing": 0.35})

    # ---------------------------------------------------------------- c: SARS-CoV-2 time series
    by = {(cc["site_name"], cc["pathogen"], cc["source"]): cc for cc in data.cells}
    stab = c[(c.pathogen == "SARS-CoV-2")].set_index(["site_name", "source", "mgs_normalization"])
    rtab = stab.spearman_r

    def stat_line(key):
        r, pv, n = stab.loc[key, ["spearman_r", "spearman_p", "n_weeks"]]
        stars = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        return f"R = {r:.2f}{stars} (n = {int(n)})"
    c_letter_y = 3.24
    c_leg_y = c_letter_y + 0.20   # legend rows start below the panel title
    c_left, c_w, c_gap, c_h, c_vgap, c_top = 3.12, 1.29, 0.10, 0.78, 0.10, 3.90

    def to_date(idx):
        return [pd.Timestamp.fromordinal(int(i) * 7) for i in idx]

    for j, site in enumerate(SITES):
        cell = by[(site, "SARS-CoV-2", "epic")]
        pcr = by[(site, "SARS-CoV-2", "pcr")]
        clin = e.smooth(cell["comp_wk"], kernel="arithmetic")
        pc = e.smooth(pcr["comp_wk"])
        lo_wk, hi_wk = cell["weeks"].min(), cell["weeks"].max()
        for r, (norm, lab) in enumerate((("ra", A_TOTAL), ("tobamovirus", A_TOB))):
            ax = fig.add_axes([X(c_left + j * (c_w + c_gap)), Y(c_top + (r + 1) * c_h + r * c_vgap), X(c_w), c_h / fh])
            clean(ax)
            wk_raw = e.weekly_from_ids(cell["weeks"], e.ra_values(cell["mgs"], norm))
            mg = e.smooth(wk_raw, kernel=e.MGS_KERNEL)
            if raw:   # unsmoothed weekly WW-MGS values, on the same scale as the smoothed line
                top = mg[(mg.index >= lo_wk) & (mg.index <= hi_wk)].max()
                rv = (np.expm1(wk_raw) if e.MGS_KERNEL == "log1p" else wk_raw) / top
                ax.scatter(to_date(rv.index), np.clip(rv.values, None, 1.33), s=3, color="#1a1a1a",
                           alpha=0.22, linewidths=0, zorder=1.5, clip_on=False)
            for ser, col, ls, lw, z in ((clin, SRC_COLOR["epic"], (0, (3, 1.6)), 1.1, 3),
                                         (pc, SRC_COLOR["pcr"], "-", 1.0, 2), (mg, "#1a1a1a", "-", 1.4, 4)):
                ser = ser[(ser.index >= lo_wk) & (ser.index <= hi_wk)]
                ax.plot(to_date(ser.index), ser.values / ser.max(), color=col, ls=ls, lw=lw, zorder=z,
                        alpha=0.9 if col != "#1a1a1a" else 1)
            ax.set_ylim(0, 1.45)   # y = 0 sits on the x axis; headroom above 1 for the statistics
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_bounds(0, 1)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["0", "max"] if j == 0 else [])
            ax.tick_params(axis="y", length=2.5, width=0.7, labelsize=FS_TICK, pad=2)
            d0 = pd.Timestamp.fromordinal(int(lo_wk) * 7)
            d1 = pd.Timestamp.fromordinal(int(hi_wk) * 7)
            three_ticks(ax, d0, d1)
            for yr in range(d0.year - 1, d1.year + 1):   # Figure 1's season shading, stopped at the max line
                for a0, a1, col in ((f"{yr}-12-01", f"{yr + 1}-03-01", "#E6F2FF"), (f"{yr}-06-01", f"{yr}-09-01", "#FFF3B0")):
                    s0, s1 = max(pd.Timestamp(a0), d0), min(pd.Timestamp(a1), d1)
                    if s0 < s1:
                        ax.fill_between([s0, s1], 0, 1, color=col, alpha=0.3, lw=0, zorder=0)
            ax.tick_params(axis="x", labelsize=6.6)
            if r == 0:
                ax.set_xticklabels([])
                ax.set_title(site.split(",")[0].replace(" WWTP", "").replace(" WQCP", "") + ", " + site.split(", ")[1],
                             fontsize=FS_TITLE, pad=3)
            if j == 0:
                ax.text(-0.13, 0.35, lab, transform=ax.transAxes, fontsize=FS_LAB, ha="right", va="center")
            for yy, k in ((0.99, "epic"), (0.865, "pcr")):   # R, p and n of WW-MGS against each source
                ax.text(0.0, yy, stat_line((site, k, norm)), transform=ax.transAxes, fontsize=6.6,
                        color=SRC_COLOR[k], ha="left", va="top")
    letter(2.30, c_letter_y, "c")
    fig.text(X(c_left), Y(c_letter_y), "SARS-CoV-2 trends by measurement source and normalization", fontsize=FS_TITLE + 1, ha="left", va="center")
    cx_mid = c_left + (3 * c_w + 2 * c_gap) / 2
    hc_ = [Line2D([], [], ls="-", lw=1.4, color="#1a1a1a", label="WW-MGS"),
           Line2D([], [], ls=(0, (3, 1.6)), lw=1.1, color=SRC_COLOR["epic"], label="Epic Cosmos"),
           Line2D([], [], ls="-", lw=1.0, color=SRC_COLOR["pcr"], label="WW-PCR")]
    lx_c = c_left - 0.03   # flush with the y spine of the left-hand column
    fig.legend(handles=hc_, loc="center left", bbox_to_anchor=(X(lx_c), Y(c_leg_y)), ncol=3,
               **{**kw, "columnspacing": 1.2, "handlelength": 1.8})
    seasons = [Patch(facecolor=mpl.colors.to_rgba("#E6F2FF", 0.3), edgecolor="none", lw=0, label="Winter"),
               Patch(facecolor=mpl.colors.to_rgba("#FFF3B0", 0.3), edgecolor="none", lw=0, label="Summer")]
    # (add_seasonal_shading colours at its alpha of 0.3)
    fig.legend(handles=seasons, loc="center left", bbox_to_anchor=(X(5.80), Y(c_leg_y)), ncol=2,   # same row as the lines
               **{**kw, "labelspacing": 0.45, "handlelength": 1.4})
    # one line, with each source name in the colour of its R labels
    rend = fig.canvas.get_renderer()
    x_px = X(c_left) * fig.bbox.width
    for txt, col, wt in (("R: Spearman R of ", "#1a1a1a", "normal"), ("WW-MGS", "black", "normal"),
                         (" with ", "#1a1a1a", "normal"), ("Epic Cosmos", SRC_COLOR["epic"], "normal"),
                         (" and ", "#1a1a1a", "normal"), ("WW-PCR", SRC_COLOR["pcr"], "normal"),
                         ("; n = weeks", "#1a1a1a", "normal")):
        t = fig.text(x_px / fig.bbox.width, Y(c_leg_y + 0.16), txt, fontsize=FS_LEG, color=col, fontweight=wt,
                     ha="left", va="center")
        x_px = t.get_window_extent(rend).x1

    OUT.mkdir(exist_ok=True)
    stem = OUT / ("fig4_revised_draft" + ("_raw_points" if raw else "") + ("_cosmos_only" if cosmos_only else "") + ("_fluab" if flu_ab else ""))
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.pdf")
    print("wrote", f"{stem}.png")
    for k, v in stats.items():
        print(k, "improved %d, reduced %d of %d; median gain %+.3f, median loss %+.3f" % v)


if __name__ == "__main__":
    main(raw="--raw" in sys.argv, cosmos_only="--cosmos-only" in sys.argv, flu_ab="--flu-ab" in sys.argv)
