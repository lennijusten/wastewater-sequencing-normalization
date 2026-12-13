"""Figure 1 at print size (7.2 in wide). Writes a preview to figures_draft/; --final also writes the Figure 1 files."""
import sys, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.transforms as mtransforms
import matplotlib.colors as mcolors
import matplotlib._mathtext as _mathtext
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
import plot_normalization_motivation as nm
warnings.simplefilter("ignore")
_mathtext.SHRINK_FACTOR = 0.8
REV = Path(__file__).resolve().parents[1]
FS_TICK, FS_LAB, FS_TITLE, FS_LET, FS_LEG, FS_STAT = 7.5, 9.0, 10.0, 12.0, 8.0, 7.5
INK = "#1a1a1a"
# Paper palette: WW-MGS black and Epic Cosmos orange (Figures 3 and 4); PMMoV steel blue (its colour in
# Figure 2a); rRNA a neutral grey (the denominator, not a finding); toy taxa in hues used nowhere else.
C_PMMOV, C_RRNA = "#5B8DB8", "#c8963e"   # PMMoV steel blue (as in Figure 2a); rRNA ochre
C_A, C_B = C_PMMOV, C_RRNA               # toy: constant Taxon A plays PMMoV, dominant Taxon B plays rRNA
C_EPIC = "#d95f02"                     # Epic Cosmos, as in Figures 3 and 4
WINTER, SUMMER = "#E6F2FF", "#FFF3B0"
A_TOTAL, A_PMMOV = r"$\mathregular{A_{total}}$", r"$\mathregular{A_{PMMoV}}$"
W, H = 7.2, 4.3
X = lambda x: x / W
Y = lambda y: 1 - y / H


def axes_in(fig, l, t, r, b):
    return fig.add_axes([X(l), Y(b), X(r) - X(l), Y(t) - Y(b)])


def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom", "right"): ax.spines[s].set_linewidth(0.7); ax.spines[s].set_color("#333333")
    ax.tick_params(length=2.5, width=0.7, labelsize=FS_TICK, pad=1.5, color="#333333")


def over_ticks(fig, ax, dx_pt):
    """Axes coordinates shifted sideways by dx_pt points, so a multiplier sits over the tick-label column."""
    return ax.transAxes + mtransforms.ScaledTranslation(dx_pt / 72, 0, fig.dpi_scale_trans)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def three_ticks(ax, lo, hi, labels=True):
    months = pd.date_range(lo.to_period("M").to_timestamp(), hi, freq="MS")
    t = [m for m in months if m >= lo and m.month in (1, 7)]
    ax.set_xticks(t)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y") if labels else plt.NullFormatter())


def shade(ax, lo, hi, top=None):
    for yr in range(lo.year - 1, hi.year + 1):
        for a0, a1, col in ((f"{yr}-12-01", f"{yr + 1}-03-01", WINTER), (f"{yr}-06-01", f"{yr}-09-01", SUMMER)):
            s0, s1 = max(pd.Timestamp(a0), lo), min(pd.Timestamp(a1), hi)
            if s0 < s1:
                if top is None: ax.axvspan(s0, s1, color=col, alpha=0.3, lw=0, zorder=0)
                else: ax.fill_between([s0, s1], 0, top, color=col, alpha=0.3, lw=0, zorder=0)


def toy_panel(fig, toy, l, t, r, b, relative):
    lw = 1.3
    ax = axes_in(fig, l, t, r - 0.57, b)
    axb = axes_in(fig, r - 0.46, t, r, b)
    tt, si = toy["t"], toy["sample_idx"]
    ya, yb = (toy["ra_a"], toy["ra_b"]) if relative else (toy["taxon_a"], toy["taxon_b"])
    ax.plot(tt, ya, color=C_A, lw=lw, zorder=4); ax.plot(tt, yb, color=C_B, lw=lw, zorder=3)
    for yy, cc in ((ya, C_A), (yb, C_B)):
        ax.scatter(tt[si], yy[si], color=INK, s=7, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(*((0.01, 1.5) if relative else (15, 1.1e4)))
    ax.set_xticks(tt[si]); ax.set_xticklabels(toy["sample_labels"])
    ax.set_xlabel("Time", fontsize=FS_LAB, labelpad=1)
    ax.set_ylabel("Relative abundance\n(reads / total reads)" if relative else "Abundance (arb. units)",
                  fontsize=FS_LAB, labelpad=2)
    style(ax)
    bx = np.arange(3)
    if relative:
        axb.bar(bx, toy["ra_a"][si], width=0.7, color=C_A)
        axb.bar(bx, toy["ra_b"][si], width=0.7, bottom=toy["ra_a"][si], color=C_B)
        axb.set_ylim(0, 1)
    else:
        axb.bar(bx - 0.17, toy["taxon_a"][si], width=0.34, color=C_A)
        axb.bar(bx + 0.17, toy["taxon_b"][si], width=0.34, color=C_B)
        axb.set_yscale("log"); axb.set_ylim(ax.get_ylim())
    axb.set_xticks(bx); axb.set_xticklabels(toy["sample_labels"])
    style(axb); axb.spines["left"].set_visible(False)
    axb.tick_params(axis="y", which="both", left=False, labelleft=False); axb.tick_params(axis="x", length=0)
    axb.yaxis.set_minor_locator(plt.NullLocator())
    return ax


def panel_c(fig, prep, l, t, r, b):
    lo, hi = prep["display_date_min"], prep["date_max"]
    sk = prep["site_kraken"]; disp = sk[sk["date"] >= lo]
    ax = axes_in(fig, l, t, r, b); ax2 = ax.twinx()
    shade(ax, lo, hi)
    ax.scatter(disp["date"], disp["rrna_fraction"], color=C_RRNA, s=4, alpha=0.4, edgecolors="none", zorder=3)
    ax2.scatter(disp["date"], disp["pmmov_fraction"] * 1e3, color=C_PMMOV, s=4, alpha=0.35, marker="s", edgecolors="none", zorder=3)
    for a, col, c, k in ((ax, "rrna_fraction", C_RRNA, 1), (ax2, "pmmov_fraction", C_PMMOV, 1e3)):
        sm = nm.calculate_mmwr_smoothed_trend(sk[sk[col].notna()], "date", col, kernel=nm.MGS_KERNEL)
        sm = sm[pd.to_datetime(sm["date"]) >= lo]
        a.plot(pd.to_datetime(sm["date"]), sm["smoothed_values"] * k, color=c, lw=1.3, zorder=4)
    ax.set_xlim(lo - pd.Timedelta(days=14), hi + pd.Timedelta(days=14))
    ax.set_ylabel("rRNA fraction", fontsize=FS_LAB, color=C_RRNA, labelpad=2)
    ax2.set_ylabel("PMMoV fraction", fontsize=FS_LAB, color=C_PMMOV, labelpad=3)
    ax.set_ylim(0.15, 1.0); ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax2.set_ylim(-0.1, 1.3); ax2.set_yticks([0, 0.4, 0.8, 1.2])
    style(ax); style(ax2); ax2.spines["right"].set_visible(True); ax2.spines["left"].set_visible(False)
    ax2.text(1, 1.02, r"×10$^{\mathregular{-3}}$", transform=ax2.transAxes, ha="center", va="bottom", fontsize=FS_TICK)
    three_ticks(ax, lo, hi)
    return ax


def panel_d(fig, prep, l, t, r, b):
    sk = prep["site_kraken"]
    v = sk[sk["rrna_fraction"].notna() & sk["pmmov_fraction"].notna()]
    x, y = v["rrna_fraction"].values, v["pmmov_fraction"].values * 1e3
    ax = axes_in(fig, l, t, r, b)
    ax.scatter(x, y, color="#888888", s=6, alpha=0.6, edgecolors="none", zorder=3)
    c = np.polyfit(x, y, 1); xf = np.linspace(x.min(), x.max(), 50)
    ax.plot(xf, np.polyval(c, xf), color="#777777", lw=0.8, ls="--", zorder=2)
    rr, p = spearmanr(x, y)
    ax.text(1.0, 1.02, f"R = {rr:.2f}{stars(p)} (n = {len(v)})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS_STAT)
    ax.set_xlim(0.15, 1.0); ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(-0.1, 1.3); ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.set_xlabel("rRNA fraction", fontsize=FS_LAB, labelpad=1)
    ax.set_ylabel("PMMoV fraction", fontsize=FS_LAB, labelpad=2)
    ax.text(0, 1.02, r"×10$^{\mathregular{-3}}$", transform=ax.transAxes, ha="center", va="bottom", fontsize=FS_TICK)
    style(ax)
    return ax


def panel_trend(fig, prep, col, l, t, r, b, xlabels):
    lo, hi = prep["display_date_min"], prep["date_max"]
    ax = axes_in(fig, l, t, r, b); ax2 = ax.twinx()
    shade(ax2, lo, hi)   # on the back axes, so the shading sits under both lines
    valid = prep["site_mgs"][prep["site_mgs"][col].notna()]
    mg = nm.calculate_mmwr_smoothed_trend(valid, "date", col, kernel=nm.MGS_KERNEL)
    cl = prep["clinical_smoothed"]
    r_, p_, n_ = nm._compute_corr(mg, cl)
    win = lambda d: d[(pd.to_datetime(d["date"]) >= lo) & (pd.to_datetime(d["date"]) <= hi)]
    m, c = win(mg), win(cl)
    exp = int(np.floor(np.log10(m["smoothed_values"].max())))
    ax.plot(pd.to_datetime(m["date"]), m["smoothed_values"] / 10 ** exp, color=INK, lw=1.4, zorder=4)
    ax2.plot(pd.to_datetime(c["date"]), c["smoothed_values"], color=C_EPIC, ls=(0, (3, 1.6)), lw=1.4, alpha=0.9, zorder=3)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    top = m["smoothed_values"].max() / 10 ** exp
    ax.set_ylim(0, top * 1.12); ax2.set_ylim(0, c["smoothed_values"].max() * 1.12)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax2.set_yticks([0, 1000, 2000]); ax2.set_yticklabels(["0", "1k", "2k"])
    ax.text(0, 1.02, rf"×10$^{{\mathregular{{{exp}}}}}$", transform=ax.transAxes, ha="center", va="bottom", fontsize=FS_TICK)
    ax.text(1, 1.02, f"R = {r_:.2f}{stars(p_)} (n = {n_})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS_STAT)
    ax.set_ylabel("WW-MGS", fontsize=FS_LAB, labelpad=2)
    ax2.set_ylabel("Clinical encounters", fontsize=FS_LAB, color=C_EPIC, labelpad=3)
    ax.set_xlim(lo - pd.Timedelta(days=14), hi + pd.Timedelta(days=14))
    style(ax); style(ax2); ax2.spines["right"].set_visible(True); ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", colors=C_EPIC); ax2.spines["right"].set_color(C_EPIC)
    three_ticks(ax, lo, hi, labels=xlabels)
    return ax


def main(final=False):
    plt.rcParams.update({"font.size": FS_TICK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    prep = nm._prepare_site_data(); toy = nm.generate_toy_model_data()
    fig = plt.figure(figsize=(W, H))
    letter = lambda x, y, s: fig.text(X(x), Y(y), s, fontsize=FS_LET, fontweight="bold", ha="left", va="center")
    title = lambda x, y, s: fig.text(X(x), Y(y), s, fontsize=FS_TITLE, ha="left", va="center")
    leg = dict(frameon=False, fontsize=FS_LEG, borderaxespad=0, handletextpad=0.4, columnspacing=1.0)
    # panel sizes follow the original Figure 1: every plot 1.18 in tall; toy 1.18 + 0.46 in, the others 1.75 in wide
    R1, R2 = 0.12, 2.36                        # title rows
    T1, B1, T2, B2 = 0.68, 1.86, 2.74, 3.92    # plot rows
    LEG = 0.36                                 # legend row under the top titles

    # column 1: toy model
    L1, R1x = 0.48, 2.23
    letter(0.0, R1, "a"); title(L1, R1, "Absolute abundance")
    toy_panel(fig, toy, L1, T1, R1x, B1, relative=False)
    fig.legend(handles=[Line2D([], [], color=C_A, lw=1.3, label="Taxon A"), Line2D([], [], color=C_B, lw=1.3, label="Taxon B")],
               loc="center left", bbox_to_anchor=(X(L1 - 0.02), Y(LEG)), ncol=2, **leg)
    letter(0.0, R2, "b"); title(L1, R2, "Relative abundance")
    toy_panel(fig, toy, L1, T2, R1x, B2, relative=True)

    # column 2: compositional context
    L2, R2x = 2.72, 4.42
    letter(2.36, R1, "c"); title(L2, R1, "rRNA and PMMoV fraction")
    fig.legend(handles=[Patch(facecolor=mcolors.to_rgba(WINTER, 0.3), edgecolor="none", lw=0, label="Winter"),
                        Patch(facecolor=mcolors.to_rgba(SUMMER, 0.3), edgecolor="none", lw=0, label="Summer")],
               loc="center left", bbox_to_anchor=(X(L2 - 0.02), Y(LEG)), ncol=2, **leg)
    panel_c(fig, prep, L2, T1, R2x, B1)
    letter(2.36, R2, "d"); title(L2, R2, "PMMoV against rRNA")
    panel_d(fig, prep, L2, T2, R2x, B2)

    # column 3: SARS-CoV-2 against clinical data
    L3, R3x = 5.12, 6.82
    letter(4.82, R1, "e"); title(L3, R1, f"SARS-CoV-2, {A_TOTAL}")
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="WW-MGS"),
                        Line2D([], [], color=C_EPIC, lw=1.4, ls=(0, (3, 1.6)), label="Epic Cosmos")],
               loc="center left", bbox_to_anchor=(X(L3 - 0.02), Y(LEG)), ncol=2, **leg)
    panel_trend(fig, prep, "ra_total", L3, T1, R3x, B1, xlabels=True)
    letter(4.82, R2, "f"); title(L3, R2, f"SARS-CoV-2, {A_PMMOV}")
    panel_trend(fig, prep, "ra_pmmov", L3, T2, R3x, B2, xlabels=True)

    out = REV / "figures_draft" / "fig1_v2_draft.png"; out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white"); print("wrote", out)
    if final:
        for ext in ("png", "pdf"):
            for p in (REPO / "figures" / f"normalization_motivation.{ext}",
                      REV / "figures" / f"fig1_normalization_motivation_revised.{ext}"):
                fig.savefig(p, dpi=300, facecolor="white"); print("wrote", p)


if __name__ == "__main__":
    main(final="--final" in sys.argv)
