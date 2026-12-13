"""Supplementary figures added in the revised manuscript (sequencing depth, compositional variation, within-site regression)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

REV = Path(__file__).resolve().parents[1]
TAB, OUT = REV / "tables", REV / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.bbox": "tight"})
INK, MUTED, GRID, TOB = "#222222", "#777777", "#E6E6E6", "#CC79A7"
SRC_COL = {"pcr": "#1b9e77", "epic": "#d95f02", "nhsn": "#e7298a"}
SRC_LAB = {"pcr": "WW-PCR", "epic": "Epic Cosmos", "nhsn": "NHSN"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def letter(ax, s):
    ax.text(-0.2, 1.12, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")


def depth():
    from matplotlib.lines import Line2D
    d = pd.read_csv(TAB / "r2r_depth_thinning.tsv", sep="\t")
    d["x"] = d["depth"].replace(0, 9.5e8)
    pats = ["SARS-CoV-2", "Influenza A", "RSV", "HMPV", "Norovirus"]
    fig, axes = plt.subplots(2, len(pats), figsize=(2.6 * len(pats), 5.8), sharex=True, sharey="row")
    FULL = dict(marker="D", ms=6.5, mec="white", mew=0.8, ls="", zorder=4)   # the sequenced depth (not simulated)

    def series(ax, g, col, lo, hi, c, lw):
        # band: minimum to maximum across the thinning replicates (zero width at full depth)
        ax.fill_between(g["x"], g[lo], g[hi], color=c, alpha=0.22, lw=0)
        ax.plot(g["x"], g[col], color=c, lw=lw)
        sim, full = g[g["depth"] > 0], g[g["depth"] == 0]
        ax.plot(sim["x"], sim[col], color=c, marker="o", ms=4, ls="")
        ax.plot(full["x"], full[col], color=c, **FULL)

    for j, p in enumerate(pats):
        g = d[(d["pathogen"] == p) & (d["source"] == "epic")].sort_values("x")
        ax = axes[0, j]
        series(ax, g, "r_total", "r_total_min", "r_total_max", MUTED, 1.8)
        series(ax, g, "r_tob", "r_tob_min", "r_tob_max", TOB, 2.2)
        ax.set_title(p, loc="left"); ax.set_xscale("log"); ax.set_ylim(-0.2, 1); ax.grid(color=GRID, lw=0.6)
        ax2 = axes[1, j]
        series(ax2, g, "frac_samples_detected", "frac_det_min", "frac_det_max", INK, 2)
        ax2.set_ylim(0, 1.03); ax2.grid(color=GRID, lw=0.6)
        ax2.set_xticks([1e6, 1e7, 1e8, 1e9]); ax2.set_xticklabels(["1M", "10M", "100M", "1B"])
        ax2.set_xlabel("Read pairs per sample")
    axes[0, 0].set_ylabel("Median Spearman R\nagainst Epic Cosmos")
    axes[1, 0].set_ylabel("Fraction of samples\nwith ≥1 pathogen read pair")
    letter(axes[0, 0], "a"); letter(axes[1, 0], "b")
    h = [Line2D([], [], color=MUTED, lw=1.8, label="Total read relative abundance"),
         Line2D([], [], color=TOB, lw=2.2, label="Tobamovirus genus-normalized"),
         Line2D([], [], color=INK, marker="o", ms=4, ls="", label="Simulated"),
         Line2D([], [], color=INK, **{**FULL, "label": "Median WW-MGS sequencing depth"})]
    fig.legend(handles=h, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.04), columnspacing=1.6)
    fig.subplots_adjust(hspace=0.4)
    save(fig, "si_fig_S16_sequencing_depth")


def series_length():
    m = pd.read_csv(TAB / "r2r_mixed_model_input.tsv", sep="\t")
    m = m[m["pathogen"] == "SARS-CoV-2"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharex=True, sharey="row")
    for j, s in enumerate(["pcr", "epic", "nhsn"]):
        g = m[m["source"] == s]
        for i, (col, lab) in enumerate([("r_base", "Baseline Spearman R\n(total read relative abundance)"),
                                        ("delta_r", "ΔR with tobamovirus\ngenus normalization")]):
            ax = axes[i, j]
            ax.axhline(0, color=MUTED, lw=0.8)
            ax.scatter(g["n_weeks"], g[col], s=42, color=SRC_COL[s], edgecolor="white", lw=0.6, alpha=0.9)
            rho = spearmanr(g["n_weeks"], g[col])[0]
            if i == 0:
                ax.text(0.0, 1.13, SRC_LAB[s], transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")
            ax.text(0.0, 1.02, f"Spearman ρ = {rho:.2f}, n = {len(g)} sites", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=9.5, color=INK)
            ax.grid(color=GRID, lw=0.6)
            if j == 0: ax.set_ylabel(lab)
            if i == 1: ax.set_xlabel("Weeks of overlap with comparator")
    for ax, s_ in ((axes[0, 0], "a"), (axes[1, 0], "b")):
        ax.text(-0.42, 1.13, s_, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")
    fig.subplots_adjust(hspace=0.38)
    save(fig, "si_fig_S17_series_length_sarscov2")


def comp_variation():
    """Supplementary Figure S12: normalization benefit against variation in library composition."""
    c = pd.read_csv(TAB / "r2r_composition_cells.tsv", sep="\t")
    h = pd.read_csv(TAB / "r2r_composition_split_half.tsv", sep="\t")
    q = pd.read_csv(TAB / "r2r_composition_summary.tsv", sep="\t")
    q = q[q["analysis"] == "split half"].set_index("subset")
    c = c[c["pathogen"] == "SARS-CoV-2"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), sharex="row", sharey="row")
    for j, s in enumerate(["pcr", "epic", "nhsn"]):
        ax = axes[0, j]
        g = c[c["source"] == s]
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.scatter(g["comp_sd"], g["delta_r"], s=42, color=SRC_COL[s], edgecolor="white", lw=0.6, alpha=0.9)
        ax.text(0.0, 1.13, SRC_LAB[s], transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")
        ax.text(0.0, 1.02, f"Spearman ρ = {spearmanr(g['comp_sd'], g['delta_r'])[0]:.2f}, n = {len(g)} sites",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("Compositional variation of the series\n(SD of log$_{10}$ tobamovirus fraction)")
        ax = axes[1, j]
        g = h[h["source"] == s]
        ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
        lo = -1.75   # one WW-PCR value (-3.2) lies below the axis and is drawn as a triangle at its edge
        inside = g["d_dr"] >= lo
        ax.scatter(g.loc[inside, "d_comp_sd"], g.loc[inside, "d_dr"], s=26, color=SRC_COL[s], edgecolor="white", lw=0.5, alpha=0.75)
        ax.scatter(g.loc[~inside, "d_comp_sd"], [lo + 0.06] * int((~inside).sum()), s=34, marker="v", color=SRC_COL[s],
                   edgecolor="white", lw=0.5, clip_on=False)
        ax.set_ylim(lo, 1.25)
        r = q.loc[SRC_LAB[s]]
        ax.text(0.0, 1.02, f"Spearman ρ = {r['estimate']:.2f} (95% CI {r['ci_low']:.2f} to {r['ci_high']:.2f})\nn = {int(r['n'])} site-pathogen pairs",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK, linespacing=1.35)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("Change in compositional variation\n(second half minus first half)")
    axes[0, 0].set_ylabel("ΔR with tobamovirus\ngenus normalization")
    axes[1, 0].set_ylabel("Change in ΔR\n(second half minus first half)")
    pooled = q.loc["All pathogens and sources"]
    for ax, s_, t_ in ((axes[0, 0], "a", "SARS-CoV-2"),
                       (axes[1, 0], "b", f"All pathogens (all sources pooled: Spearman ρ = {pooled['estimate']:.2f}, "
                                         f"95% CI {pooled['ci_low']:.2f} to {pooled['ci_high']:.2f}, n = {int(pooled['n'])})")):
        off = 1.27
        ax.text(-0.42, off, s_, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")
        ax.text(0.0, off + 0.02, t_, transform=ax.transAxes, fontsize=11, va="bottom", ha="left")
    fig.subplots_adjust(hspace=0.85)
    save(fig, "si_fig_S12_compositional_variation")


def within_site():
    """Supplementary Figure S18: what normalization removes from the sample-level discrepancy (SARS-CoV-2)."""
    import numpy as np
    R = pd.read_csv(TAB / "r2r_within_site_points.tsv", sep="\t")
    W = pd.read_csv(TAB / "r2r_within_site_regression.tsv", sep="\t")
    W = W[W["source"] == "All comparison sources"].set_index(["pathogen", "quantity"])
    COL = {"nonrrna": "#0072B2", "tob": "#CC79A7"}
    CONTEXT = "#9ebdc8"
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1, 1, 0.9], "wspace": 0.42})
    for ax, k, xl in ((axes[0], "nonrrna", "Non-rRNA share of reads (log$_{10}$)"),
                      (axes[1], "tob", "Tobamovirus share of non-rRNA reads (log$_{10}$)")):
        x, y = R["av_x_" + k], R["av_y_" + k]
        ax.scatter(x, y, s=5, color=CONTEXT, alpha=0.45, lw=0, rasterized=True)
        lim = np.array([min(x.min(), y.min()), max(x.max(), y.max())])
        ax.plot(lim, lim, color="#333333", lw=1, ls=(0, (4, 3)))
        b = W.loc[("SARS-CoV-2", "b_" + k)]
        xx = np.linspace(x.min(), x.max(), 50)
        ax.plot(xx, b["estimate"] * xx, color=COL[k], lw=2.2)
        ax.text(0.0, 1.02, f"Slope {b['estimate']:.2f} (95% CI {b['ci_low']:.2f} to {b['ci_high']:.2f}); dashed line, slope 1",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=INK)
        ax.set_xlabel(xl + "\n(deviation within series)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_aspect("equal", adjustable="datalim")
    axes[0].set_ylabel("Discrepancy of total read relative\nabundance from comparator (log$_{10}$)")
    ax = axes[2]
    ax.axhline(0, color="#333333", lw=1, ls=(0, (4, 3)))
    for i, pth in enumerate(["SARS-CoV-2", "Norovirus"]):
        for j, (k, lab) in enumerate((("nonrrna", "Non-rRNA normalization"), ("tob", "Tobamovirus genus normalization"))):
            r = W.loc[(pth, "var_reduction_" + ("nonrrna" if k == "nonrrna" else "tob"))]
            xpos = i + (j - 0.5) * 0.42
            ax.errorbar(xpos, 100 * r["estimate"], yerr=[[100 * (r["estimate"] - r["ci_low"])], [100 * (r["ci_high"] - r["estimate"])]],
                        fmt="o", ms=8, color=COL[k], ecolor=COL[k], elinewidth=2, capsize=0, label=lab if i == 0 else None)
            ax.annotate(f"{100 * r['estimate']:.0f}%", (xpos, 100 * r["estimate"]), xytext=(9, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=9.5, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["SARS-CoV-2", "Norovirus"]); ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(-5, 75); ax.set_ylabel("Discrepancy variance removed (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=9.5, handletextpad=0.3,
              borderaxespad=0.1)
    for ax, s_, t_ in ((axes[0], "a", "Non-rRNA share"), (axes[1], "b", "Tobamovirus share of non-rRNA reads"),
                       (axes[2], "c", "Effect of each normalization")):
        ax.text(-0.22, 1.2, s_, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="left")
        ax.text(0.0, 1.2, t_, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")
    save(fig, "si_fig_S18_within_site_regression")


if __name__ == "__main__":
    import sys
    for fn in ([globals()[n] for n in sys.argv[1:]] or [depth, comp_variation]):
        fn()
