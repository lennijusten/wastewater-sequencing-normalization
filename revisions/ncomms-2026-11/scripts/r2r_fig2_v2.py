"""Figure 2 at print size (7.2 in wide). Writes a preview to figures_draft/; --final also writes the Figure 2 files."""
import sys, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
import numpy as np
import pandas as pd
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
import plot_marker_overview as pm
warnings.simplefilter("ignore")
REV = Path(__file__).resolve().parents[1]
FS_TICK, FS_LAB, FS_TITLE, FS_LET, FS_LEG, FS_SUB = 7.0, 8.5, 9.0, 12.0, 7.0, 8.0   # as Figures 3 and 4
INK, GREY, MUTED = "#1a1a1a", "#9AA5B1", "#777777"
W, H = 7.2, 4.35
X = lambda x: x / W
Y = lambda y: 1 - y / H          # inches from the top
MARKERS = [("PMMoV", "pmmov_counts"), ("ToBRFV", "tobrfv_counts"), ("Tobamovirus", "tobamovirus_counts"),
           ("Human", "human_nonrrna_counts"), ("Crassvirales", "crassvirales_counts"), ("SABC", None)]
WINTER, SUMMER = "#E6F2FF", "#FFF3B0"


def axes_in(fig, l, t, r, b):
    return fig.add_axes([X(l), Y(b), X(r) - X(l), Y(t) - Y(b)])


def style(ax, left=True):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_linewidth(0.7); ax.spines[s].set_color("#333333")
    ax.tick_params(length=2.5, width=0.7, labelsize=FS_TICK, pad=1.5, color="#333333")
    if not left:
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", left=False, labelleft=False)


def composition(df):
    w = df["total_read_pairs"].values
    tax = ["virus", "eukaryota", "bacteria", "archaea", "unclassified", "ribosomal"]
    tf = {c: np.average(df["rrna_fraction" if c == "ribosomal" else f"{c}_fraction"].fillna(0), weights=w) for c in tax}
    vhs = pm.load_virus_host_summary().merge(df[["sample_id", "total_read_pairs"]].drop_duplicates(), on="sample_id")
    vw = vhs["total_read_pairs"].values
    tv = np.sum(vhs["n_reads_virus_total"].astype(float) * vw)
    hf = {c: np.sum(vhs[f"n_reads_{c}"].astype(float) * vw) / tv
          for c in ["vertebrate", "invertebrate", "plant", "bacteria_phage", "fungi"]}
    hf["ambiguous"] = max(0, 1 - sum(hf.values()))
    tob = np.average(df["tobamovirus_fraction"].fillna(0), weights=w)
    tob_of_plant = min(tob / (hf["plant"] * tf["virus"]), 1.0)
    sp = pd.read_csv(REPO / "data" / "tobamovirus_species.tsv", sep="\t").groupby("species_name")["clade_reads"].sum()
    top = ["ToBRFV", "CGMMV", "PMMoV", "TMGMV", "TMV"]
    spf = {s: sp.get(s, 0) / sp.sum() for s in top}
    spf["Other"] = 1 - sum(spf.values())
    C1, C2, C3, C4 = pm.TAXONOMIC_COLORS, pm.VIRUS_HOST_COLORS, pm.PLANT_VIRUS_COLORS, pm.TOBAMO_SPECIES_COLORS
    host_lab = {"vertebrate": "Vertebrate", "invertebrate": "Invertebrate", "plant": "Plant",
                "fungi": "Fungi", "bacteria_phage": "Bacteria", "ambiguous": "Ambiguous"}
    host_order = [c for c in ["plant", "invertebrate", "vertebrate", "fungi", "bacteria_phage", "ambiguous"] if hf[c] > 0.001]
    bars = [  # (title, [(label, fraction, colour)] bottom to top, zoom segment index)
        ("All\nreads", [(c.capitalize(), tf[c], C1[c]) for c in tax], 0),
        ("Viral reads\nby host", [(host_lab[c], hf[c], C2[c]) for c in host_order], 0),
        ("Plant\nviruses", [("Tobamovirus", tob_of_plant, C3["Tobamovirus"]), ("Other", 1 - tob_of_plant, C3["Other plant"])], 0),
        ("Tobamovirus\nspecies", [({"TMV": "ToMV"}.get(s, s), spf[s], C4[s]) for s in top + ["Other"]], None)]
    return bars


def panel_a(fig, df, l, t, r, b, leg_top):
    ax = axes_in(fig, l, t, r, b)
    bars = composition(df)
    pitch, bw = 1.0, 0.42
    XL = (-0.35, len(bars) - 0.65)
    unit = (r - l) / (XL[1] - XL[0])          # inches per data unit
    for i, (title, segs, _) in enumerate(bars):
        y0 = 0
        for lab, f, col in segs:
            ax.bar(i * pitch, f, bottom=y0, width=bw, color=col, edgecolor="white", linewidth=0.3)
            y0 += f
        ax.text(i * pitch, 1.04, title, ha="center", va="bottom", fontsize=FS_SUB, linespacing=1.05)
        # legend: top-to-bottom in stacking order, left edge at the bar's left edge
        hs = [Patch(facecolor=c, edgecolor="none", label=lab) for lab, f, c in reversed(segs)]
        lg = Legend(ax, hs, [h.get_label() for h in hs], loc="upper left", frameon=False, fontsize=FS_LEG,
                    bbox_to_anchor=(X(l + (i * pitch - bw / 2 - XL[0]) * unit - 0.02), Y(leg_top)),
                    bbox_transform=fig.transFigure, handlelength=0.9, handleheight=0.9, handletextpad=0.4,
                    labelspacing=0.25, borderaxespad=0, borderpad=0)
        ax.add_artist(lg)
    for i, (_, segs, z) in enumerate(bars[:-1]):           # zoom lines from the expanded segment to the next bar
        lo = sum(f for _, f, _ in segs[:z]); hi = lo + segs[z][1]
        xa, xb = i * pitch + bw / 2, (i + 1) * pitch - bw / 2
        ax.fill([xa, xb, xb, xa], [lo, 0, 1, hi], color="#ececec", lw=0, zorder=0)
    ax.set_xlim(*XL); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("Fraction of reads", fontsize=FS_LAB, labelpad=2)
    style(ax)


def panel_b(fig, df, l, t, r, b):
    ax = axes_in(fig, l, t, r, b)
    rng = np.random.default_rng(42)
    rows = pm.MARKER_ROWS
    for i, (col, label, log_scale) in enumerate(rows):
        meds = []
        for _, sdf in df.groupby("site_name"):
            v = sdf[col].dropna()
            if log_scale: v = v[v > 0]
            if len(v) >= 3: meds.append(float(v.median()))
        meds = np.array(meds)
        ax.scatter(meds, i + rng.uniform(-0.2, 0.2, len(meds)), s=4, color=GREY, alpha=0.7, edgecolors="none", zorder=2)
        ax.vlines(np.median(meds), i - 0.32, i + 0.32, colors=INK, lw=1.4, zorder=4)
    ax.set_xscale("log"); ax.set_xlim(1e-7, 1); ax.set_xticks([1e-6, 1e-4, 1e-2, 1]); ax.minorticks_off()
    ax.set_xticklabels(["10$^{-6}$", "10$^{-4}$", "10$^{-2}$", "1"])
    ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([l.replace(" fraction", "") for _, l, _ in rows])
    ax.grid(axis="x", color="#e8e8e8", lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Fraction of reads (site median)", fontsize=FS_LAB, labelpad=2)
    style(ax); ax.tick_params(axis="y", length=0, pad=3)
    return ax


def panel_c(fig, df, l, t, r, b):
    ax = axes_in(fig, l, t, r, b)
    mk = [("nonrrna_fraction", "Non-rRNA")] + [(c, lab.replace(" fraction", "")) for c, lab, _ in pm.MARKER_ROWS
                                                if c != "rrna_fraction"]
    n = len(mk)
    corr = np.full((n - 1, n - 1), np.nan)
    for i in range(1, n):
        for j in range(i):
            corr[i - 1, j] = pm._within_site_corr(df, mk[i][0], mk[j][0])[0]
    cmap = mcolors.LinearSegmentedColormap.from_list("corr", [(0, "#fff5e8"), (0.5, "#7cb39d"), (1, "#1d4d4a")])
    ax.imshow(np.ma.masked_invalid(corr), cmap=cmap, vmin=0.35, vmax=1.0, aspect="auto")
    for i in range(n - 1):
        for j in range(i + 1):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=0.6))
            ax.text(j, i, f"{corr[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.5,
                    color="white" if corr[i, j] > 0.75 else INK)
    ax.set_xticks(range(n - 1)); ax.set_yticks(range(n - 1))
    ax.set_xticklabels([m[1] for m in mk[:-1]], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels([m[1] for m in mk[1:]])
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0, labelsize=FS_TICK, pad=2)
    return ax


def panel_d(fig, l, t, r, b, basis="nonrrna"):
    k = pd.read_csv(REPO / "data" / "kraken_summary.tsv", sep="\t")
    k["sabc"] = k[[c for c in k.columns if c.endswith("_nonrrna_counts") and not c.startswith("human")]].sum(axis=1)
    k["month"] = pd.to_datetime(k["date"]).dt.month
    denom = k["n_reads_profiled"] * ((1 - k["rrna_fraction"]) if basis == "nonrrna" else 1.0)
    series = [("rRNA", np.log2(k["rrna_fraction"]))] + \
             [(lab, np.log2(((k[col] if col else k["sabc"]) + 0.5) / denom)) for lab, col in MARKERS]
    gap = 0.09
    w = (r - l - gap * (len(series) - 1)) / len(series)
    axes = []
    for i, (lab, v) in enumerate(series):
        x0 = l + i * (w + gap)
        ax = axes_in(fig, x0, t, x0 + w, b); axes.append(ax)
        fc = v - v.groupby(k["site_name"]).transform("median")
        d = pd.DataFrame(dict(site=k["site_name"], month=k["month"], fc=fc))
        g = d.groupby(["site", "month"])["fc"]
        sm = g.median().unstack(0).where(g.size().unstack(0) >= 2)
        for a0, a1, col in ((0.5, 2.5, WINTER), (11.5, 12.5, WINTER), (5.5, 8.5, SUMMER)):   # Dec-Feb, Jun-Aug
            ax.axvspan(a0, a1, color=col, alpha=0.3, lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.5, zorder=1)
        ax.plot(sm.index, sm.values, color=GREY, lw=0.35, alpha=0.6, zorder=2)
        med = sm.median(axis=1)                       # median across sites: each site counts once
        rng = np.random.default_rng(1)
        M = sm.values
        boot = np.array([np.nanmedian(M[:, rng.integers(0, M.shape[1], M.shape[1])], axis=1) for _ in range(2000)])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        ax.fill_between(sm.index, lo, hi, color=INK, alpha=0.18, lw=0, zorder=2.5)
        ax.plot(med, color=INK, lw=1.3, zorder=3)
        ax.set_title(lab, fontsize=FS_SUB, loc="center", pad=2)
        ax.set_xlim(0.5, 12.5); ax.set_xticks([1, 4, 7, 10]); ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
        ax.set_ylim(-2.3, 2.3); ax.set_yticks([-2, -1, 0, 1, 2]); ax.set_yticklabels(["¼×", "½×", "1×", "2×", "4×"])
        ax.grid(axis="y", color="#e8e8e8", lw=0.5); ax.set_axisbelow(True)
        style(ax, left=(i == 0)); ax.tick_params(axis="x", labelsize=6.6)
    axes[0].set_ylabel("Relative to site median", fontsize=FS_LAB, labelpad=2)
    return axes


def main(final=False):
    plt.rcParams.update({"font.size": FS_TICK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "font.family": "sans-serif"})
    df = pm._prepare_data()
    fig = plt.figure(figsize=(W, H))
    title = lambda x, y, s: fig.text(X(x), Y(y), s, fontsize=FS_TITLE + 1, ha="left", va="center")
    letter = lambda x, y, s: fig.text(X(x), Y(y), s, fontsize=FS_LET, fontweight="bold", ha="left", va="center")
    LET_Y = 0.12
    letter(0.0, LET_Y, "a"); title(0.42, LET_Y, "Composition of sequencing reads")
    panel_a(fig, df, 0.42, 0.62, 3.2, 1.62, leg_top=1.70)
    letter(3.36, LET_Y, "b")
    ax_b = panel_b(fig, df, 4.03, 0.40, 5.3, 1.62)
    letter(5.38, LET_Y, "c")
    ax_c = panel_c(fig, df, 5.96, 0.40, 7.18, 1.62)
    D, D_L = 2.68, 0.55
    letter(0.0, D, "d"); title(D_L, D, "Seasonal trends in normalization marker abundance")
    fig.legend(handles=[(Patch(facecolor=INK, alpha=0.18, lw=0), Line2D([], [], color=INK, lw=1.3)),
                        Line2D([], [], color=GREY, lw=0.8, label="Individual sites (monthly median)"),
                        Patch(facecolor=mcolors.to_rgba(WINTER, 0.3), edgecolor="none", lw=0, label="Winter"),
                        Patch(facecolor=mcolors.to_rgba(SUMMER, 0.3), edgecolor="none", lw=0, label="Summer")],
               labels=["Median across sites, 95% CI", "Individual sites (monthly median)", "Winter", "Summer"],
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
               loc="center right", bbox_to_anchor=(X(7.2), Y(D - 0.02)), ncol=2, frameon=False, fontsize=8.0,
               handlelength=1.6, columnspacing=1.2, borderaxespad=0, handletextpad=0.4)
    panel_d(fig, D_L, 3.01, 7.2, 4.07)
    fig.canvas.draw()   # centre the b and c titles over the plot plus its row labels
    rend = fig.canvas.get_renderer()
    for ax, t in ((ax_b, "Marker abundance by site"), (ax_c, "Within-site correlation")):
        x0 = min(tl.get_window_extent(rend).x0 for tl in ax.get_yticklabels()) / fig.bbox.width
        x1 = ax.get_position().x1
        fig.text((x0 + x1) / 2, Y(LET_Y), t, fontsize=FS_TITLE + 1, ha="center", va="center")
    out = REV / "figures_draft" / "fig2_v2_draft.png"; out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white"); print("wrote", out)
    if final:
        for ext in ("png", "pdf"):
            p = REV / "figures" / f"fig2_marker_overview_revised.{ext}"
            fig.savefig(p, dpi=300, facecolor="white"); print("wrote", p)


if __name__ == "__main__":
    main(final="--final" in sys.argv)
