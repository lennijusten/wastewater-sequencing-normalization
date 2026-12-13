"""Analyses added in the revised manuscript.

Writes tables/r2r_*.tsv next to the other revision tables and prints a summary.
Run: python r2r_analyses.py [names...]
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import r2r_engine as e
from inference import (bootstrap_median_ci, cluster_bootstrap_median_ci, state_wilcoxon_p, wilcoxon_p)

warnings.simplefilter("ignore")
OUT = Path(__file__).resolve().parents[1] / "tables"
CLINICAL = ("epic", "nhsn")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    v = p[ok]
    o = np.argsort(v)
    q = v[o] * len(v) / (np.arange(len(v)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(len(v))
    r[o] = np.minimum(q, 1)
    out[ok] = r
    return out


def infer(values, states, source):
    """Median, 95% CI and p using the manuscript's unit of inference for the source."""
    values, states = np.asarray(values, float), np.asarray(states)
    if source in CLINICAL:
        med, lo, hi = cluster_bootstrap_median_ci(values, states)
        return med, lo, hi, state_wilcoxon_p(values, states), len(np.unique(states))
    med, lo, hi = bootstrap_median_ci(values)
    return med, lo, hi, wilcoxon_p(values), len(values)


def cell_summary(d, col="delta_r"):
    rows = []
    for (p, s), g in d.groupby(["pathogen", "source"]):
        med, lo, hi, pv, n_eff = infer(g[col], g["state"], s)
        rows.append(dict(pathogen=p, source=s, n_sites=len(g), n_effective=n_eff, median=med, ci_low=lo,
                         ci_high=hi, p=pv, n_positive=int((g[col] > 0).sum()), n_negative=int((g[col] < 0).sum())))
    return pd.DataFrame(rows)


def save(df, name):
    df.to_csv(OUT / f"r2r_{name}.tsv", sep="\t", index=False)
    print(f"\n=== {name} ({len(df)} rows) -> tables/r2r_{name}.tsv")


# ---------------------------------------------------------------- 1. paired WW-MGS vs WW-PCR
def paired_pcr(data):
    """Same site, same clinical comparator, same weeks: R(MGS) vs R(raw WW-PCR)."""
    by = {(c["site_name"], c["key"], c["source"]): c for c in data.cells}
    rows = []
    for (site, key, source), cell in by.items():
        if source not in CLINICAL or (site, key, "pcr") not in by:
            continue
        pcr = by[(site, key, "pcr")]
        clin = e.smooth(cell["comp_wk"], kernel="arithmetic")
        pc = e.smooth(pcr["comp_wk"])
        ser = {"clin": clin, "pcr": pc}
        for norm in ("ra", "tobamovirus", "pmmov"):
            ser[norm] = e.smooth(e.weekly_from_ids(cell["weeks"], e.ra_values(cell["mgs"], norm)), kernel=e.MGS_KERNEL)
        j = pd.concat([v.rename(k) for k, v in ser.items()], axis=1, join="inner")
        if len(j) < e.MIN_OVERLAP_WEEKS or cell["mgs_nonzero_weeks"] < 2 or cell["comp_nonzero_weeks"] < 2 \
                or (j["pcr"] > 0).sum() < 2:
            continue
        r = {k: e.spearman(j[k].values, j["clin"].values) for k in ("pcr", "ra", "tobamovirus", "pmmov")}
        rows.append(dict(site_name=site, state=cell["state"], pathogen=cell["pathogen"], source=source,
                         pcr_source=pcr["pcr_source"], n_common_weeks=len(j), r_pcr_raw=r["pcr"], r_mgs_total=r["ra"],
                         r_mgs_tobamovirus=r["tobamovirus"], r_mgs_pmmov=r["pmmov"],
                         diff_tobamovirus_minus_pcr=r["tobamovirus"] - r["pcr"], diff_total_minus_pcr=r["ra"] - r["pcr"]))
    det = pd.DataFrame(rows).dropna(subset=["diff_tobamovirus_minus_pcr"])
    save(det, "paired_mgs_vs_pcr_detail")
    out = []
    for (p, s), g in det.groupby(["pathogen", "source"]):
        med, lo, hi, pv, n_eff = infer(g["diff_tobamovirus_minus_pcr"], g["state"], s)
        med0, lo0, hi0, pv0, _ = infer(g["diff_total_minus_pcr"], g["state"], s)
        out.append(dict(pathogen=p, source=s, n_sites=len(g), n_states=n_eff,
                        median_r_pcr_raw=g["r_pcr_raw"].median(), median_r_mgs_total=g["r_mgs_total"].median(),
                        median_r_mgs_tobamovirus=g["r_mgs_tobamovirus"].median(),
                        median_diff_tob_minus_pcr=med, ci_low=lo, ci_high=hi, p=pv,
                        n_mgs_higher=int((g["diff_tobamovirus_minus_pcr"] > 0).sum()),
                        median_diff_total_minus_pcr=med0, total_ci_low=lo0, total_ci_high=hi0, total_p=pv0))
    out = pd.DataFrame(out)
    out["p_bh"] = bh(out["p"])
    out["total_p_bh"] = bh(out["total_p"])
    save(out, "paired_mgs_vs_pcr_summary")
    print(out.round(3).to_string(index=False))
    pooled = det.groupby(["site_name", "state", "pathogen"])[["diff_tobamovirus_minus_pcr", "diff_total_minus_pcr"]].mean().reset_index()
    print("pooled site x pathogen (mean over clinical sources): n =", len(pooled),
          "| tobamovirus - PCR median %.3f, MGS higher in %d" % (pooled.iloc[:, 3].median(), (pooled.iloc[:, 3] > 0).sum()),
          "| total - PCR median %.3f, MGS higher in %d" % (pooled.iloc[:, 4].median(), (pooled.iloc[:, 4] > 0).sum()))


# ---------------------------------------------------------------- 2. smoothing variants
def smoothing(data):
    variants = [(1, "centered"), (3, "centered"), (5, "centered"), (7, "centered"), (3, "trailing"), (5, "trailing")]
    cells, ranks = [], []
    for w, mode in variants:
        corr = e.correlations(data, window=w, mode=mode)
        label = "unsmoothed" if w == 1 else f"{w}wk_{mode}"
        for norm in [n for n in e.NORMS if n != "ra"]:
            d = e.delta_table(corr, norm)
            cs = cell_summary(d)
            base = d.groupby(["pathogen", "source"])[["r_base", "r_norm"]].median().reset_index()
            cs = cs.merge(base, on=["pathogen", "source"])
            cs.insert(0, "normalization", norm)
            cs.insert(0, "variant", label)
            cells.append(cs)
            ranks.append(dict(variant=label, normalization=norm, n_cells=len(cs),
                              n_cells_median_positive=int((cs["median"] > 0).sum()),
                              median_of_cell_medians=cs["median"].median(), mean_of_cell_medians=cs["median"].mean(),
                              n_site_combos=len(d), frac_site_combos_positive=(d["delta_r"] > 0).mean()))
    cells = pd.concat(cells)
    save(cells, "smoothing_cells")
    ranks = pd.DataFrame(ranks)
    ranks["rank_in_variant"] = ranks.groupby("variant")["median_of_cell_medians"].rank(ascending=False).astype(int)
    save(ranks, "smoothing_ranking")
    print(ranks.pivot(index="normalization", columns="variant", values="median_of_cell_medians").round(3).to_string())
    print(ranks.pivot(index="normalization", columns="variant", values="n_cells_median_positive").to_string())
    t = cells[cells["normalization"] == "tobamovirus"]
    print(t.pivot(index=["pathogen", "source"], columns="variant", values="median").round(3).to_string())
    print("baseline median R (A_total):")
    print(t.pivot(index=["pathogen", "source"], columns="variant", values="r_base").round(2).to_string())
    print("tobamovirus median R:")
    print(t.pivot(index=["pathogen", "source"], columns="variant", values="r_norm").round(2).to_string())


# ---------------------------------------------------------------- 3. split-half temporal stability
def split_half(data):
    rows = []
    for cell in data.cells:
        if cell["mgs_nonzero_weeks"] < 2 or cell["comp_nonzero_weeks"] < 2:
            continue
        ser = {n: e.cell_series(cell, n) for n in ("ra", "tobamovirus", "pmmov")}
        if any(v is None for v in ser.values()):
            continue
        j = pd.concat([ser["ra"]["mgs"].rename("ra"), ser["tobamovirus"]["mgs"].rename("tob"),
                       ser["pmmov"]["mgs"].rename("pmmov"), ser["ra"]["comp"].rename("comp")], axis=1, join="inner").dropna()
        if len(j) < 2 * e.MIN_OVERLAP_WEEKS:
            continue
        h = len(j) // 2
        rec = dict(site_name=cell["site_name"], state=cell["state"], pathogen=cell["pathogen"], source=cell["source"],
                   n_weeks=len(j))
        ok = True
        for name, part in (("h1", j.iloc[:h]), ("h2", j.iloc[h:])):
            if (part["comp"] > 0).sum() < 2 or (part["ra"] > 0).sum() < 2:
                ok = False
                break
            r0 = e.spearman(part["ra"].values, part["comp"].values)
            rec[f"dr_tob_{name}"] = e.spearman(part["tob"].values, part["comp"].values) - r0
            rec[f"dr_pmmov_{name}"] = e.spearman(part["pmmov"].values, part["comp"].values) - r0
            rec[f"r_base_{name}"] = r0
        if ok:
            rows.append(rec)
    det = pd.DataFrame(rows).dropna()
    det.loc[det["pathogen"] == "Norovirus GII", "pathogen"] = "Norovirus"
    save(det, "split_half_detail")
    out = []
    for (p, s), g in det.groupby(["pathogen", "source"]):
        rec = dict(pathogen=p, source=s, n_sites=len(g))
        for hname in ("h1", "h2"):
            med, lo, hi, pv, n_eff = infer(g[f"dr_tob_{hname}"], g["state"], s)
            rec.update({f"median_dr_tob_{hname}": med, f"ci_low_{hname}": lo, f"ci_high_{hname}": hi,
                        f"n_pos_{hname}": int((g[f"dr_tob_{hname}"] > 0).sum())})
            rec[f"median_dr_pmmov_{hname}"] = g[f"dr_pmmov_{hname}"].median()
        rec["n_effective"] = n_eff
        out.append(rec)
    out = pd.DataFrame(out)
    save(out, "split_half_summary")
    print(out.round(3).to_string(index=False))
    print("cells with positive median tobamovirus dR: first half %d/%d, second half %d/%d, both %d" % (
        (out["median_dr_tob_h1"] > 0).sum(), len(out), (out["median_dr_tob_h2"] > 0).sum(), len(out),
        ((out["median_dr_tob_h1"] > 0) & (out["median_dr_tob_h2"] > 0)).sum()))
    print("site combos: n=%d, positive h1 %.2f, h2 %.2f; median h1 %.3f, h2 %.3f; Spearman(h1,h2)=%.2f" % (
        len(det), (det["dr_tob_h1"] > 0).mean(), (det["dr_tob_h2"] > 0).mean(), det["dr_tob_h1"].median(),
        det["dr_tob_h2"].median(), spearmanr(det["dr_tob_h1"], det["dr_tob_h2"])[0]))


# ---------------------------------------------------------------- 4. unequal precision
def weighted_median(v, w):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(c, 0.5)])


def precision(data, n_boot=2000, block=5, seed=42):
    corr = e.correlations(data, norms=("ra", "tobamovirus"))
    d = e.delta_table(corr)
    rng = np.random.default_rng(seed)
    # within-series moving-block bootstrap of delta R for every included site combo
    boot = {}
    for cell in data.cells:
        a, b = e.cell_series(cell, "ra"), e.cell_series(cell, "tobamovirus")
        if a is None or b is None:
            continue
        j = pd.concat([a["mgs"].rename("ra"), b["mgs"].rename("tob"), a["comp"]], axis=1, join="inner").dropna()
        n = len(j)
        if n < e.MIN_OVERLAP_WEEKS:
            continue
        x = j.values
        nb = int(np.ceil(n / block))
        starts = rng.integers(0, n, size=(n_boot, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
        idx = idx.reshape(n_boot, -1)[:, :n]
        vals = np.empty(n_boot)
        for i in range(n_boot):
            s = x[idx[i]]
            vals[i] = e.spearman(s[:, 1], s[:, 2]) - e.spearman(s[:, 0], s[:, 2])
        p = "Norovirus" if cell["pathogen"] == "Norovirus GII" else cell["pathogen"]
        boot[(cell["site_name"], p, cell["source"])] = vals
    rows = []
    for (p, s), g in d.groupby(["pathogen", "source"]):
        med, lo, hi, pv, n_eff = infer(g["delta_r"], g["state"], s)
        units = g["state"].values if s in CLINICAL else g["site_name"].values
        uu = np.unique(units)
        sites = g["site_name"].values
        mat = np.vstack([boot[(st, p, s)] for st in sites])  # sites x n_boot
        mat = np.where(np.isfinite(mat), mat, g["delta_r"].values[:, None])
        meds = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.choice(uu, size=len(uu), replace=True)
            rowsel = np.concatenate([np.where(units == u)[0] for u in pick])
            meds[i] = np.median(mat[rowsel, i])
        lo2, hi2 = np.quantile(meds, [0.025, 0.975])
        within_sd = np.nanmedian(np.nanstd(mat, axis=1))
        rows.append(dict(pathogen=p, source=s, n_sites=len(g), n_effective=n_eff, median_dr=med, ci_low=lo, ci_high=hi,
                         weighted_median_dr=weighted_median(g["delta_r"].values, g["n_weeks"].values),
                         weighted_mean_dr=np.average(g["delta_r"], weights=g["n_weeks"]), mean_dr=g["delta_r"].mean(),
                         min_weeks=int(g["n_weeks"].min()), max_weeks=int(g["n_weeks"].max()),
                         two_stage_ci_low=lo2, two_stage_ci_high=hi2, median_within_series_sd_dr=within_sd))
    out = pd.DataFrame(rows)
    floor = out["n_effective"] >= 6
    save(out, "unequal_precision")
    print(out.round(3).to_string(index=False))
    print("unweighted median >0: %d/%d | weighted median >0: %d | weighted mean >0: %d" % (
        (out["median_dr"] > 0).sum(), len(out), (out["weighted_median_dr"] > 0).sum(), (out["weighted_mean_dr"] > 0).sum()))
    print("cells meeting floor: %d | site-level CI excludes 0: %d | two-stage CI excludes 0: %d" % (
        floor.sum(), ((out["ci_low"] > 0) | (out["ci_high"] < 0))[floor].sum(),
        ((out["two_stage_ci_low"] > 0) | (out["two_stage_ci_high"] < 0))[floor].sum()))


# ---------------------------------------------------------------- 5. sewershed population
# Resident population on July 1, 2024, in millions (U.S. Census Bureau, Vintage 2024, table NST-EST2024-POP).
STATE_POP_APPROX_M = {"California": 39.431263, "Florida": 23.372215, "Idaho": 2.001619, "Illinois": 12.710158,
                      "Iowa": 3.241488, "Massachusetts": 7.136171, "Missouri": 6.245466, "Oklahoma": 4.095393}


def population(data):
    corr = e.correlations(data, norms=("ra", "tobamovirus"))
    d = e.delta_table(corr)
    sm = data.site_meta[["site_name", "population_served"]].copy()
    sm["population_served"] = pd.to_numeric(sm["population_served"], errors="coerce")
    d = d[d["source"].isin(CLINICAL)].merge(sm, on="site_name")
    d = d[d["population_served"].notna() & (d["population_served"] > 0)]
    d["log_pop"] = np.log10(d["population_served"].astype(float))
    d["frac_state"] = d["population_served"].astype(float) / (d["state"].map(STATE_POP_APPROX_M) * 1e6)
    rows = []
    for (p, s), g in d.groupby(["pathogen", "source"]):
        rec = dict(pathogen=p, source=s, n_sites=len(g))
        for y in ("r_norm", "r_base", "delta_r"):
            rec[f"rho_logpop_{y}"], rec[f"p_logpop_{y}"] = spearmanr(g["log_pop"], g[y])
            rec[f"rho_fracstate_{y}"] = spearmanr(g["frac_state"], g[y])[0]
        rows.append(rec)
    out = pd.DataFrame(rows)
    save(out, "population_association")
    print(out.round(2).to_string(index=False))
    # pooled: centre within pathogen x source, then average per site so each site counts once
    for y in ("r_norm", "r_base", "delta_r"):
        d[y + "_c"] = d[y] - d.groupby(["pathogen", "source"])[y].transform("median")
    site = d.groupby("site_name").agg(log_pop=("log_pop", "first"), frac=("frac_state", "first"),
                                      r_norm=("r_norm_c", "mean"), r_base=("r_base_c", "mean"), dr=("delta_r_c", "mean"))
    print("per-site pooled (n=%d sites): " % len(site) + "; ".join(
        "%s vs log10 pop rho=%.2f p=%.3f, vs frac of state rho=%.2f p=%.3f" % (
            y, *spearmanr(site["log_pop"], site[y]), *spearmanr(site["frac"], site[y])) for y in ("r_norm", "r_base", "dr")))
    site.reset_index().to_csv(OUT / "r2r_population_site_pooled.tsv", sep="\t", index=False)
    pooled = [dict(outcome=lab, measure=ml, rho=spearmanr(site[x], site[y])[0], p=spearmanr(site[x], site[y])[1], n_sites=len(site))
              for y, lab in (("r_norm", "Concordance under tobamovirus genus normalization"), ("dr", "ΔR"))
              for x, ml in (("log_pop", "Population served"), ("frac", "Share of state population served"))]
    save(pd.DataFrame(pooled), "population_pooled_association")


# ---------------------------------------------------------------- 6. rRNA, mechanism
def rrna(data):
    k = data.kraken.copy()
    k["date"] = pd.to_datetime(k["date"])
    k = k.sort_values(["site_name", "date"])
    rows = []
    for site, g in k.groupby("site_name"):
        rec = dict(site_name=site, n=len(g), rrna_median=g["rrna_fraction"].median(),
                   rrna_p05=g["rrna_fraction"].quantile(.05), rrna_p95=g["rrna_fraction"].quantile(.95))
        for m in ("pmmov", "tobamovirus"):
            f = g[f"{m}_fraction"].values
            ok = f > 0
            rec[f"rho_{m}_rrna"], rec[f"p_{m}_rrna"] = spearmanr(f, g["rrna_fraction"])
            lf, lr = np.log10(f[ok]), np.log10(1 - g["rrna_fraction"].values[ok])
            rec[f"rho_{m}_rrna_diff"] = spearmanr(np.diff(lf), np.diff(g["rrna_fraction"].values[ok]))[0]
            rec[f"r2_log_{m}_on_log_nonrrna"] = np.corrcoef(lf, lr)[0, 1] ** 2
            rec[f"sd_log_{m}_fraction_total"] = lf.std()
            rec[f"sd_log_{m}_fraction_nonrrna"] = (lf - lr).std()
        rows.append(rec)
    out = pd.DataFrame(rows)
    save(out, "per_site_marker_rrna")
    for m in ("pmmov", "tobamovirus"):
        c = out[f"rho_{m}_rrna"]
        print("%s vs rRNA fraction, per site: median rho %.2f (range %.2f to %.2f); negative at %d/%d sites, p<0.05 & negative at %d; "
              "first-differenced median rho %.2f (negative at %d); median within-site R2(log marker ~ log non-rRNA) %.2f; "
              "median SD log10 fraction of total %.2f vs of non-rRNA %.2f" % (
                  m, c.median(), c.min(), c.max(), (c < 0).sum(), len(c), ((c < 0) & (out[f"p_{m}_rrna"] < .05)).sum(),
                  out[f"rho_{m}_rrna_diff"].median(), (out[f"rho_{m}_rrna_diff"] < 0).sum(),
                  out[f"r2_log_{m}_on_log_nonrrna"].median(), out[f"sd_log_{m}_fraction_total"].median(),
                  out[f"sd_log_{m}_fraction_nonrrna"].median()))
    corr = e.correlations(data, norms=("ra", "rrna", "tobamovirus", "pmmov"))
    rows = []
    for a, b in (("tobamovirus", "rrna"), ("tobamovirus", "pmmov"), ("pmmov", "rrna")):
        d = e.delta_table(corr, a, b)
        cs = cell_summary(d)
        cs["p_bh"] = bh(cs["p"])
        cs.insert(0, "comparison", f"{a}_minus_{b}")
        rows.append(cs)
        print("%s - %s: median of cell medians %.3f; cells with positive median %d/%d; CI excludes 0 (>0) in %d, (<0) in %d; BH p<0.05 in %d; site combos positive %.0f%% (n=%d)" % (
            a, b, cs["median"].median(), (cs["median"] > 0).sum(), len(cs), (cs["ci_low"] > 0).sum(), (cs["ci_high"] < 0).sum(),
            (cs["p_bh"] < .05).sum(), 100 * (d["delta_r"] > 0).mean(), len(d)))
    allc = pd.concat(rows)
    save(allc, "pairwise_normalizer_differences")
    print(allc.round(3).to_string(index=False))
    t = cell_summary(e.delta_table(corr, "tobamovirus"))[["pathogen", "source", "median"]].rename(columns={"median": "dr_tob"})
    r = cell_summary(e.delta_table(corr, "rrna"))[["pathogen", "source", "median"]].rename(columns={"median": "dr_nonrrna"})
    m = t.merge(r)
    m["share_recovered_by_nonrrna"] = m["dr_nonrrna"] / m["dr_tob"]
    print(m.round(3).to_string(index=False))


# ---------------------------------------------------------------- 7. counting noise
def noise(data):
    k = data.kraken
    rows = []
    for name, col in [("PMMoV", "pmmov_counts"), ("ToBRFV", "tobrfv_counts"), ("Tobamovirus genus", "tobamovirus_counts"),
                      ("Human non-rRNA", "human_nonrrna_counts"), ("Crassvirales", "crassvirales_counts"), ("SABC", "sabc_counts")]:
        c = k[col].astype(float)
        rows.append(dict(marker=name, median_count=c.median(), p05_count=c.quantile(.05), min_count=c.min(),
                         poisson_cv_at_median_pct=100 / np.sqrt(c.median()), poisson_cv_at_p05_pct=100 / np.sqrt(max(c.quantile(.05), 1)),
                         frac_samples_below_100=(c < 100).mean(), frac_samples_below_30=(c < 30).mean()))
    out = pd.DataFrame(rows)
    save(out, "marker_counting_noise")
    print(out.round(3).to_string(index=False))
    ab = data.ab
    rows = []
    for pcfg in e.PATHOGEN_SOURCES:
        m = data.mgs_frame(pcfg)
        c = m["clade_counts"].astype(float)
        rows.append(dict(pathogen=pcfg["label"], median_reads=c.median(), p25=c.quantile(.25), p75=c.quantile(.75),
                         frac_zero=(c == 0).mean(), frac_below_10=(c < 10).mean(), frac_below_100=(c < 100).mean()))
    out = pd.DataFrame(rows)
    save(out, "pathogen_read_counts")
    print(out.round(3).to_string(index=False))


# ---------------------------------------------------------------- 8. depth by count thinning
def depth(data, depths=(None, 3e8, 1e8, 3e7, 1e7, 3e6, 1e6), reps=20, seed=7):
    rng = np.random.default_rng(seed)
    norms = {"ra": None, "tobamovirus": "tobamovirus_counts", "pmmov": "pmmov_counts"}
    recs = []
    for D in depths:
        for rep in range(1 if D is None else reps):
            for cell in data.cells:
                sm = cell["mgs"]
                clade = sm["clade_counts"].values.astype(np.int64)
                total = sm["total_read_pairs"].values.astype(float)
                prof = sm["n_reads_profiled"].values.astype(float)
                if D is None:
                    c2, t2, pm = clade.astype(float), total, np.ones(len(sm))
                else:
                    p = np.minimum(1.0, D / total)
                    c2, t2 = rng.binomial(clade, p).astype(float), total * p
                    pm = np.minimum(1.0, D / prof)
                nzw = len(set(cell["weeks"][c2 > 0]))
                r = {}
                for norm, col in norms.items():
                    if col is None:
                        vals = e.ra_values(sm, norm, clade=c2, total=t2)
                    else:
                        mk = sm[col].values.astype(np.int64)
                        m2 = mk.astype(float) if D is None else rng.binomial(mk, pm).astype(float)
                        vals = e.ra_values(sm, norm, clade=c2, total=t2, marker=m2, profiled=prof * pm)
                    ms = e.smooth(e.weekly_from_ids(cell["weeks"], vals), kernel=e.MGS_KERNEL)
                    cs = e.smooth(cell["comp_wk"], kernel=cell["comp_kernel"])
                    if ms is None:
                        r[norm], n = np.nan, 0
                        continue
                    j = pd.concat([ms.rename("m"), cs.rename("c")], axis=1, join="inner")
                    n = len(j)
                    r[norm] = e.spearman(j["m"].values, j["c"].values)
                inc0 = n >= 10 and cell["comp_nonzero_weeks"] >= 2 and cell["mgs_nonzero_weeks"] >= 2
                recs.append(dict(depth=0 if D is None else D, rep=rep, site_name=cell["site_name"], state=cell["state"],
                                 pathogen="Norovirus" if cell["pathogen"] == "Norovirus GII" else cell["pathogen"],
                                 source=cell["source"], include_full=inc0, mgs_nonzero_weeks=nzw,
                                 frac_samples_detected=(c2 > 0).mean(), median_reads=np.median(c2),
                                 r_total=r["ra"], r_tob=r["tobamovirus"], r_pmmov=r["pmmov"]))
    df = pd.DataFrame(recs)
    df = df[df["include_full"]]
    df["evaluable"] = (df["mgs_nonzero_weeks"] >= 2) & df["r_total"].notna() & df["r_tob"].notna()
    df["dr_tob"] = df["r_tob"] - df["r_total"]
    df["dr_pmmov"] = df["r_pmmov"] - df["r_total"]
    ev = df[df["evaluable"]]
    per_rep = ev.groupby(["depth", "rep", "pathogen", "source"]).agg(
        r_total=("r_total", "median"), r_tob=("r_tob", "median"), dr_tob=("dr_tob", "median"),
        dr_pmmov=("dr_pmmov", "median"), n_evaluable=("r_tob", "size")).reset_index()
    tot = df.groupby(["depth", "rep", "pathogen", "source"]).agg(
        n_sites=("r_tob", "size"), frac_samples_detected=("frac_samples_detected", "median"),
        median_reads=("median_reads", "median")).reset_index()
    per_rep = per_rep.merge(tot, on=["depth", "rep", "pathogen", "source"], how="right")
    out = per_rep.groupby(["pathogen", "source", "depth"]).agg(
        n_sites=("n_sites", "first"), n_evaluable=("n_evaluable", "mean"), median_reads_per_sample=("median_reads", "mean"),
        frac_samples_detected=("frac_samples_detected", "mean"), r_total=("r_total", "mean"), r_tob=("r_tob", "mean"),
        dr_tob=("dr_tob", "mean"), dr_tob_sd_across_reps=("dr_tob", "std"), dr_pmmov=("dr_pmmov", "mean"),
        r_total_min=("r_total", "min"), r_total_max=("r_total", "max"),
        r_tob_min=("r_tob", "min"), r_tob_max=("r_tob", "max"),
        frac_det_min=("frac_samples_detected", "min"), frac_det_max=("frac_samples_detected", "max")).reset_index()  # range across thinning replicates
    save(out, "depth_thinning")
    for col in ("r_tob", "dr_tob", "frac_samples_detected", "n_evaluable"):
        print(col)
        print(out.pivot(index=["pathogen", "source"], columns="depth", values=col).round(2).to_string())
    # overall summary per depth
    g = out.groupby("depth").agg(n_cells=("dr_tob", "size"), cells_dr_positive=("dr_tob", lambda x: int((x > 0).sum())),
                                 median_cell_dr=("dr_tob", "median"), median_cell_r_tob=("r_tob", "median"),
                                 median_cell_r_total=("r_total", "median"))
    print(g.round(3).to_string())
    mk = data.kraken
    print("median total read pairs %.3g; median profiled %.3g; median tobamovirus count in profile %d, PMMoV %d" % (
        mk["total_read_pairs"].median(), mk["n_reads_profiled"].median(), mk["tobamovirus_counts"].median(), mk["pmmov_counts"].median()))


# ---------------------------------------------------------------- 9. floating-point ties
def ties(data):
    base = e.correlations(data, norms=("ra", "tobamovirus"))
    orig = e.spearman

    def rounded(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        sa, sb = np.nanmax(np.abs(a)) or 1.0, np.nanmax(np.abs(b)) or 1.0
        return orig(np.round(a / sa, 9), np.round(b / sb, 9))
    e.spearman = rounded
    try:
        alt = e.correlations(data, norms=("ra", "tobamovirus"))
    finally:
        e.spearman = orig
    idx = ["site_name", "pathogen", "source", "mgs_normalization"]
    m = base.merge(alt, on=idx, suffixes=("", "_rounded"))
    m = m[m["include"]]
    m["abs_change"] = (m["spearman_r"] - m["spearman_r_rounded"]).abs()
    print("included rows %d; changed by >1e-6: %d; >0.01: %d; max %.3f" % (
        len(m), (m["abs_change"] > 1e-6).sum(), (m["abs_change"] > .01).sum(), m["abs_change"].max()))
    print(m[m["abs_change"] > 1e-6].groupby(["pathogen", "source"]).agg(n=("abs_change", "size"), max=("abs_change", "max")).round(3).to_string())
    a, b = cell_summary(e.delta_table(base)), cell_summary(e.delta_table(alt))
    c = a.merge(b, on=["pathogen", "source"], suffixes=("", "_rounded"))
    c["change"] = c["median_rounded"] - c["median"]
    save(c[["pathogen", "source", "n_sites", "median", "median_rounded", "change", "ci_low", "ci_high", "ci_low_rounded", "ci_high_rounded"]], "tie_rounding_sensitivity")
    print(c[["pathogen", "source", "median", "median_rounded", "change"]].round(4).to_string(index=False))


# ---------------------------------------------------------------- 10. tobamovirus composition
def composition(data):
    sp = pd.read_csv(e.REPO / "data" / "tobamovirus_species.tsv", sep="\t", parse_dates=["date"])
    tot = sp.groupby("sample_id")["clade_reads"].sum().rename("species_total")
    w = sp.pivot_table(index=["sample_id", "site_name", "date"], columns="species_name", values="clade_reads", aggfunc="sum").fillna(0)
    share = w.div(w.sum(axis=1), axis=0).reset_index()
    top = ["ToBRFV", "CGMMV", "PMMoV", "TMGMV", "TMV"]
    print("overall median share per sample:", share[top].median().round(3).to_dict())
    g = share.groupby("site_name")["ToBRFV"]
    site = pd.DataFrame(dict(median=g.median(), p05=g.quantile(.05), p95=g.quantile(.95), sd=g.std(), n=g.size()))
    save(site.reset_index(), "tobrfv_share_by_site")
    print("ToBRFV share of genus, per site: median of site medians %.2f (range %.2f-%.2f); median within-site 5th-95th pct range %.2f-%.2f; median within-site SD %.3f" % (
        site["median"].median(), site["median"].min(), site["median"].max(), site["p05"].median(), site["p95"].median(), site["sd"].median()))
    share["month"] = share["date"].dt.month
    share["tobrfv_c"] = share["ToBRFV"] - share.groupby("site_name")["ToBRFV"].transform("median")
    mo = share.groupby("month")["tobrfv_c"].median()
    print("month effect on ToBRFV share (site-centred median):", mo.round(3).to_dict())
    k = data.kraken.copy()
    k["month"] = pd.to_datetime(k["date"]).dt.month
    for m in ("tobamovirus", "pmmov", "tobrfv"):
        lf = np.log10(k[f"{m}_fraction"].where(k[f"{m}_fraction"] > 0) / (1 - k["rrna_fraction"]))
        c = lf - lf.groupby(k["site_name"]).transform("median")
        mm = c.groupby(k["month"]).median()
        print("%s fraction of non-rRNA reads, site-centred log10 by month: min %.2f (month %d), max %.2f (month %d), peak-to-trough fold %.2f" % (
            m, mm.min(), mm.idxmin(), mm.max(), mm.idxmax(), 10 ** (mm.max() - mm.min())))


# ---------------------------------------------------------------- 11. variance components of delta R
def mixed_model(data):
    """Linear mixed model of per-site delta R under tobamovirus genus normalization (REML, statsmodels MixedLM).

    Crossed random intercepts for pathogen x comparison source, state, and site (sites are nested in states).
    Fit without covariates and with series length (weeks of overlap with the comparator) as a fixed effect.
    """
    import statsmodels.formula.api as smf
    corr = e.correlations(data, norms=("ra", "tobamovirus"))
    m = e.delta_table(corr)
    m["cell"] = m["pathogen"] + " / " + m["source"]
    save(m, "mixed_model_input")
    m["one"] = 1
    m["weeks10"] = (m["n_weeks"] - m["n_weeks"].mean()) / 10
    vc = {"cell": "0+C(cell)", "state": "0+C(state)", "site": "0+C(site_name)"}
    lab = {"cell": "Pathogen × comparison source", "state": "State", "site": "Site within state"}
    rows = []
    for name, formula in (("no covariate", "delta_r ~ 1"), ("series length", "delta_r ~ weeks10")):
        md = smf.mixedlm(formula, m, groups="one", vc_formula=vc, re_formula="0")
        r = md.fit(reml=True, method="lbfgs", maxiter=2000)
        v = dict(zip(md.exog_vc.names, r.vcomp)); v["resid"] = r.scale
        tot = sum(v.values())
        for k in ("cell", "state", "site", "resid"):
            rows.append(dict(model=name, term=lab.get(k, "Residual"), variance=v[k], share=v[k] / tot))
        if "weeks10" in r.fe_params:
            rows.append(dict(model=name, term="Series length (ΔR per ten weeks)", estimate=r.fe_params["weeks10"],
                             se=r.bse["weeks10"], p=r.pvalues["weeks10"]))
        print(name, "converged", r.converged, {k: round(x / tot, 3) for k, x in v.items()})
    site = m.groupby(["site_name", "state"])["n_weeks"].max().reset_index()
    gm = site["n_weeks"].mean()
    ssb = sum(len(g) * (g["n_weeks"].mean() - gm) ** 2 for _, g in site.groupby("state"))
    eta2 = ssb / ((site["n_weeks"] - gm) ** 2).sum()
    rows.append(dict(model="series length", term="Share of between-site variance in series length explained by state", share=eta2))
    out = pd.DataFrame(rows)
    # comp_variation() writes r2r_mixed_model_variance.tsv (these two models plus compositional variation and intervals)
    print(out.round(4).to_string(index=False))


# ---------------------------------------------------------------- 11. within-site drivers
def _sample_table(data):
    """One row per sample x included site x pathogen x comparison source, with that week's comparator value."""
    dt = e.delta_table(e.correlations(data, norms=("ra", "tobamovirus")))
    inc = set(zip(dt.site_name, dt.pathogen, dt.source))
    rows = []
    for c in data.cells:
        lab = "Norovirus" if c["pathogen"] == "Norovirus GII" else c["pathogen"]
        if (c["site_name"], lab, c["source"]) not in inc:
            continue
        sm, comp = c["mgs"], c["comp_wk"]
        comp_lin = np.expm1(comp) if c["comp_kernel"] == "log1p" else comp
        d = pd.DataFrame(dict(site_name=c["site_name"], state=c["state"], pathogen=lab, source=c["source"],
                              sample_id=sm["sample_id"].values, date=pd.to_datetime(sm["date"].values), week=c["weeks"],
                              clade=sm["clade_counts"].values, total=sm["total_read_pairs"].values,
                              rrna=sm["rrna_fraction"].values, tob=sm["tobamovirus_counts"].values,
                              profiled=sm["n_reads_profiled"].values))
        d["comp"] = comp_lin.reindex(d["week"]).values
        rows.append(d)
    L = pd.concat(rows, ignore_index=True)
    L["series"] = L.site_name + "|" + L.pathogen + "|" + L.source
    return L, dt


def within_site(data, n_boot=2000, seed=211):
    """Sample-level regression within each site x comparison-source series.

    log10 A_total = a_series + b_series * log10(comparator) + b1 * log10(non-rRNA share of reads)
                    + b2 * log10(tobamovirus share of non-rRNA reads) [+ depth + annual harmonics] + error.
    log10 A_Tobamovirus = log10 A_total - log10(non-rRNA share) - log10(tobamovirus share of non-rRNA), so b1 = b2 = 1
    means normalization removes that variation exactly. Samples with zero pathogen reads drop out of a log model, so
    the analysis is reported for SARS-CoV-2 and norovirus. Intervals resample states, the unit of inference for the
    clinical comparison sources in the main analysis (sites in a state share one Epic Cosmos or NHSN series).
    Also writes r2r_within_site_by_site.tsv: the share of comparator-unexplained variance removed at each site.
    """
    rng = np.random.default_rng(seed)
    L, _ = _sample_table(data)
    L["y"] = np.log10(L.clade.where(L.clade > 0) / L.total)
    L["c"] = np.log10(L.comp.where(L.comp > 0))
    L["x_nonrrna"] = np.log10(1 - L.rrna)
    L["x_tob"] = np.log10(L.tob / L.profiled) - L["x_nonrrna"]
    L["x_depth"] = np.log10(L.total)
    doy = L.date.dt.dayofyear.values
    for k_, f_ in (("s1", np.sin(2 * np.pi * doy / 365.25)), ("c1", np.cos(2 * np.pi * doy / 365.25)),
                   ("s2", np.sin(4 * np.pi * doy / 365.25)), ("c2", np.cos(4 * np.pi * doy / 365.25))):
        L[k_] = f_
    XA, SEAS = ["x_nonrrna", "x_tob"], ["s1", "c1", "s2", "c2"]
    XB = XA + ["x_depth"] + SEAS
    nz = L.drop_duplicates(["site_name", "pathogen", "sample_id"]).assign(nz=lambda d: d.clade > 0).groupby("pathogen").nz.mean()
    print("share of samples with at least one pathogen read pair:\n", nz.round(3).to_string())

    def resid(d, cols):
        out = []
        for _, g in d.groupby("series"):
            if len(g) < 12 or g.c.std() == 0:
                continue
            Z = np.column_stack([np.ones(len(g)), g.c.values])
            M = g[cols].values
            r = pd.DataFrame(M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0], columns=cols)
            r["site_name"], r["state"], r["series"] = g.site_name.values, g.state.values, g.series.values
            out.append(r)
        return pd.concat(out, ignore_index=True)

    def by_site(R):
        # share of the comparator-unexplained variance removed at each site (a site's series are pooled)
        out = []
        for (site, state), g in R.groupby(["site_name", "state"]):
            v = (g.y ** 2).mean()
            out.append(dict(site_name=site, state=state, n_observations=len(g), n_series=g.series.nunique(),
                            sd_unexplained=np.sqrt(v), sd_tobamovirus_fraction=(g.x_nonrrna + g.x_tob).std(),
                            var_reduction_nonrrna=1 - ((g.y - g.x_nonrrna) ** 2).mean() / v,
                            var_reduction_tob=1 - ((g.y - g.x_nonrrna - g.x_tob) ** 2).mean() / v))
        return pd.DataFrame(out)

    def stats(R):
        y = R.y.values
        def r2(xs):
            X = R[xs].values
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            return b, 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()
        b, r2a = r2(XA)
        _, r2b = r2(XB)
        _, r2_nodepth = r2(XA + SEAS)
        _, r2_noseas = r2(XA + ["x_depth"])
        _, r2_seas = r2(SEAS)
        v = (y ** 2).mean()
        xf = (R.x_nonrrna + R.x_tob).values   # log10 tobamovirus fraction of reads (residualized; the sum is linear)
        b_frac = (xf @ y) / (xf @ xf)
        return dict(b_tobfraction=b_frac, r2_tobfraction=1 - ((y - b_frac * xf) ** 2).sum() / (y ** 2).sum(),
                    b_nonrrna=b[0], b_tob=b[1], r2_composition=r2a, r2_added_depth=r2b - r2_nodepth,
                    r2_added_season=r2b - r2_noseas, r2_season_alone=r2_seas,
                    var_reduction_nonrrna=1 - ((R.y - R.x_nonrrna) ** 2).mean() / v,
                    var_reduction_tob=1 - ((R.y - R.x_nonrrna - R.x_tob) ** 2).mean() / v)

    rows, site_rows = [], []
    subsets = (("SARS-CoV-2", "All comparison sources", L[L.pathogen == "SARS-CoV-2"]),
               ("SARS-CoV-2", "WW-PCR", L[(L.pathogen == "SARS-CoV-2") & (L.source == "pcr")]),
               ("SARS-CoV-2", "Epic Cosmos", L[(L.pathogen == "SARS-CoV-2") & (L.source == "epic")]),
               ("SARS-CoV-2", "NHSN", L[(L.pathogen == "SARS-CoV-2") & (L.source == "nhsn")]),
               ("Norovirus", "All comparison sources", L[L.pathogen == "Norovirus"]))
    for pathogen, src, d in subsets:
        d = d.dropna(subset=["y", "c"] + XB)
        R = resid(d, ["y"] + XB)
        d = d[d.series.isin(set(R.series))]   # series with at least 12 samples; the same series enter every estimate
        est = stats(R)
        S = by_site(R)
        site_rows.append(S.assign(pathogen=pathogen, source=src))
        groups = {k: g for k, g in R.groupby("state")}
        keys = list(groups)
        bs = pd.DataFrame([stats(pd.concat([groups[k] for k in rng.choice(keys, len(keys))])) for _ in range(n_boot)])
        q = bs.quantile([0.025, 0.975])
        for k in est:
            rows.append(dict(pathogen=pathogen, source=src, quantity=k, estimate=est[k], ci_low=q.loc[0.025, k], ci_high=q.loc[0.975, k],
                             n_observations=len(R), n_series=R.series.nunique(), n_sites=R.site_name.nunique(),
                             n_samples=d.drop_duplicates(["site_name", "sample_id"]).shape[0]))
        for k, val in (("sites_var_reduced_tob", (S.var_reduction_tob > 0).sum()),
                       ("sites_tob_exceeds_nonrrna", (S.var_reduction_tob > S.var_reduction_nonrrna).sum()),
                       ("median_site_var_reduction_tob", S.var_reduction_tob.median()),
                       ("median_site_var_reduction_nonrrna", S.var_reduction_nonrrna.median()),
                       ("n_states", R.state.nunique())):
            rows.append(dict(pathogen=pathogen, source=src, quantity=k, estimate=val, n_observations=len(R),
                             n_series=R.series.nunique(), n_sites=R.site_name.nunique(),
                             n_samples=d.drop_duplicates(["site_name", "sample_id"]).shape[0]))
        # first differences between consecutive samples (at most 14 days apart) within a series
        d2 = d.sort_values(["series", "date"])
        g = d2.groupby("series")
        D = pd.DataFrame({c_: g[c_].diff() for c_ in ["y", "c"] + XA})
        D["gap"], D["site_name"], D["state"] = g["date"].diff().dt.days, d2.site_name, d2.state
        D = D[(D.gap > 0) & (D.gap <= 14)].dropna()
        # two-share coefficients and the one-marker coefficient from the same resample (keeps the random stream unchanged)
        fd = lambda S: np.concatenate([np.linalg.lstsq(S[["c"] + XA].values, S.y.values, rcond=None)[0][1:],
                                       np.linalg.lstsq(np.column_stack([S.c.values, (S.x_nonrrna + S.x_tob).values]),
                                                       S.y.values, rcond=None)[0][1:]])
        b = fd(D)
        groups = {k: v for k, v in D.groupby("state")}
        keys = list(groups)
        bb = np.array([fd(pd.concat([groups[k] for k in rng.choice(keys, len(keys))])) for _ in range(n_boot)])
        q = np.percentile(bb, [2.5, 97.5], axis=0)
        for i, k in enumerate(("b_nonrrna_first_difference", "b_tob_first_difference", "b_tobfraction_first_difference")):
            rows.append(dict(pathogen=pathogen, source=src, quantity=k, estimate=b[i], ci_low=q[0, i], ci_high=q[1, i],
                             n_observations=len(D), n_series=R.series.nunique(), n_sites=D.site_name.nunique(),
                             n_samples=d.drop_duplicates(["site_name", "sample_id"]).shape[0]))
    out = pd.DataFrame(rows)
    save(out, "within_site_regression")
    save(pd.concat(site_rows, ignore_index=True), "within_site_by_site")
    print(out.pivot(index=["pathogen", "source"], columns="quantity", values="estimate").round(2).T.to_string())
    print(out[["pathogen", "source", "n_observations", "n_series", "n_sites", "n_samples"]].drop_duplicates().to_string(index=False))


def within_site_points(data):
    """Per-observation values behind Supplementary Figure S18 (SARS-CoV-2, all comparison sources).

    Same construction as within_site(): log10 total read relative abundance and the two compositional terms are each
    residualized on log10 comparator within every series (at least 12 samples). Added-variable coordinates then
    remove the other compositional term, so the slope in each panel equals the coefficient of the joint regression.
    """
    L, _ = _sample_table(data)
    L = L[L.pathogen == "SARS-CoV-2"].copy()
    L["y"] = np.log10(L.clade.where(L.clade > 0) / L.total)
    L["c"] = np.log10(L.comp.where(L.comp > 0))
    L["x_nonrrna"] = np.log10(1 - L.rrna)
    L["x_tob"] = np.log10(L.tob / L.profiled) - L["x_nonrrna"]
    L = L.dropna(subset=["y", "c", "x_nonrrna", "x_tob"])
    out = []
    for _, g in L.groupby("series"):
        if len(g) < 12 or g.c.std() == 0:
            continue
        Z = np.column_stack([np.ones(len(g)), g.c.values])
        M = g[["y", "x_nonrrna", "x_tob"]].values
        r = pd.DataFrame(M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0], columns=["y", "x_nonrrna", "x_tob"])
        r["site_name"], r["source"], r["series"] = g.site_name.values, g.source.values, g.series.values
        out.append(r)
    R = pd.concat(out, ignore_index=True)
    def av(target, other):
        b_t = np.polyfit(R[other], R[target], 1)[0]
        b_y = np.polyfit(R[other], R.y, 1)[0]
        return R[target] - b_t * R[other], R.y - b_y * R[other]
    R["av_x_nonrrna"], R["av_y_nonrrna"] = av("x_nonrrna", "x_tob")
    R["av_x_tob"], R["av_y_tob"] = av("x_tob", "x_nonrrna")
    save(R, "within_site_points")
    for k in ("nonrrna", "tob"):
        print(k, "added-variable slope %.3f" % np.polyfit(R["av_x_" + k], R["av_y_" + k], 1)[0], "n", len(R))


def comp_variation(data, n_boot=2000, n_param=500, seed=2110):
    """Does variation in library composition account for when and where normalization helps?

    Compositional variation of a series = SD over its weeks of the 5-week smoothed weekly mean log10 tobamovirus
    fraction of all reads (the log ratio between the total-read and tobamovirus-normalized series).
    (a) split halves within a site x pathogen x source: change in dR against change in compositional variation;
    (b) linear mixed model of dR with compositional variation as a fixed effect, alone, with series length, and split
        into within-state and between-state parts; (c) parametric-bootstrap intervals for the variance shares;
    (d) the population associations of Supplementary Table S14 after accounting for compositional variation.
    """
    import statsmodels.formula.api as smf
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    dt = e.delta_table(e.correlations(data, norms=("ra", "tobamovirus")))
    k = data.kraken.copy()
    k["w"] = [e.week_index(d) for d in k["date"].values]
    k["lf"] = np.log10(k["tobamovirus_counts"] / k["n_reads_profiled"])
    sm = {}
    for s, g in k.groupby("site_name"):
        wk = g.groupby("w")["lf"].mean().sort_index()
        grid = pd.RangeIndex(wk.index.min(), wk.index.max() + 1)
        r = wk.reindex(grid).rolling(5, center=True, min_periods=1).mean()
        sm[s] = r[wk.reindex(grid).notna()]
    cells, halves = [], []
    for c in data.cells:
        lab = "Norovirus" if c["pathogen"] == "Norovirus GII" else c["pathogen"]
        ra, tb = e.cell_series(c, "ra"), e.cell_series(c, "tobamovirus")
        if ra is None or tb is None:
            continue
        j = pd.concat([ra["mgs"].rename("ra"), tb["mgs"].rename("tob"), ra["comp"].rename("comp")], axis=1, join="inner").dropna()
        if len(j) == 0:
            continue
        key = dict(site_name=c["site_name"], state=c["state"], pathogen=lab, source=c["source"])
        cells.append(dict(key, comp_sd=np.nanstd(sm[c["site_name"]].reindex(j.index).values)))
        if len(j) < 20:
            continue
        h, rec, ok = len(j) // 2, dict(key), True
        for nm, part in (("h1", j.iloc[:h]), ("h2", j.iloc[h:])):
            if (part.comp > 0).sum() < 2 or (part.ra > 0).sum() < 2:
                ok = False
                break
            rec["dr_" + nm] = e.spearman(part.tob.values, part.comp.values) - e.spearman(part.ra.values, part.comp.values)
            rec["comp_sd_" + nm] = np.nanstd(sm[c["site_name"]].reindex(part.index).values)
        if ok:
            halves.append(rec)
    CT = pd.DataFrame(cells).merge(dt, on=["site_name", "state", "pathogen", "source"])
    H = pd.DataFrame(halves).dropna()
    H["d_dr"], H["d_comp_sd"] = H.dr_h2 - H.dr_h1, H.comp_sd_h2 - H.comp_sd_h1
    save(CT, "composition_cells")
    save(H, "composition_split_half")

    def boot_sites(D, fn):
        gs = {k_: g for k_, g in D.groupby("site_name")}
        ks = list(gs)
        return np.percentile([fn(pd.concat([gs[k_] for k_ in rng.choice(ks, len(ks))])) for _ in range(n_boot)], [2.5, 97.5])

    rows = []
    for lab, D in (("All pathogens and sources", H), ("SARS-CoV-2", H[H.pathogen == "SARS-CoV-2"]),
                   ("Clinical sources", H[H.source != "pcr"]), ("WW-PCR", H[H.source == "pcr"]),
                   ("Epic Cosmos", H[H.source == "epic"]), ("NHSN", H[H.source == "nhsn"])):
        fn = lambda S: spearmanr(S.d_dr, S.d_comp_sd)[0]
        lo, hi = boot_sites(D, fn)
        rows.append(dict(analysis="split half", subset=lab, quantity="Spearman rho, change in dR vs change in compositional variation",
                         estimate=fn(D), ci_low=lo, ci_high=hi, n=len(D), n_sites=D.site_name.nunique()))
    for p_, s_ in (("SARS-CoV-2", "pcr"), ("SARS-CoV-2", "epic"), ("SARS-CoV-2", "nhsn")):
        g = CT[(CT.pathogen == p_) & (CT.source == s_)]
        for x, xl in (("comp_sd", "compositional variation"), ("n_weeks", "series length")):
            rho, pv = spearmanr(g.delta_r, g[x])
            rows.append(dict(analysis="across sites", subset=f"{p_} / {s_}", quantity=f"Spearman rho, dR vs {xl}", estimate=rho, p=pv,
                             n=len(g), n_sites=g.site_name.nunique()))
    site = CT.groupby(["site_name", "state"]).agg(n_weeks=("n_weeks", "max")).reset_index()
    site["comp_sd_full"] = [np.nanstd(sm[s].values) for s in site.site_name]
    rho, pv = spearmanr(site.n_weeks, site.comp_sd_full)
    rows.append(dict(analysis="across sites", subset="All sites", quantity="Spearman rho, series length vs compositional variation",
                     estimate=rho, p=pv, n=len(site), n_sites=len(site)))

    # mixed models
    CT["cell"], CT["one"] = CT.pathogen + " / " + CT.source, 1
    # the same WW-MGS series is scored against up to three comparison sources, so values for one site and pathogen
    # are not independent; the site x pathogen intercept carries that shared part
    CT["sp"] = CT.site_name + " | " + CT.pathogen
    CT["weeks10"] = (CT.n_weeks - CT.n_weeks.mean()) / 10
    CT["sd01"] = (CT.comp_sd - CT.comp_sd.mean()) / 0.1
    CT["sd_within"] = (CT.comp_sd - CT.groupby("state").comp_sd.transform("mean")) / 0.1
    CT["sd_between"] = (CT.groupby("state").comp_sd.transform("mean") - CT.comp_sd.mean()) / 0.1
    vc = {"cell": "0+C(cell)", "state": "0+C(state)", "site": "0+C(site_name)", "sp": "0+C(sp)"}
    lab = {"cell": "Pathogen × comparison source", "state": "State", "site": "Site within state",
           "sp": "Site × pathogen", "resid": "Residual"}
    KEYS = ("cell", "state", "site", "sp", "resid")
    fx = {"weeks10": "Series length (ΔR per ten weeks)", "sd01": "Compositional variation (ΔR per 0.1 log10 units)",
          "sd_within": "Compositional variation within state (ΔR per 0.1 log10 units)",
          "sd_between": "Compositional variation between states (ΔR per 0.1 log10 units)"}

    def fit(formula, d=CT, vc=vc):
        # two optimizers, keep the higher restricted likelihood (variance components can sit on the zero boundary)
        best = None
        for meth in ("lbfgs", "powell"):
            md = smf.mixedlm(formula, d, groups="one", vc_formula=vc, re_formula="0")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = md.fit(reml=True, method=meth, maxiter=5000)
            if best is None or r.llf > best[0].llf + 1e-6:
                best = (r, md)
        r, md = best
        v = dict(zip(md.exog_vc.names, r.vcomp))
        v["resid"] = r.scale
        return r, v

    mm = []
    fits = {}
    for name, formula in (("no covariate", "delta_r ~ 1"), ("series length", "delta_r ~ weeks10"),
                          ("compositional variation", "delta_r ~ sd01"),
                          ("compositional variation and series length", "delta_r ~ sd01 + weeks10"),
                          ("compositional variation within and between states", "delta_r ~ sd_within + sd_between")):
        r, v = fit(formula)
        fits[name] = (r, v)
        tot = sum(v.values())
        for k_ in KEYS:
            mm.append(dict(model=name, term=lab[k_], variance=v[k_], share=v[k_] / tot))
        for k_ in r.fe_params.index:
            if k_ != "Intercept":
                mm.append(dict(model=name, term=fx[k_], estimate=r.fe_params[k_], se=r.bse[k_], p=r.pvalues[k_]))
        print(name, "converged", r.converged, {k_: round(x / tot, 3) for k_, x in v.items()},
              {k_: "%+.4f (SE %.4f, p=%.3g)" % (r.fe_params[k_], r.bse[k_], r.pvalues[k_]) for k_ in r.fe_params.index if k_ != "Intercept"})
    # parametric bootstrap of the variance shares of the model without covariates
    r0, v0 = fits["no covariate"]
    cells_, states_, sites_, sps_ = CT.cell.unique(), CT.state.unique(), CT.site_name.unique(), CT.sp.unique()
    sh = []
    for _ in range(n_param):
        D = CT.copy()
        D["delta_r"] = (r0.fe_params["Intercept"]
                        + D.cell.map(dict(zip(cells_, rng.normal(0, np.sqrt(v0["cell"]), len(cells_)))))
                        + D.state.map(dict(zip(states_, rng.normal(0, np.sqrt(v0["state"]), len(states_)))))
                        + D.site_name.map(dict(zip(sites_, rng.normal(0, np.sqrt(v0["site"]), len(sites_)))))
                        + D.sp.map(dict(zip(sps_, rng.normal(0, np.sqrt(v0["sp"]), len(sps_)))))
                        + rng.normal(0, np.sqrt(v0["resid"]), len(D)))
        try:
            _, v = fit("delta_r ~ 1", D)
            tot = sum(v.values())
            sh.append([v[k_] / tot for k_ in KEYS])
        except Exception:
            pass
    q = np.percentile(np.array(sh), [2.5, 97.5], axis=0)
    print("parametric bootstrap draws:", len(sh))
    for i, k_ in enumerate(KEYS):
        for m_ in mm:
            if m_["model"] == "no covariate" and m_["term"] == lab[k_]:
                m_["share_low"], m_["share_high"] = q[0, i], q[1, i]
    # the model without the site x pathogen intercept, for the likelihood-ratio comparison
    vc3 = {k_: x for k_, x in vc.items() if k_ != "sp"}
    r3, _ = fit("delta_r ~ 1", vc=vc3)
    mm.append(dict(model="no covariate", term="Likelihood ratio for the site × pathogen intercept", estimate=2 * (r0.llf - r3.llf)))
    # the association with compositional variation on two other scales: the difference of Fisher z-transformed
    # correlations, and the percentile rank of dR within each pathogen x comparison source
    CT["dz"] = np.arctanh(np.clip(CT.r_norm, -0.999, 0.999)) - np.arctanh(np.clip(CT.r_base, -0.999, 0.999))
    CT["rk"] = CT.groupby("cell").delta_r.rank(pct=True)
    rz, _ = fit("dz ~ sd01")
    rr, _ = fit("rk ~ sd01", vc={k_: x for k_, x in vc.items() if k_ != "cell"})
    for nm, r_ in (("Fisher z scale", rz), ("rank within pathogen × comparison source", rr)):
        mm.append(dict(model=nm, term="Compositional variation (per 0.1 log10 units)", estimate=r_.fe_params["sd01"],
                       se=r_.bse["sd01"], p=r_.pvalues["sd01"]))
    # spread of the residuals by pathogen x comparison source, and their correlation between comparison sources
    r1 = fits["compositional variation"][0]
    rs = pd.Series(np.asarray(r1.resid), index=CT.index)
    sd_cell = rs.groupby(CT.cell).std()
    mm.append(dict(model="compositional variation", term="Residual SD by pathogen × comparison source, minimum", estimate=sd_cell.min()))
    mm.append(dict(model="compositional variation", term="Residual SD by pathogen × comparison source, maximum", estimate=sd_cell.max()))
    mm = pd.DataFrame(mm)
    eta = lambda col: (sum(len(g) * (g[col].mean() - site[col].mean()) ** 2 for _, g in site.groupby("state"))
                       / ((site[col] - site[col].mean()) ** 2).sum())
    mm = pd.concat([mm, pd.DataFrame([dict(model="series length", term="Share of between-site variance in series length explained by state",
                                           share=eta("n_weeks"))])], ignore_index=True)
    save(mm, "mixed_model_variance")
    print(mm.round(4).to_string(index=False))

    # population associations (Supplementary Table S14) after accounting for compositional variation
    smeta = data.site_meta[["site_name", "population_served"]].copy()
    smeta["population_served"] = pd.to_numeric(smeta["population_served"], errors="coerce")
    d = CT[CT.source.isin(CLINICAL)].merge(smeta, on="site_name")
    d = d[d.population_served.notna() & (d.population_served > 0)].copy()
    d["frac"] = d.population_served.astype(float) / (d.state.map(STATE_POP_APPROX_M) * 1e6)
    d["dr_c"] = d.delta_r - d.groupby(["pathogen", "source"]).delta_r.transform("median")
    ps = d.groupby("site_name").agg(frac=("frac", "first"), dr=("dr_c", "mean")).reset_index().merge(site, on="site_name")
    def partial(a, b, z):
        ra, rb, rz = rankdata(a), rankdata(b), rankdata(z)
        res = lambda u: u - np.polyval(np.polyfit(rz, u, 1), rz)
        from scipy.stats import pearsonr
        r_, _ = pearsonr(res(ra), res(rb))
        n_ = len(a)
        from scipy.stats import t as tdist
        tt = r_ * np.sqrt((n_ - 3) / (1 - r_ ** 2))
        return r_, 2 * tdist.sf(abs(tt), n_ - 3)
    for ql, (r_, p_) in (("Spearman rho, pooled dR vs share of state population", spearmanr(ps.dr, ps.frac)),
                         ("Spearman rho, pooled dR vs compositional variation", spearmanr(ps.dr, ps.comp_sd_full)),
                         ("Partial rank correlation, pooled dR vs share of state population given compositional variation", partial(ps.dr, ps.frac, ps.comp_sd_full)),
                         ("Partial rank correlation, pooled dR vs compositional variation given share of state population", partial(ps.dr, ps.comp_sd_full, ps.frac))):
        rows.append(dict(analysis="population", subset="Sites with disclosed population", quantity=ql, estimate=r_, p=p_, n=len(ps), n_sites=len(ps)))
    out = pd.DataFrame(rows)
    save(out, "composition_summary")
    print(out.round(3).to_string(index=False))


ALL = dict(mixed_model=mixed_model, paired_pcr=paired_pcr, smoothing=smoothing, split_half=split_half, precision=precision,
           population=population, rrna=rrna, noise=noise, depth=depth, ties=ties, composition=composition,
           within_site=within_site, within_site_points=within_site_points, comp_variation=comp_variation)

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    data = e.Data()
    for n in names:
        print("\n" + "#" * 30, n)
        ALL[n](data)
