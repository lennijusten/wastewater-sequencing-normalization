"""Deduplication sensitivity from the sequencing pipeline's per-library clade counts.

The pipeline writes one {hash}_clade_counts.tsv.gz per sequencing library, with reads_clade_total and
reads_clade_dedup per taxid. We sum libraries per sample, check the totals against data/abundance.tsv, and
rerun the concordance analysis with deduplicated pathogen counts.

The summed counts are committed as tables/r2r_dedup_counts.tsv.gz, and the script starts from that table
by default. To rebuild it from the per-library files, set three environment variables:
  DEDUP_COUNTS_PREFIX     S3 prefix holding the {hash}_clade_counts.tsv.gz files
  DEDUP_SAMPLE_LIBRARIES  table with columns sample_id and sample_library_internal
  DEDUP_LIBRARY_HASHES    table with columns sample_library and hash
Downloaded files are cached under ../cache_dedup/.
"""
import gzip, io, os, subprocess, sys, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import r2r_engine as e
from r2r_analyses import cell_summary, save

warnings.simplefilter("ignore")
REV = Path(__file__).resolve().parents[1]
CACHE = REV / "cache_dedup"
S3 = os.environ.get("DEDUP_COUNTS_PREFIX")
INV = os.environ.get("DEDUP_SAMPLE_LIBRARIES")
LIBS = os.environ.get("DEDUP_LIBRARY_HASHES")


def fetch(h):
    f = CACHE / f"{h}_clade_counts.tsv.gz"
    if not f.exists():
        r = subprocess.run(["aws", "s3", "cp", f"{S3}/{h}_clade_counts.tsv.gz", str(f), "--only-show-errors"], capture_output=True, text=True)
        if r.returncode != 0:
            return h, None
    return h, f


def main():
    if not (S3 and INV and LIBS):
        print("using committed tables/r2r_dedup_counts.tsv.gz")
        return pd.read_csv(REV / "tables" / "r2r_dedup_counts.tsv.gz", sep="\t")
    CACHE.mkdir(exist_ok=True)
    inv = pd.read_csv(INV, sep="\t", usecols=["sample_id", "sample_library_internal"]).drop_duplicates()
    libs = pd.read_csv(LIBS, sep="\t")
    m = inv.merge(libs, left_on="sample_library_internal", right_on="sample_library", how="left")
    print("paper samples", m["sample_id"].nunique(), "| libraries", len(m), "| without hash", int(m["hash"].isna().sum()))
    hashes = sorted(m["hash"].dropna().unique())
    with ThreadPoolExecutor(24) as pool:
        got = dict(pool.map(fetch, hashes))
    print("files fetched", sum(v is not None for v in got.values()), "missing", sum(v is None for v in got.values()))
    taxids = sorted({t for cfg in e.dl.PATHOGEN_CONFIG.values() for t in cfg["taxids"]})
    rows = []
    for h, f in got.items():
        if f is None: continue
        d = pd.read_csv(f, sep="\t", usecols=["taxid", "reads_clade_total", "reads_clade_dedup"])
        d = d[d["taxid"].isin(taxids)].assign(hash=h)
        rows.append(d)
    cc = pd.concat(rows).merge(m[["sample_id", "hash"]], on="hash")
    per = cc.groupby(["sample_id", "taxid"])[["reads_clade_total", "reads_clade_dedup"]].sum().reset_index()
    complete = m.groupby("sample_id")["hash"].apply(lambda s: s.notna().all() and all(got.get(x) is not None for x in s))
    ab = pd.read_csv(e.REPO / "data" / "abundance.tsv", sep="\t")
    j = ab.merge(per, on=["sample_id", "taxid"], how="left").fillna({"reads_clade_total": 0, "reads_clade_dedup": 0})
    j["complete"] = j["sample_id"].map(complete).fillna(False)
    jc = j[j["complete"]]
    print("samples with all libraries available:", jc["sample_id"].nunique(), "of", ab["sample_id"].nunique())
    print("rows where non-dedup total equals abundance.tsv clade_counts: %d of %d (%.2f%%)" % (
        (jc["reads_clade_total"] == jc["clade_counts"]).sum(), len(jc), 100 * (jc["reads_clade_total"] == jc["clade_counts"]).mean()))
    j.to_csv(REV / "tables" / "r2r_dedup_counts.tsv.gz", sep="\t", index=False)
    s = jc.groupby("pathogen").agg(reads_total=("clade_counts", "sum"), reads_dedup=("reads_clade_dedup", "sum"),
                                   median_total=("clade_counts", "median"), median_dedup=("reads_clade_dedup", "median"))
    s["duplicate_fraction"] = 1 - s["reads_dedup"] / s["reads_total"]
    save(s.reset_index(), "dedup_duplicate_fraction")
    print(s.round(3).to_string())
    return j


def rerun(j):
    data = e.Data()
    ded = j.set_index(["sample_id", "taxid"])["reads_clade_dedup"]
    ok = set(j.loc[j["complete"], "sample_id"])
    out = {}
    for mode in ("total", "dedup"):
        rows = []
        for cell in data.cells:
            sm = cell["mgs"]
            keep = sm["sample_id"].isin(ok).values
            if mode == "dedup":
                tax = e.dl.PATHOGEN_CONFIG[cell["key"]]["taxids"]
                clade = np.array([sum(ded.get((sid, t), 0) for t in tax) for sid in sm["sample_id"]], dtype=float)
            else:
                clade = sm["clade_counts"].values.astype(float)
            clade = np.where(keep, clade, np.nan)
            for norm in ("ra", "tobamovirus", "pmmov"):
                vals = e.ra_values(sm, norm, clade=clade)
                ms = e.smooth(e.weekly_from_ids(cell["weeks"], vals), kernel=e.MGS_KERNEL)
                cs = e.smooth(cell["comp_wk"], kernel=cell["comp_kernel"])
                if ms is None:
                    r, n = np.nan, 0
                else:
                    jj = pd.concat([ms.rename("m"), cs.rename("c")], axis=1, join="inner")
                    r, n = e.spearman(jj["m"].values, jj["c"].values), len(jj)
                rows.append(dict(site_name=cell["site_name"], state=cell["state"], pathogen=cell["pathogen"], source=cell["source"],
                                 mgs_normalization=norm, spearman_r=r, n_weeks=n, comp_nonzero_weeks=cell["comp_nonzero_weeks"],
                                 mgs_nonzero_weeks=cell["mgs_nonzero_weeks"]))
        df = pd.DataFrame(rows)
        df["include"] = (df["n_weeks"] >= 10) & (df["comp_nonzero_weeks"] >= 2) & (df["mgs_nonzero_weeks"] >= 2)
        out[mode] = df
    idx = ["site_name", "pathogen", "source", "mgs_normalization"]
    w = out["total"].merge(out["dedup"], on=idx, suffixes=("_total", "_dedup"))
    w = w[w["include_total"] & w["spearman_r_total"].notna() & w["spearman_r_dedup"].notna()]
    w["diff"] = w["spearman_r_dedup"] - w["spearman_r_total"]
    print("\nR, dedup minus non-dedup, per normalization:")
    print(w.groupby("mgs_normalization")["diff"].agg(n="size", median="median", median_abs=lambda x: x.abs().median(),
                                                      p95_abs=lambda x: x.abs().quantile(.95), max_abs=lambda x: x.abs().max()).round(4).to_string())
    a = cell_summary(e.delta_table(out["total"])); b = cell_summary(e.delta_table(out["dedup"]))
    c = a.merge(b, on=["pathogen", "source"], suffixes=("_total", "_dedup"))[["pathogen", "source", "n_sites_total", "median_total", "median_dedup", "ci_low_dedup", "ci_high_dedup"]]
    c["change"] = c["median_dedup"] - c["median_total"]
    save(c, "dedup_delta_r")
    print(c.round(3).to_string(index=False))
    print("cells positive: non-dedup %d, dedup %d of %d; max |change in median dR| %.3f; median |change| %.3f" % (
        (c["median_total"] > 0).sum(), (c["median_dedup"] > 0).sum(), len(c), c["change"].abs().max(), c["change"].abs().median()))
    ta, tb = e.delta_table(out["total"]), e.delta_table(out["dedup"])
    s = ta.merge(tb, on=["site_name", "pathogen", "source"], suffixes=("_t", "_d"))
    print("site-level dR: n=%d, sign agreement %.1f%%, Pearson r %.3f, median |change| %.3f" % (
        len(s), 100 * (np.sign(s["delta_r_t"]) == np.sign(s["delta_r_d"])).mean(), s[["delta_r_t", "delta_r_d"]].corr().iloc[0, 1],
        (s["delta_r_d"] - s["delta_r_t"]).abs().median()))


if __name__ == "__main__":
    rerun(main())
