"""Fast re-implementation of the manuscript correlation pipeline for revision analyses.

Mirrors code/compute_correlations.py + code/smoothing.py (same filters, kernels,
MMWR aggregation, min_periods=1 rolling mean, inclusion floors) but precomputes
weekly series once so that variants (window, centered/trailing, week subsets,
count thinning) are cheap. `validate()` checks it against
tables/normalization_correlations.tsv.

Kernels follow smoothing.SOURCE_KERNELS: WW-MGS series use an arithmetic mean for both the
within-week aggregation and the moving average (MGS_KERNEL; weekly_from_ids and cell_series);
WW-PCR uses expm1(mean(log1p(x))); Epic Cosmos and NHSN use an arithmetic mean. smooth() keeps
"log1p" as its default kernel (the WW-PCR kernel), so WW-MGS callers pass kernel=MGS_KERNEL.
"""
from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from pathlib import Path

import epiweeks
import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
import data_loaders as dl  # noqa: E402
from compute_correlations import PATHOGEN_SOURCES, CLINICAL_PATHOGEN_LABELS  # noqa: E402
from plot_config import get_state_for_site  # noqa: E402
from smoothing import MGS_KERNEL  # noqa: E402  ("arithmetic")

MIN_OVERLAP_WEEKS = 10
MIN_NONZERO_WEEKS = 2
NORMS = {
    "ra": None, "rrna": "nonrrna", "pmmov": "pmmov_counts", "tobrfv": "tobrfv_counts",
    "tobamovirus": "tobamovirus_counts", "human": "human_nonrrna_counts",
    "crassvirales": "crassvirales_counts", "sabc": "sabc_counts",
}


@lru_cache(maxsize=None)
def week_index(ts) -> int:
    """Integer id of the MMWR week containing a date (weeks are consecutive ints)."""
    d = pd.Timestamp(ts).date()
    return epiweeks.Week.fromdate(d).startdate().toordinal() // 7


def weekly(dates, values, kernel):
    """Weekly aggregate (log1p-mean or arithmetic mean) as Series indexed by week id.
    Returns None if fewer than two valid rows (matches the original early return)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & (v >= 0)
    if ok.sum() < 2:
        return None
    w = np.array([week_index(d) for d in np.asarray(dates)[ok]])
    x = np.log1p(v[ok]) if kernel == "log1p" else v[ok]
    return pd.Series(x).groupby(w).mean().sort_index()


def smooth(wk, window=5, mode="centered", kernel="log1p"):
    """Rolling mean on a contiguous week grid (min_periods=1); present weeks only."""
    if wk is None:
        return None
    grid = pd.RangeIndex(wk.index.min(), wk.index.max() + 1)
    g = wk.reindex(grid)
    r = g.rolling(window=window, center=(mode == "centered"), min_periods=1).mean()
    r = r[g.notna()]
    return np.expm1(r) if kernel == "log1p" else r


def spearman(a, b):
    if len(a) < 3:
        return np.nan
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# Rotavirus vs Epic Cosmos is excluded (91% of state-weeks suppressed).
EXCLUDE_DEFAULT = frozenset({("rotavirus", "epic")})


class Data:
    def __init__(self, exclude=EXCLUDE_DEFAULT):
        self.exclude = frozenset(exclude)
        ab = pd.read_csv(REPO / "data" / "abundance.tsv", sep="\t", parse_dates=["date"])
        k = pd.read_csv(REPO / "data" / "kraken_summary.tsv", sep="\t")
        k["sabc_counts"] = (k["f_prausnitzii_nonrrna_counts"] + k["r_intestinalis_nonrrna_counts"]
                            + k["p_dorei_nonrrna_counts"] + k["p_vulgatus_nonrrna_counts"])
        self.kraken = k
        kc = ["sample_id", "n_reads_profiled", "rrna_fraction"] + [c for c in NORMS.values() if c and c != "nonrrna"]
        self.ab = ab.merge(k[kc], on="sample_id", how="left", validate="many_to_one")
        # Canonical ra_* columns from the manuscript code, used whenever counts are not overridden,
        # so that results match the committed tables bit for bit.
        canon = dl.load_abundance()
        self.ra_cols = {n: c for n, c in dl.NORM_COLUMNS.items()}
        self.ab = self.ab.merge(canon[["sample_id", "taxid"] + list(self.ra_cols.values())],
                                on=["sample_id", "taxid"], how="left", validate="one_to_one")
        self.site_meta = dl.load_site_metadata()
        self.wwscan = dl.load_wwscan_pcr()
        self.nwss = dl.load_nwss_pcr()
        self.epic = dl.load_epic_clinical()
        self.nhsn = dl.load_nhsn_clinical()
        self.cells = self._build_cells()

    def mgs_frame(self, pcfg):
        taxids = dl.PATHOGEN_CONFIG[pcfg["key"]]["taxids"]
        m = self.ab[self.ab["taxid"].isin(taxids)]
        if len(taxids) > 1:  # combined influenza: sum counts within sample (same denominators)
            first = m.drop_duplicates("sample_id").set_index("sample_id")
            cols = ["clade_counts"] + [c for c in m.columns if c.startswith("ra_")]
            summed = m.groupby("sample_id")[cols].sum(min_count=1)
            m = first.drop(columns=cols).join(summed).reset_index()
        return m.sort_values(["site_name", "date"])

    def comparator(self, pcfg, site, source, dmin, dmax):
        """Return (weekly raw-aggregated series, kernel, comp_nonzero_weeks, pcr_source)."""
        key, label = pcfg["key"], pcfg["label"]
        if source == "pcr":
            wl = "Norovirus GII" if key == "norovirus_gii" else label
            s = self.wwscan[(self.wwscan["site_name"] == site) & (self.wwscan["pathogen"] == wl)]
            if not s.empty:
                wk = weekly(s["date"].values, s["concentration"].values, "log1p")
                if wk is not None:
                    inw = s[(s["date"] >= dmin) & (s["date"] <= dmax)]
                    return wk, "log1p", int((inw["concentration"] > 0).sum()), "wwscan"
            s = self.nwss[(self.nwss["site_name"] == site) & (self.nwss["pathogen"] == label)]
            if not s.empty:
                wk = weekly(s["date"].values, s["pcr_conc_raw"].values, "log1p")
                if wk is not None:
                    inw = s[(s["date"] >= dmin) & (s["date"] <= dmax)]
                    return wk, "log1p", int((inw["pcr_conc_raw"] > 0).sum()), "nwss"
            return None
        df = self.epic if source == "epic" else self.nhsn
        state = get_state_for_site(site)
        cl = CLINICAL_PATHOGEN_LABELS.get(key, label)
        s = df[(df["state"] == state) & (df["pathogen"] == cl)]
        if s.empty:
            return None
        col = "admissions" if "admissions" in s.columns else "encounters"
        wk = weekly(s["date"].values, s[col].values, "arithmetic")
        if wk is None:
            return None
        inw = s[(s["date"] >= dmin) & (s["date"] <= dmax)]
        return wk, "arithmetic", int((inw[col] > 0).sum()), None

    def _build_cells(self):
        cells = []
        for pcfg in PATHOGEN_SOURCES:
            if dl.PATHOGEN_CONFIG.get(pcfg["key"]) is None:
                continue
            pcfg = dict(pcfg, sources=[s for s in pcfg["sources"] if (pcfg["key"], s) not in self.exclude])
            mgs = self.mgs_frame(pcfg)
            for site, sm in mgs.groupby("site_name", sort=True):
                wk_ids = np.array([week_index(d) for d in sm["date"].values])
                nz = len(set(wk_ids[sm["clade_counts"].values > 0]))
                for source in pcfg["sources"]:
                    comp = self.comparator(pcfg, site, source, sm["date"].min(), sm["date"].max())
                    if comp is None:
                        continue
                    cells.append(dict(site_name=site, state=get_state_for_site(site), pathogen=pcfg["label"],
                                      key=pcfg["key"], source=source, mgs=sm, weeks=wk_ids, mgs_nonzero_weeks=nz,
                                      comp_wk=comp[0], comp_kernel=comp[1], comp_nonzero_weeks=comp[2],
                                      pcr_source=comp[3]))
        return cells


def ra_values(sm, norm, clade=None, total=None, marker=None, profiled=None):
    """Normalized abundance per sample; optional overrides allow thinned counts."""
    if clade is None and total is None and marker is None and profiled is None:
        return sm[dl.NORM_COLUMNS[norm]].values.astype(float)
    clade = sm["clade_counts"].values.astype(float) if clade is None else clade
    total = sm["total_read_pairs"].values.astype(float) if total is None else total
    col = NORMS[norm]
    if col is None:
        den = total
    elif col == "nonrrna":
        den = total * (1.0 - sm["rrna_fraction"].values)
    else:
        profiled = sm["n_reads_profiled"].values.astype(float) if profiled is None else profiled
        marker = sm[col].values.astype(float) if marker is None else marker
        den = marker * total / np.where(profiled > 0, profiled, np.nan)
    out = np.full(len(clade), np.nan)
    ok = np.isfinite(den) & (den > 0)
    out[ok] = clade[ok] / den[ok]
    return out


def cell_series(cell, norm, window=5, mode="centered", **overrides):
    """Aligned smoothed (mgs, comparator) on overlapping weeks -> DataFrame[week, mgs, comp]."""
    sm = cell["mgs"]
    vals = ra_values(sm, norm, **overrides)
    wk = weekly_from_ids(cell["weeks"], vals)
    ms = smooth(wk, window, mode, MGS_KERNEL)
    cs = smooth(cell["comp_wk"], window, mode, cell["comp_kernel"])
    if ms is None or cs is None:
        return None
    j = pd.concat([ms.rename("mgs"), cs.rename("comp")], axis=1, join="inner")
    return j


def weekly_from_ids(wk_ids, values, kernel=MGS_KERNEL):
    """Weekly aggregate of a WW-MGS series from precomputed week ids (arithmetic mean by default)."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & (v >= 0)
    if ok.sum() < 2:
        return None
    x = np.log1p(v[ok]) if kernel == "log1p" else v[ok]
    return pd.Series(x).groupby(wk_ids[ok]).mean().sort_index()


def correlations(data, norms=tuple(NORMS), window=5, mode="centered", week_filter=None, thin=None):
    """Long table of Spearman R per cell x normalization.

    week_filter: optional fn(cell, joined_df) -> boolean mask of weeks to keep.
    thin: optional fn(cell) -> dict of ra_values overrides (clade/total/marker/profiled by norm).
    """
    rows = []
    for cell in data.cells:
        ov = thin(cell) if thin else {}
        for norm in norms:
            o = ov.get(norm, {}) if thin else {}
            j = cell_series(cell, norm, window, mode, **o)
            if j is None:
                r, n = np.nan, 0
            else:
                if week_filter is not None:
                    j = j[week_filter(cell, j)]
                n = len(j)
                r = spearman(j["mgs"].values, j["comp"].values)
            rows.append(dict(site_name=cell["site_name"], state=cell["state"], pathogen=cell["pathogen"],
                             source=cell["source"], mgs_normalization=norm, spearman_r=r, n_weeks=n,
                             comp_nonzero_weeks=cell["comp_nonzero_weeks"],
                             mgs_nonzero_weeks=cell["mgs_nonzero_weeks"], pcr_source=cell["pcr_source"]))
    df = pd.DataFrame(rows)
    df["include"] = ((df["n_weeks"] >= MIN_OVERLAP_WEEKS) & (df["comp_nonzero_weeks"] >= MIN_NONZERO_WEEKS)
                     & (df["mgs_nonzero_weeks"] >= MIN_NONZERO_WEEKS))
    return df


def delta_table(corr, norm="tobamovirus", base="ra"):
    """Per-site paired delta R (norm - base) for included cells; Norovirus GII merged to Norovirus."""
    c = corr[corr["include"] & corr["spearman_r"].notna()].copy()
    c.loc[c["pathogen"] == "Norovirus GII", "pathogen"] = "Norovirus"
    idx = ["site_name", "state", "pathogen", "source"]
    a = c[c["mgs_normalization"] == norm].set_index(idx)["spearman_r"]
    b = c[c["mgs_normalization"] == base].set_index(idx)
    d = pd.concat([a.rename("r_norm"), b["spearman_r"].rename("r_base"), b["n_weeks"]], axis=1, join="inner")
    d["delta_r"] = d["r_norm"] - d["r_base"]
    return d.reset_index()


def validate(data):
    ref = pd.read_csv(REPO / "tables" / "normalization_correlations.tsv", sep="\t")
    mine = correlations(data)
    idx = ["site_name", "pathogen", "source", "mgs_normalization"]
    m = ref.merge(mine, on=idx, how="outer", suffixes=("_ref", "_new"), indicator=True)
    print("rows ref/new/both:", len(ref), len(mine), (m["_merge"] == "both").sum())
    both = m[m["_merge"] == "both"]
    d = (both["spearman_r_ref"] - both["spearman_r_new"]).abs()
    print("max |dR|:", d.max(), " n with |dR|>1e-9:", int((d > 1e-9).sum()),
          " NaN mismatch:", int((both["spearman_r_ref"].isna() != both["spearman_r_new"].isna()).sum()))
    for c in ["n_weeks", "comp_nonzero_weeks", "mgs_nonzero_weeks", "include"]:
        print(c, "mismatches:", int((both[c + "_ref"] != both[c + "_new"]).sum()))
    return mine


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    validate(Data(exclude=()))
