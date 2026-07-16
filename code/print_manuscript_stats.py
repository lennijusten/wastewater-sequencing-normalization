"""
Print manuscript-relevant statistics from the normalization analysis.

Designed to be called from the Quarto notebook after figures are generated.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from compute_correlations import load_correlations
from data_loaders import (
    load_abundance, load_site_metadata, load_sample_metadata,
    load_kraken_summary, load_nwss_pcr, load_wwscan_pcr,
    NORM_COLUMNS,
)

NORM_LABELS = {
    "ra": "A_total", "rrna": "A_non-rRNA", "pmmov": "A_PMMoV",
    "tobrfv": "A_ToBRFV", "tobamovirus": "A_Tobamovirus",
}

SOURCE_LABELS = {"pcr": "WW-PCR", "epic": "Epic", "nhsn": "NHSN"}

MAIN_PATHOGENS = ["SARS-CoV-2", "Influenza A", "RSV", "Norovirus", "HMPV"]

ALL_PATHOGENS = ["SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "HMPV",
                 "Norovirus", "Rotavirus", "Enterovirus D68"]


def _delta_r_stats(corr, pathogen, source, norm_key):
    """ΔR summary stats for one (pathogen × source × normalization) cell.

    Reads ``tables/normalization_summary_stats.tsv`` so stars and BH-FDR
    p-values match the figures. The ``corr`` argument is unused.
    """
    from data_loaders import load_summary_stats
    summ = load_summary_stats()
    row = summ[(summ["pathogen"] == pathogen)
                & (summ["source"] == source)
                & (summ["normalization"] == norm_key)]
    if row.empty:
        return None
    r = row.iloc[0]
    n = int(r["n_sites"])
    if n == 0:
        return None
    stars = r["stars"] if isinstance(r["stars"], str) else ""
    return {
        "n": n,
        "n_improved": int(r["n_improved"]) if pd.notna(r["n_improved"]) else 0,
        "mean_r_ra": float(r["baseline_mean_r"]),
        "mean_r_norm": float(r["normalized_mean_r"]),
        "mean_delta_r": float(r["mean_delta_r"]),
        "median_delta_r": float(r["median_delta_r"]),
        "stars": stars,
    }


def print_dataset_overview():
    """Print basic dataset statistics."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    meta = load_sample_metadata()
    kraken = load_kraken_summary()

    print(f"Samples: {len(meta):,}")
    print(f"Unique sites: {meta['site_name'].nunique()}")
    print(f"Date range: {meta['date'].min()} to {meta['date'].max()}")

    rrna = kraken["rrna_fraction"].dropna()
    print(f"rRNA fraction: median={rrna.median():.2f}, range=[{rrna.min():.2f}, {rrna.max():.2f}]")

    prof = kraken["n_reads_profiled"].dropna()
    print(f"\nKraken subsample size (n_reads_profiled):")
    print(f"  median={prof.median():,.0f}, range=[{prof.min():,.0f}, {prof.max():,.0f}], n={len(prof):,}")

    n_sra = meta["sra_accession"].notna().sum()
    print(f"\nSRA accessions: {n_sra}/{len(meta)} ({100*n_sra/len(meta):.0f}%)")
    print()


def print_normalization_comparison_stats():
    """Per-pathogen baseline R and best-normalization R + ΔR."""
    print("=" * 60)
    print("NORMALIZATION COMPARISON STATS")
    print("=" * 60)
    corr = load_correlations()

    for pathogen in ALL_PATHOGENS:
        print(f"\n--- {pathogen} ---")
        for source in ["pcr", "epic", "nhsn"]:
            sub = corr[(corr["pathogen"] == pathogen) & (corr["source"] == source)
                       & (corr["mgs_normalization"] == "ra")]
            if sub.empty:
                continue
            n_sites = sub["site_name"].nunique()
            mean_ra = sub["spearman_r"].mean()
            median_ra = sub["spearman_r"].median()

            # Best normalization
            best_norm = None
            best_mean_r = mean_ra
            for norm_key in ["rrna", "pmmov", "tobamovirus", "tobrfv"]:
                stats = _delta_r_stats(corr, pathogen, source, norm_key)
                if stats and stats["mean_r_norm"] > best_mean_r:
                    best_mean_r = stats["mean_r_norm"]
                    best_norm = norm_key

            print(f"  {SOURCE_LABELS[source]} (n={n_sites}): "
                  f"mean R(A_total)={mean_ra:.2f}, median={median_ra:.2f}")

            for norm_key in ["tobamovirus", "tobrfv", "pmmov", "rrna"]:
                stats = _delta_r_stats(corr, pathogen, source, norm_key)
                if stats is None:
                    continue
                marker = " <-- BEST" if norm_key == best_norm else ""
                print(f"    {NORM_LABELS[norm_key]}: mean R={stats['mean_r_norm']:.2f}, "
                      f"ΔR={stats['mean_delta_r']:+.2f}{stats['stars']}, "
                      f"improved {stats['n_improved']}/{stats['n']}{marker}")
    print()


def print_tobamovirus_stats():
    """Per-pathogen R(A_total) → R(A_Tobamovirus) by comparison source."""
    print("=" * 60)
    print("PER-SITE TOBAMOVIRUS NORMALIZATION STATS")
    print("=" * 60)
    corr = load_correlations()

    for pathogen in ALL_PATHOGENS:
        stats_by_source = []
        for source in ["pcr", "epic", "nhsn"]:
            stats = _delta_r_stats(corr, pathogen, source, "tobamovirus")
            if stats:
                stats_by_source.append((source, stats))

        if not stats_by_source:
            continue
        print(f"\n--- {pathogen} ---")
        for source, stats in stats_by_source:
            print(f"  {SOURCE_LABELS[source]}: "
                  f"R(A_total)={stats['mean_r_ra']:.2f} → R(A_Tobamovirus)={stats['mean_r_norm']:.2f}, "
                  f"ΔR={stats['mean_delta_r']:+.2f}{stats['stars']}, "
                  f"improved {stats['n_improved']}/{stats['n']}")
    print()


def print_epic_encounter_totals():
    """Epic encounter totals per pathogen, restricted to MGS states & window.

    Mirrors the analysis filter: only states containing at least one MGS site
    and only dates within the MGS sampling window are counted.
    """
    from data_loaders import load_epic_clinical
    print("=" * 60)
    print("EPIC ENCOUNTER TOTALS (MGS-matched states & window)")
    print("=" * 60)
    ep = load_epic_clinical()
    meta = load_sample_metadata()
    sites = load_site_metadata().set_index("site_name")["state"].to_dict()
    meta["state"] = meta["site_name"].map(sites)
    mgs_states = meta["state"].dropna().unique().tolist()
    dmin, dmax = meta["date"].min(), meta["date"].max()
    ep_filt = ep[ep["state"].isin(mgs_states)
                 & (ep["date"] >= dmin) & (ep["date"] <= dmax)]
    print(f"  {len(mgs_states)} MGS states, window {dmin.date()} to {dmax.date()}")
    for path in ["SARS-CoV-2", "Influenza A", "Influenza B",
                 "Influenza (combined)", "RSV", "HMPV",
                 "Norovirus", "Rotavirus"]:
        tot = ep_filt[ep_filt["pathogen"] == path]["encounters"].sum()
        print(f"    {path:25s}: {tot:>12,.0f}")
    print()


def print_per_pathogen_pcr_norm_stats():
    """Per-pathogen Wilcoxon for WW-PCR normalization vs clinical comparators.

    Reads ``tables/si_pcr_normalization_correlations.tsv`` (produced by
    ``plot_si_pcr_normalization_comparison.py``) and runs a per-pathogen
    Wilcoxon signed-rank test on the paired ΔR (Raw → PMMoV/Flow-pop norm)
    against each clinical comparator. P-values are BH-FDR corrected across
    all (source × clinical × normalization × pathogen) comparisons, matching
    the MGS analysis in Figure 3.

    Restricts to the 5 WW-SCAN + 11 NWSS (site × pathogen) pairs used in
    the main WW-MGS analysis so the site cohort matches the manuscript text
    (WW-SCAN takes precedence over NWSS where both are available).
    """
    from pathlib import Path
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests

    tsv = Path(__file__).resolve().parent.parent / "tables" / "si_pcr_normalization_correlations.tsv"
    if not tsv.exists():
        print(f"  Missing {tsv}; run plot_si_pcr_normalization_comparison.run() first.")
        return
    t = pd.read_csv(tsv, sep="\t")
    pc = t[t["section"] == "WW-PCR vs Clinical"].copy()

    # Restrict to (site_name, pathogen) pairs used in the main WW-MGS PCR
    # analysis (`load_correlations()`). For overlapping coverage, the main
    # analysis picks one pcr_source per site, so this filter naturally
    # enforces "WW-SCAN takes precedence" without us having to encode it.
    main_corr = load_correlations()
    main_pcr_pairs = set(
        main_corr[(main_corr["source"] == "pcr") & main_corr["include"]
                  & (main_corr["mgs_normalization"] == "ra")]
        .apply(lambda r: (r["site_name"], r["pathogen"]), axis=1))
    # SI TSV uses "Norovirus GII"; main correlations uses "Norovirus".
    si_to_main_pathogen = {"Norovirus GII": "Norovirus"}
    def _keep(row):
        path = si_to_main_pathogen.get(row["pathogen"], row["pathogen"])
        return (row["site_name"], path) in main_pcr_pairs
    pc = pc[pc.apply(_keep, axis=1)].copy()

    print("=" * 70)
    print("PER-PATHOGEN WW-PCR NORMALIZATION vs CLINICAL (Wilcoxon, BH-FDR)")
    print("=" * 70)

    rows = []
    for pcr_source in sorted(pc["pcr_source"].unique()):
        for clin in sorted(pc[pc["pcr_source"] == pcr_source]["row_label"].unique()):
            for norm in sorted(pc["pcr_type"].unique()):
                if norm == "Raw":
                    continue
                sub = pc[(pc["pcr_source"] == pcr_source)
                         & (pc["row_label"] == clin)
                         & (pc["pcr_type"].isin(["Raw", norm]))]
                for pathogen in sorted(sub["pathogen"].unique()):
                    p_sub = sub[sub["pathogen"] == pathogen]
                    raw = p_sub[p_sub["pcr_type"] == "Raw"].set_index("site_name")["spearman_r"]
                    nrm = p_sub[p_sub["pcr_type"] == norm].set_index("site_name")["spearman_r"]
                    common = raw.index.intersection(nrm.index)
                    dr = (nrm.loc[common] - raw.loc[common]).dropna()
                    if len(dr) < 6:
                        rows.append({"source": pcr_source, "clinical": clin,
                                      "norm": norm, "pathogen": pathogen,
                                      "n": len(dr), "median_dr": dr.median() if len(dr) else np.nan,
                                      "p_raw": np.nan})
                        continue
                    try:
                        _, p = wilcoxon(dr.values, alternative="two-sided")
                    except ValueError:
                        p = np.nan
                    rows.append({"source": pcr_source, "clinical": clin,
                                  "norm": norm, "pathogen": pathogen,
                                  "n": len(dr), "median_dr": float(dr.median()),
                                  "p_raw": float(p) if not np.isnan(p) else np.nan})

    df = pd.DataFrame(rows)
    # BH-FDR over rows with valid p
    valid = df["p_raw"].notna()
    if valid.sum() > 0:
        _, p_bh, _, _ = multipletests(df.loc[valid, "p_raw"].values, method="fdr_bh")
        df.loc[valid, "p_bh"] = p_bh
    df["sig"] = df.get("p_bh", pd.Series([np.nan]*len(df))).apply(
        lambda p: "***" if pd.notna(p) and p < 0.001
                  else "**" if pd.notna(p) and p < 0.01
                  else "*"  if pd.notna(p) and p < 0.05
                  else "")

    for (src, clin, norm), grp in df.groupby(["source", "clinical", "norm"]):
        print(f"\n{src} {clin} (Raw → {norm}):")
        print(f"  {'pathogen':18s}  n   median ΔR   p_BH       sig")
        for _, r in grp.iterrows():
            p_bh_str = f"{r['p_bh']:.2e}" if pd.notna(r.get("p_bh")) else "n/a"
            md_str = f"{r['median_dr']:+.3f}" if pd.notna(r["median_dr"]) else "—"
            print(f"  {r['pathogen']:18s}  {int(r['n']):<3d} {md_str:>9s}    {p_bh_str:<10s} {r['sig']}")
    print()
    return df


def print_cross_source_consistency():
    """Print stats on cross-source consistency of normalization benefit."""
    print("=" * 60)
    print("CROSS-SOURCE CONSISTENCY")
    print("=" * 60)
    corr = load_correlations()

    for pathogen in ["SARS-CoV-2", "Influenza A", "RSV"]:
        deltas = {}
        for source in ["pcr", "epic", "nhsn"]:
            stats = _delta_r_stats(corr, pathogen, source, "tobamovirus")
            if stats:
                deltas[SOURCE_LABELS[source]] = stats["mean_delta_r"]
        if len(deltas) >= 2:
            vals = list(deltas.values())
            spread = max(vals) - min(vals)
            formatted = {k: f"{v:+.2f}" for k, v in deltas.items()}
            print(f"  {pathogen} Tobamovirus ΔR: {formatted} (spread={spread:.2f})")
    print()


def render_site_metadata_markdown():
    """Render site_metadata.tsv as a region-ordered markdown table.

    Consumed by index.qmd via display(Markdown(...)). Emits one row per
    site with location/sample type, collection window, sample count, and
    median sampling interval.
    """
    from IPython.display import Markdown, display
    from data_loaders import load_site_metadata
    from plot_config import get_sorted_sites

    sites = load_site_metadata().copy()

    # Canonical ordering from plot_config: region → state → site name.
    order = {s: i for i, s in enumerate(get_sorted_sites(sites["site_name"]))}
    sites["_order"] = sites["site_name"].map(order).fillna(len(order))
    sites = sites.sort_values("_order").reset_index(drop=True)

    def _fmt_pop(p):
        try:
            p = int(p)
        except (ValueError, TypeError):
            return "—"
        if p >= 1_000_000: return f"{p/1_000_000:.1f}M"
        if p >= 10_000: return f"{p/1000:.0f}k"
        if p >= 1000: return f"{p/1000:.1f}k"
        return f"{p}"

    def _fmt_int(v):
        try: return f"{int(v):,}"
        except (ValueError, TypeError): return "—"

    cols = [
        ("Site", "site_name"),
        ("Region", "region"),
        ("Location type", "location_type"),
        ("Sample type", "sample_type"),
        ("Population", None),  # custom format
        ("Collection start", "collection_start_date"),
        ("Collection end", "collection_end_date"),
        ("N samples", "n_samples"),
        ("Med. sampling interval (d)", "median_sampling_interval_days"),
    ]

    lines = ["| " + " | ".join(h for h, _ in cols) + " |",
             "| " + " | ".join([":--"] * len(cols)) + " |"]
    for _, row in sites.iterrows():
        cells = []
        for header, col in cols:
            if header == "Population":
                cells.append(_fmt_pop(row.get("population_served", "")))
            elif col in ("n_samples", "median_sampling_interval_days"):
                cells.append(_fmt_int(row.get(col, "")))
            else:
                val = row.get(col, "")
                cells.append(str(val) if pd.notna(val) and val != "" else "—")
        lines.append("| " + " | ".join(cells) + " |")
    display(Markdown("\n".join(lines)))


def print_all():
    """Print all manuscript statistics."""
    print_dataset_overview()
    print_normalization_comparison_stats()
    print_tobamovirus_stats()
    print_epic_encounter_totals()
    print_per_pathogen_pcr_norm_stats()
    print_cross_source_consistency()


if __name__ == "__main__":
    print_all()
