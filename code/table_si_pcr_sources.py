#!/usr/bin/env python
"""
SI Table: WW-PCR comparison data sources.

Generates a markdown table mapping each CASPER WW-MGS site to its
wastewater PCR comparison data source (WastewaterSCAN or state/territory
NWSS), WastewaterSCAN site name (if applicable), available pathogen
targets, and PCR normalization targets.

Also records a "Status" column that captures whether the site's PCR data
is actually usable in the normalization analysis, and emits a summary
below the table. Sites can be unusable for several reasons:

  - No NWSS sewershed linked and no WastewaterSCAN match.
  - Linked NWSS sewershed stopped reporting before the MGS sampling window.
  - NWSS rows are all ``source == 'wws'`` (WastewaterSCAN submissions to
    NWSS), and the CC BY-NC 4.0 data-paper license limits usage to before
    WWSCAN_CUTOFF, leaving fewer than ten MMWR weeks of MGS overlap.
  - State/territory NWSS reporting in the MGS window is too sparse
    (<10 MMWR weeks per pathogen).
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display, Markdown

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import get_sorted_sites, PATHOGEN_ORDER
from data_loaders import (
    load_site_metadata, load_sample_metadata,
    load_nwss_pcr, load_wwscan_pcr,
    WWSCAN_SITE_MATCHES,
)
from compute_correlations import load_correlations
from download_nwss import SEWERSHED_MATCHES

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WWSCAN_CUTOFF = pd.Timestamp("2025-09-15")


_SHORT_NAMES = {
    "Influenza A": "IAV",
    "Influenza B": "IBV",
    "Enterovirus D68": "EV-D68",
    "Norovirus GII": "Norovirus GII",
}

_STATE_ABBREV = {
    "Massachusetts": "MA", "Illinois": "IL", "Iowa": "IA", "Missouri": "MO",
    "Florida": "FL", "Oklahoma": "OK", "California": "CA", "Idaho": "ID",
    "Hawaii": "HI", "New York": "NY",
}

EMDASH = "—"


def _sorted_pathogen_str(pathogens):
    if not pathogens:
        return EMDASH
    order = {p: i for i, p in enumerate(PATHOGEN_ORDER)}
    named = [_SHORT_NAMES.get(p, p) for p in pathogens]
    return ", ".join(sorted(named, key=lambda x: order.get(
        next((k for k, v in _SHORT_NAMES.items() if v == x), x), 99)))


def _get_nwss_ids(site_name):
    ids = SEWERSHED_MATCHES.get(site_name, [])
    return ", ".join(str(s) for s in ids) if ids else EMDASH


def _get_wwscan_site(site_name, site_meta):
    for _, (wwscan_names, casper_name) in WWSCAN_SITE_MATCHES.items():
        if casper_name == site_name:
            if isinstance(wwscan_names, list):
                plant_str = "; ".join(wwscan_names)
            else:
                plant_str = wwscan_names
            row = site_meta[site_meta["site_name"] == site_name]
            if not row.empty:
                city = row.iloc[0].get("city", "")
                state = row.iloc[0].get("state", "")
                state_abbr = _STATE_ABBREV.get(state, state)
                if city and state_abbr:
                    return f"{plant_str} ({city}, {state_abbr})"
            return plant_str
    return EMDASH


def _get_norm_targets(site_name, nwss, wwscan):
    """Determine which PCR normalization targets are available."""
    site_wwscan = wwscan[wwscan["site_name"] == site_name]
    site_nwss = nwss[nwss["site_name"] == site_name]
    has_wwscan = not site_wwscan.empty

    norms = []
    if has_wwscan:
        if site_wwscan["concentration_pmmov_norm"].notna().any():
            norms.append("PMMoV")
    else:
        if not site_nwss.empty:
            if site_nwss["pcr_conc_pmmov_norm"].notna().any():
                norms.append("PMMoV")
            if site_nwss["pcr_conc_flowpop_norm"].notna().any():
                norms.append("Flow-population")

    return ", ".join(norms) if norms else EMDASH


def _load_raw_nwss_sources():
    """For each mapped site, return a dict with source info:
      - ``all``: every source that has ever reported at the linked sewershed(s)
      - ``rows``: the unfiltered rows so the classifier can check dates

    Reads the per-pathogen CSVs produced by ``code/download_nwss.py``
    (``data/nwss/nwss_*.csv``), which carry the ``source`` column and are
    pre-filtered to CASPER sewersheds.
    """
    files = sorted(glob.glob(str(_DATA_DIR / "nwss" / "nwss_*.csv")))
    if not files:
        return {}
    pieces = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            # An NWSS cache shard might be missing, truncated, or empty;
            # skip it and continue building from the remaining files.
            continue
        # Downloader uses ``site`` for the sewershed id; normalize to the
        # state-level CSV column name used in the older cache.
        site_col = "site" if "site" in df.columns else "sewershed_id"
        if site_col not in df.columns or "source" not in df.columns:
            continue
        pieces.append(df[[site_col, "source", "sample_collect_date"]].rename(
            columns={site_col: "sewershed_id"}))
    if not pieces:
        return {}
    raw = pd.concat(pieces, ignore_index=True)
    raw["sewershed_id"] = raw["sewershed_id"].astype(str)
    raw["date"] = pd.to_datetime(raw["sample_collect_date"], errors="coerce")
    # Normalize source labels. The state-level cache used "wws" / "state_territory";
    # the current Socrata API returns "WastewaterSCAN" / "State_Territory".
    # Collapse both to the canonical short names used by the classifier.
    _SRC_MAP = {
        "wastewaterscan": "wws", "wws": "wws",
        "state_territory": "state_territory",
        "cdc_verily": "cdc_verily", "cdc_biobot": "cdc_biobot",
    }
    raw["source"] = (raw["source"].astype(str).str.lower()
                      .map(_SRC_MAP).fillna(raw["source"]))

    result = {}
    for site, shed_ids in SEWERSHED_MATCHES.items():
        sub = raw[raw["sewershed_id"].isin(str(s) for s in shed_ids)]
        result[site] = {
            "all": sorted(set(sub["source"].dropna())),
            "rows": sub,
        }
    return result


def _classify_site(site, nwss, wwscan, corr_sites, nwss_sources, mgs_start):
    """Return (used_source, status, reason) for a site.

    used_source: 'WastewaterSCAN' / 'NWSS (state)' / 'None'
    status:      'used' / 'no-link' / 'wws-only cutoff'
                 / 'discontinued sewershed' / 'sparse'
    """
    if site in corr_sites:
        site_ww = wwscan[wwscan["site_name"] == site]
        if not site_ww.empty:
            return "WastewaterSCAN", "used", ""
        return "NWSS (state)", "used", ""

    has_ww_link = site in {casper for _, (_, casper) in WWSCAN_SITE_MATCHES.items()}
    info = nwss_sources.get(site, {})
    # SEWERSHED_MATCHES carries empty lists ([]) as "no match" sentinels.
    has_nwss_link = bool(SEWERSHED_MATCHES.get(site))
    if not has_ww_link and not has_nwss_link:
        return "None", "no-link", "no NWSS sewershed or WW-SCAN match"

    mgs_t0 = mgs_start.get(site, pd.Timestamp.min)
    raw_rows = info.get("rows", pd.DataFrame(columns=["source", "date"]))
    in_win = raw_rows[raw_rows["date"] >= mgs_t0]
    in_win_srcs = set(in_win["source"].dropna())

    # No raw NWSS rows at all in-window (e.g., Miami sewershed 310 stopped
    # reporting in Dec 2023 — before the MGS window).
    if has_nwss_link and in_win.empty:
        return ("None", "discontinued sewershed",
                "linked sewershed stopped reporting before MGS window")

    # In-window rows exist but all from the ``wws`` source, which is
    # license-restricted to pre-cutoff dates (Boehm et al., 2026).
    if in_win_srcs and in_win_srcs.issubset({"wws"}):
        return ("None", "wws-only cutoff",
                "NWSS rows in-window all WastewaterSCAN-sourced; "
                "post-cutoff use restricted by data-paper license")

    return ("None", "sparse",
            "fewer than 10 MMWR weeks of state-lab reporting in MGS window")


def generate_table():
    site_meta = load_site_metadata()
    nwss = load_nwss_pcr()
    wwscan = load_wwscan_pcr()
    samples = load_sample_metadata()
    corr = load_correlations()

    # Sites where at least one (pathogen, normalization) PCR correlation
    # passed the >= 10-week inclusion filter.
    corr_sites = set(
        corr[corr["source"] == "pcr"]["site_name"].str.replace(
            r"\s*\(SB\)\s*$", "", regex=True).unique())

    nwss_sources = _load_raw_nwss_sources()
    mgs_start = samples.groupby("site_name")["date"].min().to_dict()

    unique_sites = sorted(site_meta["site_name"].unique())

    rows = []
    for site in unique_sites:
        nwss_ids = _get_nwss_ids(site)
        wwscan_site_name = _get_wwscan_site(site, site_meta)

        site_wwscan = wwscan[wwscan["site_name"] == site]
        site_nwss = nwss[nwss["site_name"] == site]

        used_source, status, reason = _classify_site(
            site, nwss, wwscan, corr_sites, nwss_sources, mgs_start)

        if used_source == "WastewaterSCAN":
            pathogens = set(site_wwscan["pathogen"].unique())
        elif used_source == "NWSS (state)":
            pathogens = set(site_nwss["pathogen"].unique())
        else:
            pathogens = set()

        nwss_srcs = ", ".join(nwss_sources.get(site, {}).get("all", [])) or EMDASH

        rows.append({
            "Site": site,
            "NWSS sewershed ID": nwss_ids,
            "NWSS source(s)": nwss_srcs,
            "WW-PCR used": used_source,
            "Status": status,
            "WastewaterSCAN site": wwscan_site_name,
            "Pathogen targets": _sorted_pathogen_str(pathogens),
            "WW-PCR norm. targets": _get_norm_targets(site, nwss, wwscan),
            "_reason": reason,
        })

    table = pd.DataFrame(rows)
    ordered = get_sorted_sites(table["Site"].tolist())
    table = table.set_index("Site").loc[ordered].reset_index()
    display_cols = [c for c in table.columns if not c.startswith("_")]
    md = table[display_cols].to_markdown(index=False)

    # ----------------------------------------------------------------
    # Summary stats. Counts are reported as
    #   <unique sites> (<(site × sequencing lab) combinations>)
    # All samples come from the MU sequencing pipeline, so each site
    # contributes one entry to the normalization analysis (no per-lab
    # splits). The previous "site × lab combination" framing collapses
    # to a plain per-site count.
    # ----------------------------------------------------------------
    n_total_sites = len(table)
    used_mask = table["Status"] == "used"

    n_ww_sites = int((table["WW-PCR used"] == "WastewaterSCAN").sum())
    n_nwss_sites = int((table["WW-PCR used"] == "NWSS (state)").sum())
    n_none_sites = n_total_sites - int(used_mask.sum())

    lines = [
        "",
        f"**WW-PCR comparison coverage ({n_total_sites} sites):**",
        "",
        f"- WastewaterSCAN (used): {n_ww_sites} sites",
        f"- NWSS state/territory (used): {n_nwss_sites} sites",
        f"- No usable WW-PCR: {n_none_sites} sites",
        "",
        "**Reason for not using WW-PCR:**",
        "",
    ]
    reason_labels = [
        ("no-link", "no NWSS sewershed or WW-SCAN match"),
        ("wws-only cutoff",
         "NWSS data sourced only from WastewaterSCAN; "
         "post-cutoff use restricted by data-paper license"),
        ("discontinued sewershed",
         "linked sewershed stopped reporting before MGS window"),
        ("sparse",
         "fewer than 10 MMWR weeks of state-lab reporting in MGS window"),
    ]
    status_counts = table["Status"].value_counts().to_dict()
    for key, label in reason_labels:
        if key in status_counts:
            sites = table.loc[table["Status"] == key, "Site"].tolist()
            lines.append(
                f"- {label} ({status_counts[key]} sites): "
                f"{', '.join(sites)}")
    lines.append("")

    return md, "\n".join(lines)


def run():
    md, summary = generate_table()
    display(Markdown(md))
    display(Markdown(summary))
    return md


if __name__ == "__main__":
    md, summary = generate_table()
    print(md)
    print(summary)
