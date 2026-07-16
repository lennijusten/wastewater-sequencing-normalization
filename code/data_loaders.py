"""
Data loading module for the WW-MGS normalization manuscript.

Loads pre-processed, anonymized TSV files from the data/ directory.
All functions resolve paths relative to this module's location.

Usage:
    from data_loaders import load_abundance, load_nwss_pcr, ...
"""

from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# Path resolution
# =============================================================================

_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parent
_DATA_DIR = _REPO_ROOT / "data"
_TABLES_DIR = _REPO_ROOT / "tables"

# Module-level cache: datasets loaded once per Python session
_cache = {}


def _load_tsv(filename):
    """Load a TSV from the data directory (cached)."""
    if filename in _cache:
        return _cache[filename].copy()
    path = _DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path, sep="\t")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    _cache[filename] = df
    return df.copy()


# =============================================================================
# Pathogen configuration
# =============================================================================

PATHOGEN_CONFIG = {
    "sars-cov-2": {"label": "SARS-CoV-2", "taxids": [2697049]},
    "influenza_a": {"label": "Influenza A", "taxids": [197911]},
    "influenza_b": {"label": "Influenza B", "taxids": [197912]},
    # Combined influenza row: MGS abundance is Flu A + Flu B summed per
    # sample-normalization; paired against NHSN (A+B lab-confirmed admissions)
    # and Epic general-influenza ICD codes (J09-J11, not lab-filtered).
    "influenza_combined": {
        "label": "Influenza (combined)", "taxids": [197911, 197912]},
    "rsv": {"label": "RSV", "taxids": [3049954]},
    "hmpv": {"label": "HMPV", "taxids": [3048148]},
    "norovirus": {"label": "Norovirus", "taxids": [11983]},
    "norovirus_gii": {"label": "Norovirus GII", "taxids": [122929]},
    "rotavirus": {"label": "Rotavirus", "taxids": [28875]},
    "enterovirus_d68": {"label": "Enterovirus D68", "taxids": [42789]},
}

# NWSS pathogens (available through NWSS portal)
NWSS_PATHOGEN_MAP = {
    "sars-cov-2": PATHOGEN_CONFIG["sars-cov-2"],
    "influenza_a": PATHOGEN_CONFIG["influenza_a"],
    "rsv": PATHOGEN_CONFIG["rsv"],
}

# Normalization column mapping: norm_key -> column derived by load_abundance
NORM_COLUMNS = {
    "ra": "ra_total",
    "rrna": "ra_nonrrna",
    "pmmov": "ra_pmmov",
    "tobrfv": "ra_tobrfv",
    "tobamovirus": "ra_tobamovirus",
    "human": "ra_human",
    "crassvirales": "ra_crassvirales",
    "sabc": "ra_sabc",
}


# =============================================================================
# Core data loaders
# =============================================================================

def load_abundance():
    """Load abundance.tsv and apply the normalization formulas.

    abundance.tsv on disk holds only source columns
    (sample_id, sra_accession, site_name, date, taxid, pathogen,
    total_read_pairs, clade_counts). The eight ra_*
    normalized-abundance columns (ra_total, ra_nonrrna, ra_pmmov,
    ra_tobrfv, ra_tobamovirus, ra_human, ra_crassvirales, ra_sabc)
    are derived here at read time from kraken_summary.tsv via
    code/normalize.py — that module is the single canonical source
    for those formulas.

    The post-normalization DataFrame is cached separately from the
    raw TSVs so the join + arithmetic runs at most once per session.
    """
    cache_key = "_abundance_normalized"
    if cache_key in _cache:
        return _cache[cache_key].copy()
    raw = _load_tsv("abundance.tsv")
    kraken = _load_tsv("kraken_summary.tsv")
    from normalize import apply_normalizations
    enriched = apply_normalizations(raw, kraken)
    _cache[cache_key] = enriched
    return enriched.copy()


def load_mgs_pathogen_data(taxids=None, pathogen_key=None):
    """Load MGS abundance data, optionally filtered by taxids or pathogen key.

    Args:
        taxids: list of NCBI taxids to filter to
        pathogen_key: key in PATHOGEN_CONFIG (e.g., 'sars-cov-2')

    Returns filtered abundance DataFrame.
    """
    df = load_abundance()

    if pathogen_key is not None and taxids is None:
        config = PATHOGEN_CONFIG.get(pathogen_key)
        if config is None:
            raise ValueError(f"Unknown pathogen key: {pathogen_key}")
        taxids = config["taxids"]

    if taxids is not None:
        df = df[df["taxid"].isin(taxids)].copy()

    return df


def load_sample_metadata():
    """Load sample_metadata.tsv: per-sample info.

    Returns DataFrame with columns:
        sample_id, sra_accession, site_name, date, total_read_pairs
    """
    return _load_tsv("sample_metadata.tsv")


def load_site_metadata():
    """Load site_metadata.tsv: per-site info.

    Returns DataFrame with columns:
        site_name, state, city, region, population_served,
        median_sample_age_days
    """
    return _load_tsv("site_metadata.tsv")


def load_summary_stats():
    """Load the canonical per-pathogen × source × normalization summary table.

    Produced by ``code/compute_summary_stats.py`` and serialized at
    ``tables/normalization_summary_stats.tsv``. One row per
    (pathogen, source, normalization) with baseline/normalized R, paired
    ΔR stats (mean, median, bootstrap 95% CI, improved/degraded counts),
    raw Wilcoxon p, BH-FDR-corrected p (within pathogen × source across
    the 8 non-baseline methods), and significance stars.

    Downstream consumers load this table so significance labels match
    across the paper without re-running Wilcoxon / BH-FDR / bootstraps.
    """
    path = _TABLES_DIR / "normalization_summary_stats.tsv"
    if not path.exists():
        raise FileNotFoundError(
            f"Summary stats table not found: {path}\n"
            f"Run: python code/compute_summary_stats.py")
    return pd.read_csv(path, sep="\t")


def load_kraken_summary():
    """Load kraken_summary.tsv: marker counts and fractions per sample.

    Returns DataFrame with columns:
        sample_id, site_name, date, n_reads_profiled, n_reads_passed_qc,
        rrna_fraction, pmmov_counts, tobrfv_counts, tobamovirus_counts,
        virus_counts, *_counts_scaled, *_fraction
    """
    return _load_tsv("kraken_summary.tsv")


# =============================================================================
# Comparison data loaders
# =============================================================================

def load_nwss_pcr():
    """Load NWSS PCR data, filtered to matched CASPER sewersheds (cached).

    Loads from data/nwss/cached/ (bundled state-level CSVs from Feb 2026
    NWSS download). Alternatively, fresh data can be downloaded with
    download_nwss.py into data/nwss/ — those files take precedence if present.

    Returns DataFrame with columns:
        site_name, date, pathogen, pcr_conc_raw, pcr_conc_pmmov_norm,
        pcr_conc_flowpop_norm
    """
    if "_nwss_pcr" in _cache:
        return _cache["_nwss_pcr"].copy()

    from download_nwss import SEWERSHED_MATCHES, ENDPOINTS
    from collections import defaultdict

    sewershed_to_sites = defaultdict(list)
    for site, ids in SEWERSHED_MATCHES.items():
        for sid in ids:
            sewershed_to_sites[str(sid)].append(site)

    nwss_dir = _DATA_DIR / "nwss"
    cached_dir = nwss_dir / "cached"

    # Collect CSV files: prefer fresh downloads, fall back to cached
    csv_files = {}  # pathogen_key -> path
    for pathogen_key in ENDPOINTS:
        # Fresh download (from download_nwss.py)
        fresh = nwss_dir / f"nwss_{pathogen_key}.csv"
        if fresh.exists():
            csv_files[pathogen_key] = [fresh]
            continue
        # Cached state-level files
        if cached_dir.exists():
            pattern = f"cdc_nwss_{pathogen_key}_*.csv"
            state_files = sorted(cached_dir.glob(pattern))
            if state_files:
                # Keep only the latest per state
                latest = {}
                for f in state_files:
                    # Extract state from filename: cdc_nwss_{pathogen}_{state}_{date}.csv
                    parts = f.stem.split("_")
                    state = parts[-2]  # e.g., "mo", "ca"
                    latest[state] = f
                csv_files[pathogen_key] = list(latest.values())

    if not csv_files:
        raise FileNotFoundError(
            f"No NWSS data found in {nwss_dir} or {cached_dir}.\n"
            f"Run: python code/download_nwss.py")

    all_rows = []
    for pathogen_key, paths in csv_files.items():
        config = ENDPOINTS[pathogen_key]
        for csv_path in paths:
            df = pd.read_csv(csv_path, low_memory=False)

            # Identify sewershed ID column (varies between API vs portal downloads)
            site_col = None
            for candidate in ["sewershed_id", "site", "wwtp_id"]:
                if candidate in df.columns:
                    site_col = candidate
                    break
            if site_col is None:
                continue

            df[site_col] = df[site_col].astype(str)

            if "sample_collect_date" in df.columns:
                df["date"] = pd.to_datetime(df["sample_collect_date"])
            elif "date" not in df.columns:
                continue

            for col in ["pcr_target_avg_conc_lin", "pcr_target_mic_lin", "pcr_target_flowpop_lin"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            # Enforce WastewaterSCAN data release cutoff (CC BY-NC 4.0,
            # Boehm et al. 2024, 2026). Only the WastewaterSCAN source
            # is restricted; CDC-Verily is a separate partnership.
            WWSCAN_CUTOFF = pd.Timestamp("2025-09-15")
            if "source" in df.columns:
                is_wws = df["source"].astype(str).str.lower().isin(
                    {"wws", "wastewaterscan"})
                past_cutoff = df["date"] > WWSCAN_CUTOFF
                df = df[~(is_wws & past_cutoff)].copy()

                # Restrict to state/territory-reported rows (Table S1
                # labels every NWSS site "NWSS state/territory"); avoids
                # mixing labs/assays on different concentration scales.
                df = df[df["source"].astype(str).str.lower()
                        == "state_territory"].copy()

            # Filter to matched sewersheds only
            matched = df[df[site_col].isin(sewershed_to_sites)]
            for _, row in matched.iterrows():
                sid = row[site_col]
                for site_name in sewershed_to_sites[sid]:
                    all_rows.append({
                        "site_name": site_name,
                        "date": row.get("date"),
                        "pathogen": config["name"],
                        "pcr_conc_raw": row.get("pcr_target_avg_conc_lin", np.nan),
                        "pcr_conc_pmmov_norm": row.get("pcr_target_mic_lin", np.nan),
                        "pcr_conc_flowpop_norm": row.get("pcr_target_flowpop_lin", np.nan),
                    })

    result = pd.DataFrame(all_rows)
    if not result.empty:
        result["date"] = pd.to_datetime(result["date"])
    _cache["_nwss_pcr"] = result
    return result.copy()


def load_nwss_pcr_by_pathogen():
    """Load NWSS PCR data grouped by pathogen key.

    Returns dict: pathogen_key -> DataFrame
    """
    df = load_nwss_pcr()
    result = {}
    label_to_key = {v["label"]: k for k, v in NWSS_PATHOGEN_MAP.items()}
    for label, group in df.groupby("pathogen"):
        key = label_to_key.get(label)
        if key:
            result[key] = group.copy()
    return result


# WastewaterSCAN site matching
WWSCAN_SITE_MATCHES = {
    "MA_Boston_DITPN": ("Deer Island Treatment Plant", "Boston DITP North, MA"),
    "MA_Boston_DITPS": ("Deer Island Treatment Plant", "Boston DITP South, MA"),
    # Miami-Dade CDWWTP: no valid WWSCAN match (NWSS sewershed 310 stopped Dec 2023)
    "ID_Boise_LW": (["West Boise Water Renewal Facility",
                      "Lander Street Water Renewal Facility"], "Boise RWF, ID"),
    "CA_Riverside_RWQCP": ("Riverside Water Quality Control Plant", "Riverside WQCP, CA"),
    "CA_PaloAlto_RWQCP": ("Palo Alto Regional Water Quality Control Plant", "Palo Alto RWQCP, CA"),
    "CA_Sacramento_EWRRF": ("Sacramento Regional Wastewater Treatment Plant", "Sacramento, CA"),
    "CA_Ontario_RP1": ("Regional Water Recycling Plant No.1 (RP-1)", "Ontario, CA"),
    "IA_Ottumwa_WPCF": ("Ottumwa WPCF", "Ottumwa WPCF, IA"),
}

WWSCAN_PATHOGEN_TARGETS = {
    "SARS-CoV-2": "SC2_N_gc_g_dry_weight",
    "Influenza A": "Influenza_A_gc_g_dry_weight",
    "Influenza B": "Influenza_B_gc_g_dry_weight",
    "RSV": "RSV_gc_g_dry_weight",
    "HMPV": "HMPV_4_gc_g_dry_weight",
    "Norovirus GII": "Noro_G2_gc_g_dry_weight",
    "Rotavirus": "Rotavirus_gc_g_dry_weight",
    "Enterovirus D68": "EVD68_gc_g_dry_weight",
}


def load_wwscan_pcr():
    """Load WastewaterSCAN PCR data from raw CSV, matched to CASPER sites.

    Loads the raw WastewaterSCAN scientific data release CSV and matches
    plant names to CASPER sites. Computes PMMoV normalization on the fly.

    Returns DataFrame with columns:
        site_name, date, pathogen, concentration, concentration_pmmov_norm
    """
    if "_wwscan_pcr" in _cache:
        return _cache["_wwscan_pcr"].copy()

    wwscan_csv = _DATA_DIR / "wwscan" / "WWSCAN_AllPlants_SDR_2025.csv"
    if not wwscan_csv.exists():
        raise FileNotFoundError(f"WastewaterSCAN data not found: {wwscan_csv}")

    raw = pd.read_csv(wwscan_csv)
    raw["date"] = pd.to_datetime(
        raw[["Year", "Month", "Day"]].rename(
            columns={"Year": "year", "Month": "month", "Day": "day"}))

    # Build wwscan plant name -> list of CASPER site_names
    from collections import defaultdict
    wwscan_to_casper = defaultdict(list)
    for _, (wwscan_names, casper_name) in WWSCAN_SITE_MATCHES.items():
        if isinstance(wwscan_names, str):
            wwscan_names = [wwscan_names]
        for wn in wwscan_names:
            if casper_name not in wwscan_to_casper[wn]:
                wwscan_to_casper[wn].append(casper_name)

    pmmov_col = "PMMoV_gc_g_dry_weight"
    all_rows = []

    for wwscan_plant, casper_sites in wwscan_to_casper.items():
        plant_data = raw[raw["Site_Name"] == wwscan_plant]
        if plant_data.empty:
            continue

        pmmov_vals = plant_data[pmmov_col].replace(0, np.nan) if pmmov_col in plant_data.columns else pd.Series(np.nan)

        for pathogen_label, conc_col in WWSCAN_PATHOGEN_TARGETS.items():
            if conc_col not in plant_data.columns:
                continue
            for idx, (_, row) in enumerate(plant_data.iterrows()):
                conc = row.get(conc_col, np.nan)
                pmmov = pmmov_vals.iloc[idx] if idx < len(pmmov_vals) else np.nan
                pmmov_norm = conc / pmmov if pd.notna(conc) and pd.notna(pmmov) and pmmov > 0 else np.nan
                for casper_site in casper_sites:
                    all_rows.append({
                        "site_name": casper_site,
                        "date": row["date"],
                        "pathogen": pathogen_label,
                        "concentration": conc,
                        "concentration_pmmov_norm": pmmov_norm,
                    })

    # For multi-plant sites (Boise), average across plants per date
    result = pd.DataFrame(all_rows)
    if not result.empty:
        result = result.groupby(["site_name", "date", "pathogen"]).agg(
            concentration=("concentration", "mean"),
            concentration_pmmov_norm=("concentration_pmmov_norm", "mean"),
        ).reset_index()
        result["date"] = pd.to_datetime(result["date"])
    _cache["_wwscan_pcr"] = result
    return result.copy()


def load_epic_clinical(suppressed_handling="zero"):
    """Load Epic Cosmos state-level encounters from individual files in epic/.

    Diagnosis files: SARS-CoV-2, RSV, HMPV, Norovirus, Rotavirus, Adenovirus,
    and general Influenza (ICD-10 J09-J11, not lab-filtered; paired against
    the MGS Influenza (combined) row and NHSN's A+B-combined influenza count).
    Lab result files: Influenza A (positive only), Influenza B (positive only).
    Censored values (<10 encounters, reported as NaN by Cosmos) are handled
    per ``suppressed_handling``:

      * ``"zero"`` (default, manuscript Methods) — censored cells imputed
        to 0; they enter MMWR aggregation as informative low-incidence
        observations.
      * ``"drop"`` — censored cells left as NaN and excluded from MMWR
        aggregation (smoothed series only sees uncensored weeks).

    Returns DataFrame with columns:
        state, date, pathogen, encounters
    """
    epic_dir = _DATA_DIR / "epic"

    # Diagnosis-based pathogens: (filename, output pathogen label)
    DIAG_FILES = [
        ("epic_diag_covid_19_state_week.tsv", "SARS-CoV-2"),
        ("epic_diag_rsv_state_week.tsv", "RSV"),
        ("epic_diag_hmpv_state_week.tsv", "HMPV"),
        ("epic_diag_norovirus_state_week.tsv", "Norovirus"),
        ("epic_diag_rotavirus_state_week.tsv", "Rotavirus"),
        ("epic_diag_adenovirus_state_week.tsv", "Adenovirus"),
        ("epic_diag_influenza_state_week.tsv", "Influenza (combined)"),
    ]

    # Lab result pathogens (filter to Positive): (filename, output label)
    LAB_FILES = [
        ("epic_lab_influenza_a_state_week.tsv", "Influenza A"),
        ("epic_lab_influenza_b_state_week.tsv", "Influenza B"),
    ]

    parts = []
    for filename, label in DIAG_FILES:
        path = epic_dir / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        df["pathogen"] = label
        parts.append(df[["date", "state", "pathogen", "encounters"]])

    for filename, label in LAB_FILES:
        path = epic_dir / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        df = df[df["result"] == "Positive"]
        df["pathogen"] = label
        parts.append(df[["date", "state", "pathogen", "encounters"]])

    result = pd.concat(parts, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    if suppressed_handling == "zero":
        result["encounters"] = result["encounters"].fillna(0)
    elif suppressed_handling == "drop":
        result = result.dropna(subset=["encounters"])
    else:
        raise ValueError(
            f"suppressed_handling must be 'zero' or 'drop', "
            f"got {suppressed_handling!r}")
    return result


def load_nhsn_clinical():
    """Load nhsn_clinical.tsv: state-level NHSN hospital admissions.

    Returns DataFrame with columns:
        state, date, pathogen, admissions
    """
    return _load_tsv("nhsn_clinical.tsv")


def load_virus_host_summary():
    """Load virus_host_summary.tsv: per-sample virus reads by host category.

    Returns DataFrame with columns:
        sample_id, site_name, date, n_reads_virus_total,
        n_reads_vertebrate, n_reads_invertebrate, n_reads_plant,
        n_reads_bacteria_phage, n_reads_archaea, n_reads_other_eukaryote,
        n_reads_unknown
    """
    return _load_tsv("virus_host_summary.tsv")


def load_clinical_data(source="epic"):
    """Load clinical data by source.

    Args:
        source: 'epic' or 'nhsn'

    Returns DataFrame.
    """
    if source == "epic":
        return load_epic_clinical()
    elif source == "nhsn":
        return load_nhsn_clinical()
    else:
        raise ValueError(f"Unknown clinical source: {source}")


# =============================================================================
# Site matching helpers
# =============================================================================

def get_site_state(site_name):
    """Extract state from site metadata for a given site_name."""
    meta = load_site_metadata()
    row = meta[meta["site_name"] == site_name]
    if row.empty:
        # Fallback: parse from site_name (e.g., "Columbia WWTP, MO" -> state abbrev)
        return None
    return row["state"].iloc[0]


def get_sites_by_state():
    """Return dict: state -> list of site_names."""
    meta = load_site_metadata()
    return meta.groupby("state")["site_name"].apply(list).to_dict()


def get_nwss_sites():
    """Return set of site_names that have NWSS PCR data."""
    df = load_nwss_pcr()
    return set(df["site_name"].unique())


def get_wwscan_sites():
    """Return set of site_names that have WastewaterSCAN data."""
    df = load_wwscan_pcr()
    return set(df["site_name"].unique())


