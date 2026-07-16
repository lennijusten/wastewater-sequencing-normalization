#!/usr/bin/env python
"""
Download NHSN Hospital Respiratory Data (HRD) from data.cdc.gov.

Fetches weekly state-level hospital admissions for COVID-19, influenza,
and RSV from the CDC's National Healthcare Safety Network dataset
(dataset ID: ua7e-t2fy). Filters to states with CASPER sampling sites
and outputs in the common clinical data format (state, date, pathogen,
admissions).

Source: https://data.cdc.gov/Public-Health-Surveillance/
        Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy
"""

import sys
from pathlib import Path

import pandas as pd

_DATA_DIR = Path(__file__).parent.parent / "data"

NHSN_URL = "https://data.cdc.gov/api/views/ua7e-t2fy/rows.csv?accessType=DOWNLOAD"

# NHSN column names → pathogen labels.
# Note: NHSN's "Total Influenza Admissions" is lab-confirmed influenza with
# Flu A and Flu B merged at the hospital-reporting level (Form 57.101); no
# A/B split is recoverable. We pair it against the MGS "Influenza (combined)"
# pathogen (Flu A + Flu B abundance summed) rather than MGS Flu A alone.
PATHOGEN_COLS = {
    "Total COVID-19 Admissions": "SARS-CoV-2",
    "Total Influenza Admissions": "Influenza (combined)",
    "Total RSV Admissions": "RSV",
}

# States with CASPER sites used in the manuscript
STATE_ABBREV_TO_NAME = {
    "CA": "California",
    "FL": "Florida",
    "ID": "Idaho",
    "IL": "Illinois",
    "IA": "Iowa",
    "MA": "Massachusetts",
    "MO": "Missouri",
    "OK": "Oklahoma",
}


def download_nhsn(save_path=None):
    """Download and process NHSN HRD data.

    Returns DataFrame with columns: state, date, pathogen, admissions
    """
    if save_path is None:
        save_path = _DATA_DIR / "nhsn_clinical.tsv"

    print(f"Downloading NHSN HRD data from data.cdc.gov...")
    df = pd.read_csv(NHSN_URL)
    print(f"  Downloaded {len(df)} rows")

    # Filter to state-level rows (exclude regions, national)
    df = df[df["Geographic aggregation"].isin(STATE_ABBREV_TO_NAME.keys())].copy()
    print(f"  Filtered to {len(df)} rows for {len(STATE_ABBREV_TO_NAME)} states")

    # Parse dates — NHSN uses week-ending date
    df["date"] = pd.to_datetime(df["Week Ending Date"])

    # Convert to long format
    records = []
    for nhsn_col, pathogen_label in PATHOGEN_COLS.items():
        if nhsn_col not in df.columns:
            print(f"  WARNING: column '{nhsn_col}' not found, skipping {pathogen_label}")
            continue
        sub = df[["date", "Geographic aggregation", nhsn_col]].copy()
        sub.columns = ["date", "state_abbrev", "admissions"]
        sub["admissions"] = pd.to_numeric(sub["admissions"], errors="coerce")
        sub["state"] = sub["state_abbrev"].map(STATE_ABBREV_TO_NAME)
        sub["pathogen"] = pathogen_label
        records.append(sub[["state", "date", "pathogen", "admissions"]])

    result = pd.concat(records, ignore_index=True)
    result = result.sort_values(["state", "pathogen", "date"]).reset_index(drop=True)

    # Save
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(save_path, sep="\t", index=False)

    print(f"  Saved {len(result)} rows to {save_path}")
    print(f"  Date range: {result['date'].min().date()} to {result['date'].max().date()}")
    print(f"  States: {sorted(result['state'].unique())}")
    print(f"  Pathogens: {sorted(result['pathogen'].unique())}")

    # Summary
    for pathogen in sorted(result["pathogen"].unique()):
        sub = result[result["pathogen"] == pathogen]
        valid = sub["admissions"].notna().sum()
        print(f"  {pathogen}: {valid}/{len(sub)} non-null weeks")

    return result


if __name__ == "__main__":
    download_nhsn()
