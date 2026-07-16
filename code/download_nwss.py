#!/usr/bin/env python
"""
Download CDC NWSS wastewater PCR data for matched CASPER sewersheds.

Downloads SARS-CoV-2, Influenza A, and RSV data from the NWSS API,
filtered to the specific sewershed IDs matched to CASPER sites.

Output: data/nwss/ directory with one CSV per pathogen-state combination.

Usage:
    python code/download_nwss.py
    python code/download_nwss.py --pathogen sars_cov_2
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

_CODE_DIR = Path(__file__).resolve().parent
_DATA_DIR = _CODE_DIR.parent / "data"
_NWSS_DIR = _DATA_DIR / "nwss"

# CDC NWSS Socrata API endpoints
ENDPOINTS = {
    "sars_cov_2": {
        "url": "https://data.cdc.gov/resource/j9g8-acpt.json",
        "name": "SARS-CoV-2",
    },
    "influenza_a": {
        "url": "https://data.cdc.gov/resource/ymmh-divb.json",
        "name": "Influenza A",
    },
    "rsv": {
        "url": "https://data.cdc.gov/resource/45cq-cw4i.json",
        "name": "RSV",
    },
}

# Matched CASPER sewershed IDs (from site matching)
# site_name -> list of NWSS sewershed IDs
SEWERSHED_MATCHES = {
    "Boise RWF, ID": [372],
    "Boston DITP North, MA": [742],
    "Boston DITP South, MA": [742],
    "Chicago (CHI-A), IL": [419],
    "Chicago (CHI-B), IL": [413],
    "Chicago (CHI-D1), IL": [423],
    "Chicago (CHI-D2), IL": [429],
    "Columbia WWTP, MO": [1045],
    "Kansas City Westside WWTP, MO": [1075],
    "Monett WWTP, MO": [1041],
    "Miami-Dade CDWWTP, FL": [310],  # Central District; 309=North District (WW-SCAN), 308=South District
    "Ontario, CA": [143],
    "Ottumwa WPCF, IA": [541],
    "Palo Alto RWQCP, CA": [175],
    "Riverside WQCP, CA": [138],
    "Sacramento, CA": [140],
    "Southern California, CA": [],  # no match
    "Central Oklahoma (OK-A), OK": [1704],
    "Central Oklahoma (OK-B), OK": [1706],
    "Kansas City Blue River WWTP, MO": [1074],
    "Milan WWTF, MO": [],  # no match
    "Bissell Point WWTP, MO": [1139],
    "Coldwater Creek WWTP, MO": [1123],
    "Lemay WWTP, MO": [1126],
    "Missouri River WWTP, MO": [1128],
}

ALL_SEWERSHED_IDS = sorted({
    sid for ids in SEWERSHED_MATCHES.values() for sid in ids
})


def download_pathogen(pathogen_key, output_dir=None, rate_limit=0.2):
    """Download NWSS data for one pathogen, filtered to matched sewersheds."""
    if output_dir is None:
        output_dir = _NWSS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    endpoint = ENDPOINTS[pathogen_key]
    url = endpoint["url"]
    name = endpoint["name"]

    print(f"Downloading {name} from NWSS...")

    all_records = []
    for sewershed_id in ALL_SEWERSHED_IDS:
        offset = 0
        limit = 50000
        while True:
            params = {
                "$where": f"site='{sewershed_id}'",
                "$limit": limit,
                "$offset": offset,
                "$order": "sample_collect_date",
            }
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            records = resp.json()
            if not records:
                break
            all_records.extend(records)
            if len(records) < limit:
                break
            offset += limit
            time.sleep(rate_limit)

        time.sleep(rate_limit)

    if not all_records:
        print(f"  No data found for {name}")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    print(f"  Downloaded {len(df)} records for {len(df['site'].unique())} sewersheds")

    # Save
    out_path = output_dir / f"nwss_{pathogen_key}.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")
    return df


def download_all(rate_limit=0.2):
    """Download all pathogens."""
    for key in ENDPOINTS:
        download_pathogen(key, rate_limit=rate_limit)


def get_sewershed_site_map():
    """Return dict: sewershed_id -> site_name."""
    result = {}
    for site, ids in SEWERSHED_MATCHES.items():
        for sid in ids:
            result[sid] = site
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NWSS data for matched sewersheds")
    parser.add_argument("--pathogen", choices=list(ENDPOINTS.keys()), default=None)
    parser.add_argument("--rate-limit", type=float, default=0.2)
    args = parser.parse_args()

    if args.pathogen:
        download_pathogen(args.pathogen, rate_limit=args.rate_limit)
    else:
        download_all(rate_limit=args.rate_limit)
    print("Done.")
