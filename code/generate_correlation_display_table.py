#!/usr/bin/env python
"""
Generate formatted wide correlation table for the manuscript.

For each pathogen, produces a table with:
  - Rows: sites (ordered by region/state/name)
  - Column groups: Wastewater PCR, Epic Cosmos clinical, NHSN HRD
  - Within each group: RA, rRNA, PMMoV, ToBRFV, Tobamovirus R values
  - Best R per source group bolded in markdown output
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plot_config import get_sorted_sites
from compute_correlations import load_correlations

DATA_DIR = Path(__file__).parent.parent / "data"

PATHOGENS = ["SARS-CoV-2", "Influenza A", "Influenza B", "RSV", "HMPV",
             "Norovirus", "Rotavirus", "Enterovirus D68"]
NORM_ORDER = ["ra", "rrna", "pmmov", "tobrfv", "tobamovirus"]
NORM_LABELS = {
    "ra": "$A_{total}$",
    "rrna": "$A_{non\\text{-}rRNA}$",
    "pmmov": "$A_{PMMoV}$",
    "tobrfv": "$A_{ToBRFV}$",
    "tobamovirus": "$A_{Tobamovirus}$",
}
SOURCES = [
    ("pcr", "Wastewater PCR"),
    ("epic", "Epic Cosmos clinical data"),
    ("nhsn", "NHSN HRD clinical data"),
]


def generate_display_table():
    long_df = load_correlations()
    # Map source keys
    source_map = {"pcr": "pcr", "epic": "epic", "nhsn": "nhsn"}
    long_df["source"] = long_df["source"].map(source_map)

    ordered_sites = get_sorted_sites(long_df["site_name"].unique())

    tables = {}
    for pathogen in PATHOGENS:
        pdf = long_df[long_df["pathogen"] == pathogen]
        rows = []
        for site_name in ordered_sites:
            site_data = pdf[pdf["site_name"] == site_name]
            if site_data.empty:
                continue

            row = {"Site": site_name}

            raw_vals = {}
            for source_key, source_label in SOURCES:
                source_data = site_data[site_data["source"] == source_key]
                raw_vals[source_label] = {}
                for norm in NORM_ORDER:
                    col_name = f"{source_label}|{NORM_LABELS[norm]}"
                    match = source_data[source_data["mgs_normalization"] == norm]
                    if not match.empty and pd.notna(match["spearman_r"].iloc[0]):
                        raw_vals[source_label][norm] = match["spearman_r"].iloc[0]
                        row[col_name] = match["spearman_r"].iloc[0]
                    else:
                        row[col_name] = np.nan

            # Bold best per source
            for _, source_label in SOURCES:
                vals = raw_vals.get(source_label, {})
                if not vals:
                    continue
                best_r = max(vals.values())
                for norm in NORM_ORDER:
                    col_name = f"{source_label}|{NORM_LABELS[norm]}"
                    v = row.get(col_name)
                    if pd.notna(v):
                        formatted = f"{v:.2f}"
                        if v == best_r:
                            formatted = f"**{formatted}**"
                        row[col_name] = formatted
                    else:
                        row[col_name] = ""

            rows.append(row)

        table = pd.DataFrame(rows)
        new_cols = [("", "Site")]
        for _, source_label in SOURCES:
            for norm in NORM_ORDER:
                new_cols.append((source_label, NORM_LABELS[norm]))
        table.columns = pd.MultiIndex.from_tuples(new_cols)
        tables[pathogen] = table

    return tables


def to_markdown(tables):
    parts = []
    for pathogen, table in tables.items():
        parts.append(f"### {pathogen}\n")
        flat = table.copy()
        flat.columns = [f"{a} {b}".strip() if a else b for a, b in flat.columns]
        parts.append(flat.to_markdown(index=False))
        parts.append("")
    return "\n".join(parts)


def run():
    tables = generate_display_table()
    md = to_markdown(tables)
    return {"tables": tables, "markdown": md}


if __name__ == "__main__":
    result = run()
    print("\n" + result["markdown"])
