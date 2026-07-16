#!/usr/bin/env python
"""
SI Table: Per-pathogen pairing between WW-MGS taxonomy and each external
comparison source (WastewaterSCAN, NWSS, Epic Cosmos, NHSN HRD).

Each non-pathogen column is a pairing: the WW-MGS taxid on the left, the
external source's target / series on the right. For norovirus, WW-PCR
uses the GII-specific taxid (122929) while Epic uses the parent species
taxid (11983); this is reflected in the cell contents.

Data sources for the matching:

* WW-MGS taxids: ``data_loaders.PATHOGEN_CONFIG``
* WWSCAN assay target genes: Boehm et al., *Data in Brief* 65, 112503
  (2026) Table 2 for assays added 2024-12-02 onward; Wolfe & Boehm,
  *Scientific Data* (2024; doi:10.1038/s41597-024-03969-8) Table 2 for
  the earlier assay set.
* NWSS assay targets: verified against the ``pcr_gene_target_agg`` column
  in the raw NWSS pulls under ``data/nwss/`` (SARS-CoV-2: N/N1/N1+N2;
  influenza A: InfA1 / InfA1+InfA2 matrix-gene primers; RSV: pan-RSV).
* Epic Cosmos ICD-10 / lab test targets: Cosmos extraction per
  Linfield & Moskatel (2026 export).
* NHSN HRD series: ``data/nhsn_clinical.tsv``.

Writes: ``tables/si_pathogen_matching.tsv``
Displays: markdown table (for the Quarto notebook block).
"""

from pathlib import Path
import sys

import pandas as pd
from IPython.display import display, Markdown

sys.path.insert(0, str(Path(__file__).parent))
from data_loaders import PATHOGEN_CONFIG

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OUT = _REPO_ROOT / "tables" / "si_pathogen_matching.tsv"

# WastewaterSCAN assay target genes. Short-form for compact manuscript
# formatting. Sources: Wolfe & Boehm 2024 Table 2 + Boehm et al. 2026 Table 2.
WWSCAN_TARGET = {
    "sars-cov-2":      "N gene",
    "influenza_a":     "M gene",
    "influenza_b":     "L gene",
    "rsv":             "N gene",
    "hmpv":            "L gene",
    "norovirus_gii":   "ORF1–2 junction",
    "rotavirus":       "NSP3",
    "enterovirus_d68": "VP1",
}

# NWSS assay targets. Aggregated from ``pcr_gene_target_agg`` in the raw
# NWSS downloads: labs use varying primer sets, so targets below reflect
# the dominant assay families.
NWSS_TARGET = {
    "sars-cov-2":  "N gene (N, N1, or N1+N2)",
    "influenza_a": "M gene (InfA1, InfA1+InfA2)",
    "rsv":         "pan-RSV (A+B combined)",
}

EPIC_TARGET = {
    "sars-cov-2":          "ICD U07",
    "influenza_a":         "Lab-confirmed Flu A",
    "influenza_b":         "Lab-confirmed Flu B",
    "influenza_combined":  "ICD J09–J11",
    "rsv":                 "ICD B97.4, J12.1, J20.5, J21.0",
    "hmpv":                "ICD B97.81, J12.3, J21.1",
    "norovirus":           "ICD A08.11",
    "rotavirus":           "ICD A08.0",
    "enterovirus_d68":     None,
}

NHSN_TARGET = {
    "sars-cov-2":          "COVID-19 admissions",
    "influenza_combined":  "Flu admissions (A+B)",
    "rsv":                 "RSV admissions",
}

# (display label, wwscan_key, nwss_key, epic_key, nhsn_key)
ROWS = [
    ("SARS-CoV-2",           "sars-cov-2",         "sars-cov-2",  "sars-cov-2",         "sars-cov-2"),
    ("Influenza A",          "influenza_a",        "influenza_a", "influenza_a",        None),
    ("Influenza B",          "influenza_b",         None,          "influenza_b",        None),
    ("Influenza (combined)",  None,                  None,          "influenza_combined", "influenza_combined"),
    ("RSV",                  "rsv",                 "rsv",         "rsv",                 "rsv"),
    ("HMPV",                 "hmpv",                 None,          "hmpv",                 None),
    ("Norovirus",            "norovirus_gii",        None,          "norovirus",            None),
    ("Rotavirus",            "rotavirus",            None,          "rotavirus",            None),
    ("Enterovirus D68",      "enterovirus_d68",      None,          None,                   None),
]


def _taxids(cfg_key):
    cfg = PATHOGEN_CONFIG[cfg_key]
    if len(cfg["taxids"]) == 1:
        return str(cfg["taxids"][0])
    return " + ".join(str(t) for t in cfg["taxids"])


def _pair(cfg_key, target):
    if cfg_key is None or target is None:
        return "—"
    return f"{_taxids(cfg_key)} ↔ {target}"


def build_table():
    rows = []
    for label, wws_key, nwss_key, epic_key, nhsn_key in ROWS:
        rows.append({
            "Pathogen":                        label,
            "WW-MGS taxid(s) <> WWSCAN":       _pair(wws_key,  WWSCAN_TARGET.get(wws_key)),
            "WW-MGS taxid(s) <> NWSS":         _pair(nwss_key, NWSS_TARGET.get(nwss_key)),
            "WW-MGS taxid(s) <> Epic Cosmos":  _pair(epic_key, EPIC_TARGET.get(epic_key)),
            "WW-MGS taxid(s) <> NHSN HRD":     _pair(nhsn_key, NHSN_TARGET.get(nhsn_key)),
        })
    return pd.DataFrame(rows)


def save_table(df):
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUT, sep="\t", index=False)


def _df_to_markdown(df):
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(":--" for _ in headers) + " |"]
    for _, row in df.iterrows():
        cells = [str(row[h]).replace("|", "\\|") for h in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run():
    df = build_table()
    save_table(df)
    display(Markdown(_df_to_markdown(df)))
    # Intentionally return None so Quarto / Jupyter does not auto-render
    # the DataFrame as a second HTML table beneath the markdown render.


if __name__ == "__main__":
    df = build_table()
    save_table(df)
    print(_df_to_markdown(df))
    print(f"\nWrote {len(df)} rows to {_OUT}")
