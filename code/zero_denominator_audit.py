"""Audit per-normalization zero-denominator drop counts.

For each ra_* column in :mod:`normalize`, counts how many samples have a
denominator that is zero, missing, or otherwise non-finite. Such samples
yield NaN in the corresponding ra_* column (see ``_safe_divide``) and are
therefore excluded from the smoothed correlation pipeline.

The denominator series are per-sample (taxid-invariant), so the drop
counts are sample-level, not (sample × taxid)-level.

Writes ``tables/zero_denominator_drops.tsv`` and prints a one-row summary
per normalization.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loaders import _DATA_DIR
from normalize import compute_scale

_OUT = Path(__file__).resolve().parent.parent / "tables" / "zero_denominator_drops.tsv"


def _is_invalid(s: pd.Series) -> pd.Series:
    """Boolean mask for denominators that produce NaN under _safe_divide."""
    return ~(np.isfinite(s) & (s > 0))


def audit():
    ks = pd.read_csv(_DATA_DIR / "kraken_summary.tsv", sep="\t")
    sm = pd.read_csv(_DATA_DIR / "sample_metadata.tsv", sep="\t")
    site_map = dict(zip(sm["sample_id"], sm["site_name"]))

    # Structural drops: samples where total_read_pairs or n_reads_profiled
    # are missing / non-positive. These yield NaN for every ra_* column and
    # so are excluded from the entire analysis, not differentially across
    # normalizations.
    total = ks["total_read_pairs"].astype(float)
    profiled = ks["n_reads_profiled"].astype(float)
    structural_bad = _is_invalid(total) | _is_invalid(profiled)
    structural_ids = ks.loc[structural_bad, "sample_id"].tolist()
    structural_sites = sorted({site_map.get(s, "?") for s in structural_ids})

    # Restrict the per-norm audit to samples with valid sequencing depth, so
    # the per-norm drop counts reflect differential bias between methods
    # rather than the same shared structural failures.
    ks_good = ks[~structural_bad].copy()
    scale = compute_scale(ks_good)
    total_g = ks_good["total_read_pairs"].astype(float)
    rrna_f = ks_good["rrna_fraction"].astype(float)

    denoms = {
        "ra_total":        total_g,
        "ra_nonrrna":      total_g * (1.0 - rrna_f),
        "ra_pmmov":        ks_good["pmmov_counts"].astype(float) * scale,
        "ra_tobrfv":       ks_good["tobrfv_counts"].astype(float) * scale,
        "ra_tobamovirus":  ks_good["tobamovirus_counts"].astype(float) * scale,
        "ra_human":        ks_good["human_nonrrna_counts"].astype(float) * scale,
        "ra_crassvirales": ks_good["crassvirales_counts"].astype(float) * scale,
        "ra_sabc":         (ks_good["f_prausnitzii_nonrrna_counts"].astype(float)
                            + ks_good["r_intestinalis_nonrrna_counts"].astype(float)
                            + ks_good["p_dorei_nonrrna_counts"].astype(float)
                            + ks_good["p_vulgatus_nonrrna_counts"].astype(float)) * scale,
    }

    rows = []
    for norm, d in denoms.items():
        bad = _is_invalid(d)
        affected = ks_good.loc[bad, "sample_id"].tolist()
        sites = sorted({site_map.get(s, "?") for s in affected})
        rows.append({
            "normalization": norm,
            "n_samples": len(ks_good),
            "n_dropped_marker": int(bad.sum()),
            "pct_dropped": f"{100 * bad.sum() / len(ks_good):.2f}",
            "sample_ids": ", ".join(affected) if affected else "",
            "sites": ", ".join(sites) if sites else "",
        })

    df = pd.DataFrame(rows)
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUT, sep="\t", index=False)

    print(f"Total samples in kraken_summary: {len(ks)}")
    print(f"Structural drops (all ra_* NaN, applied uniformly): "
          f"{int(structural_bad.sum())}")
    if structural_ids:
        print(f"  -> {', '.join(structural_ids)} ({', '.join(structural_sites)})")
    print(f"Samples retained for per-norm audit: {len(ks_good)}\n")
    print(f"Wrote {len(df)} rows to {_OUT}")
    print(df[["normalization", "n_dropped_marker", "pct_dropped", "sites"]].to_string(index=False))
    return df


if __name__ == "__main__":
    audit()
