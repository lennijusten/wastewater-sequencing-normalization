"""Normalization formulas for WW-MGS pathogen abundance.

This module is the canonical, in-code source for how the eight ra_*
normalized-abundance columns are derived from per-sample read counts.

The source data for the normalization pipeline is:

  * abundance.tsv     — per (sample × pathogen): clade_counts,
                        total_read_pairs
  * kraken_summary.tsv — per sample: total_read_pairs, n_reads_profiled,
                        rrna_fraction, raw subsample counts for the
                        six candidate normalizing markers plus the
                        four strict-anaerobe gut bacteria

Marker counts in kraken_summary.tsv are *subsample-level* (from the
shallow Kraken profiling step). To compare them against the full
library depth used in clade_counts, every marker is first scaled to
full depth by the per-sample factor

    scale = total_read_pairs / n_reads_profiled

then divided into clade_counts. ra_total is the one column that does
not need scaling (it uses total_read_pairs directly), and ra_nonrrna
uses total_read_pairs * (1 - rrna_fraction).

Note on the choice of scale denominator
---------------------------------------
We use `n_reads_profiled` (the size of the random subsample drawn
from the full library), not `n_reads_passed_qc` (the subset of the
subsample that passed QC before Kraken classification). QC is
treated as a uniform thinning, so the same multiplicative loss
applies in the full library and the subsample and cancels out — the
unbiased extrapolation of a marker count from the subsample to the
full library is `marker * total_read_pairs / n_reads_profiled`. The
pass rate is high in most samples (median ~99.5%) but can dip lower
in a small minority, so we pick one convention and apply it
consistently to every ra_* column rather than mixing conventions
across markers.

Conventions
-----------
* clade_counts == 0 with a valid denominator yields ra_* = 0
* denominator <= 0, NaN, or missing yields ra_* = NaN
* The denominator series are per-sample (taxid-invariant). This is
  what lets compute_correlations.py sum ra_* across taxids for the
  combined-influenza row: (clade_A + clade_B) / pmmov_scaled is
  algebraically equivalent to ra_pmmov_A + ra_pmmov_B because the
  denominator is the same for both taxids within a sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# One-line formula strings, keyed by output column. Used by
# downstream tooling (e.g. table generators) that wants to display
# the derivation without re-parsing this module.
NORM_FORMULAS = {
    "ra_total":        "clade_counts / total_read_pairs",
    "ra_nonrrna":      "clade_counts / (total_read_pairs * (1 - rrna_fraction))",
    "ra_pmmov":        "clade_counts / (pmmov_counts * scale)",
    "ra_tobrfv":       "clade_counts / (tobrfv_counts * scale)",
    "ra_tobamovirus":  "clade_counts / (tobamovirus_counts * scale)",
    "ra_human":        "clade_counts / (human_nonrrna_counts * scale)",
    "ra_crassvirales": "clade_counts / (crassvirales_counts * scale)",
    "ra_sabc":         "clade_counts / ((f_prausnitzii + r_intestinalis + "
                       "p_dorei + p_vulgatus) * scale)",
}

# Output column order (matches the historical abundance.tsv layout).
RA_COLUMNS = [
    "ra_total", "ra_nonrrna", "ra_pmmov", "ra_tobrfv", "ra_tobamovirus",
    "ra_human", "ra_crassvirales", "ra_sabc",
]


# =============================================================================
# Helpers
# =============================================================================

def _safe_divide(num: pd.Series, denom: pd.Series) -> pd.Series:
    """Return num/denom with NaN wherever denom is <= 0, NaN, or non-finite.

    Centralizes the division-by-zero policy so each ra_* formula below
    can stay as a single readable line. The semantics match what was
    previously baked into abundance.tsv:

      * clade_counts == 0 and denom > 0  -> 0.0
      * denom == 0 or NaN or negative    -> NaN
      * both NaN                         -> NaN
    """
    num = np.asarray(num, dtype=float)
    denom = np.asarray(denom, dtype=float)
    valid = np.isfinite(denom) & (denom > 0)
    out = np.full_like(num, np.nan, dtype=float)
    # np.divide with where=valid only touches valid positions; the rest stay NaN.
    np.divide(num, denom, out=out, where=valid)
    return pd.Series(out)


def compute_scale(kraken_summary_df: pd.DataFrame) -> pd.Series:
    """Per-sample scale factor: total_read_pairs / n_reads_profiled.

    Public because plot scripts or notebooks may want to introspect
    the scaling step without re-implementing it. Returns a Series
    indexed the same as the input frame, with NaN where
    n_reads_profiled is 0 or missing.
    """
    total = kraken_summary_df["total_read_pairs"].astype(float)
    profiled = kraken_summary_df["n_reads_profiled"].astype(float)
    profiled = profiled.where(profiled > 0)  # avoid div-by-zero
    return total / profiled


# =============================================================================
# Main entry point
# =============================================================================

def apply_normalizations(
    abundance_df: pd.DataFrame,
    kraken_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Append the eight ra_* normalized-abundance columns to abundance_df.

    Parameters
    ----------
    abundance_df
        Long-format frame, one row per (sample_id, taxid). Must contain
        at least: sample_id, taxid, clade_counts, total_read_pairs.
    kraken_summary_df
        Wide-format frame, one row per sample_id. Must contain the
        raw subsample marker counts listed in `_KRAKEN_NEEDED` plus
        total_read_pairs, n_reads_profiled, rrna_fraction.

    Returns
    -------
    pd.DataFrame
        A copy of abundance_df with the eight RA_COLUMNS appended in
        fixed order. Input frames are not mutated.
    """
    # Pull only what we need; keeps the join cheap and the contract explicit.
    k = kraken_summary_df[_KRAKEN_NEEDED].copy()

    df = abundance_df.merge(
        k, on="sample_id", how="left", validate="many_to_one",
        suffixes=("", "_kraken"),
    )

    # The kraken merge brings in its own total_read_pairs. Prefer the
    # abundance side (already verified to be the per-library depth);
    # drop the duplicate so downstream callers see a single column.
    if "total_read_pairs_kraken" in df.columns:
        df = df.drop(columns=["total_read_pairs_kraken"])

    clade = df["clade_counts"].astype(float)
    total = df["total_read_pairs"].astype(float)
    profiled = df["n_reads_profiled"].astype(float).where(lambda s: s > 0)
    scale = total / profiled

    # ----- ra_total — A_total -----
    df["ra_total"] = _safe_divide(clade, total)

    # ----- ra_nonrrna — A_non-rRNA -----
    df["ra_nonrrna"] = _safe_divide(clade, total * (1.0 - df["rrna_fraction"]))

    # ----- ra_pmmov — A_PMMoV -----
    df["ra_pmmov"] = _safe_divide(clade, df["pmmov_counts"] * scale)

    # ----- ra_tobrfv — A_ToBRFV -----
    df["ra_tobrfv"] = _safe_divide(clade, df["tobrfv_counts"] * scale)

    # ----- ra_tobamovirus — A_Tobamovirus -----
    df["ra_tobamovirus"] = _safe_divide(clade, df["tobamovirus_counts"] * scale)

    # ----- ra_human — A_human -----
    df["ra_human"] = _safe_divide(clade, df["human_nonrrna_counts"] * scale)

    # ----- ra_crassvirales — A_Crassvirales -----
    df["ra_crassvirales"] = _safe_divide(clade, df["crassvirales_counts"] * scale)

    # ----- ra_sabc — A_SABC (Strict-Anaerobe Bacterial Composite) -----
    sabc_sub = (df["f_prausnitzii_nonrrna_counts"]
                + df["r_intestinalis_nonrrna_counts"]
                + df["p_dorei_nonrrna_counts"]
                + df["p_vulgatus_nonrrna_counts"])
    df["ra_sabc"] = _safe_divide(clade, sabc_sub * scale)

    # Drop the auxiliary kraken columns we joined in; return only the
    # original abundance columns plus the eight ra_*.
    drop = [c for c in _KRAKEN_NEEDED if c != "sample_id" and c in df.columns
            and c != "total_read_pairs"]
    df = df.drop(columns=drop)

    # Sanity: confirm output column order ends with RA_COLUMNS.
    for c in RA_COLUMNS:
        assert c in df.columns, f"missing output column: {c}"

    return df


# Columns this module needs from kraken_summary.tsv. Kept at module
# scope so a unit test or external caller can introspect the contract.
_KRAKEN_NEEDED = [
    "sample_id",
    "total_read_pairs",
    "n_reads_profiled",
    "rrna_fraction",
    "pmmov_counts",
    "tobrfv_counts",
    "tobamovirus_counts",
    "human_nonrrna_counts",
    "crassvirales_counts",
    "f_prausnitzii_nonrrna_counts",
    "r_intestinalis_nonrrna_counts",
    "p_dorei_nonrrna_counts",
    "p_vulgatus_nonrrna_counts",
]
