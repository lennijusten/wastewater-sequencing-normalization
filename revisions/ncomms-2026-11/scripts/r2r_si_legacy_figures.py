#!/usr/bin/env python
"""Re-render the original SI figures that changed in the revision.

Runs the plotting code in code/ unchanged, with two adjustments applied here:
rotavirus against Epic Cosmos is excluded (as in r2r_engine.EXCLUDE_DEFAULT),
and source labels follow the revised main text (WW-PCR, Epic Cosmos, NHSN).
Writes to revisions/ncomms-2026-11/figures/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
OUT = ROOT / "revisions" / "ncomms-2026-11" / "figures"

import plot_config
plot_config.SOURCE_LABELS.update({"pcr": "WW-PCR", "nhsn": "NHSN"})
plot_config.SOURCE_COLORS.update({"WW-PCR": "#1b9e77", "NHSN": "#e7298a"})

import compute_correlations as cc
import data_loaders

_load_corr = cc.load_correlations
_load_epic = data_loaders.load_epic_clinical


def drop_rota(df, src_col="source", src_val="epic"):
    if src_col in df.columns:
        return df[~((df["pathogen"] == "Rotavirus") & (df[src_col] == src_val))].copy()
    return df[df["pathogen"] != "Rotavirus"].copy()


def load_correlations(*a, **k):
    return drop_rota(_load_corr(*a, **k))


def load_epic_clinical(*a, **k):
    d = _load_epic(*a, **k)
    return d[d["pathogen"] != "Rotavirus"].copy()


cc.load_correlations = load_correlations
which = set(sys.argv[1:]) or {"forest", "agreement", "sensitivity", "suppression", "pcrnorm", "signals"}

if "forest" in which:
    import plot_site_forest as m
    m.load_correlations = load_correlations
    ren = {"Wastewater PCR": "WW-PCR", "NHSN HRD": "NHSN"}
    _orig = m._load_all_delta_r
    def _renamed():
        d = _orig(); d["source"] = d["source"].replace(ren); return d
    m._load_all_delta_r = _renamed
    m.SOURCE_ORDER = ["WW-PCR", "Epic Cosmos", "NHSN"]
    m.SOURCE_COLORS = {"WW-PCR": "#1b9e77", "Epic Cosmos": "#d95f02", "NHSN": "#e7298a"}
    m.plot_site_forest(save_path=str(OUT / "si_site_forest_revised.png"))

if "agreement" in which:
    import plot_si_source_agreement as m
    m.load_epic_clinical = load_epic_clinical
    m.plot_source_agreement(save_path=str(OUT / "si_source_agreement_revised.png"))

if "sensitivity" in which:
    import plot_si_sensitivity as m
    m.load_correlations = load_correlations
    m.SOURCE_ORDER = [(k, {"NHSN HRD": "NHSN"}.get(v, v)) for k, v in m.SOURCE_ORDER]
    m.PATHOGEN_DISPLAY["Influenza (combined)"] = "Influenza A and B"
    for name in ("_sweep_smoothing",):
        f = getattr(m, name)
        setattr(m, name, (lambda f: lambda *a, **k: drop_rota(f(*a, **k)))(f))
    _ps = m._plot_sweep
    def _plot_sweep(ax, long_df, source_key, sweep_values, xlabel, ylabel, title):
        src = ylabel.split("\n")[0] if ylabel else ""
        _ps(ax, long_df, source_key, sweep_values, xlabel,
            r"Median $\Delta R$" if ylabel else "", "")
        if src:
            ax.set_title(src, fontsize=m._F_LABEL, fontweight="bold", loc="left", pad=12)
    m._plot_sweep = _plot_sweep
    m.plot(save_path=str(OUT / "si_sensitivity_revised.png"))

if "suppression" in which:
    import plot_si_suppression_sensitivity as m
    _lt = m._load_per_site_table
    m._load_per_site_table = lambda *a, **k: _lt(*a, **k).query("pathogen != 'Rotavirus'")
    _pp = m._plot_panel
    def _plot_panel(ax, sub, title, *a, **k):
        key = {v: kk for kk, v in m.NORM_KEY.items()}[title]
        return _pp(ax, sub, plot_config.NORM_LABELS[key], *a, **k)
    m._plot_panel = _plot_panel
    m.plot(save_path=str(OUT / "si_suppression_sensitivity_revised.png"))

if "pcrnorm" in which:
    import plot_si_pcr_normalization_comparison as m
    m.EPIC_PATHOGENS = [p for p in m.EPIC_PATHOGENS if p != "Rotavirus"]
    m.plot_pcr_normalization_comparison(
        save_path=str(OUT / "si_pcr_normalization_comparison_revised.png"))

if "signals" in which:
    import plot_si_comparison_signal_abundance as m
    m.ROW_LABELS = ["WW-PCR concentration\n(per site)",
                    "Epic Cosmos encounters\n(per state)",
                    "NHSN admissions\n(per state)"]
    m.plot_si_comparison_signal_abundance(
        save_path=str(OUT / "si_comparison_signal_abundance_revised.png"))
