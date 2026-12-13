# Establishing wastewater metagenomics as a quantitative pathogen trend monitoring tool

Data and code to reproduce the analyses and figures in the manuscript of that title. An earlier version is available as a preprint, which is the citable reference for now:

> Justen LJ, Zulli A, Kantor RS, Linfield RY, Moskatel LS, Cunningham-Bryant D,  
> Kaufman J, Johnson MC, McLaren MR, Sabeti P. *Establishing wastewater*  
> *metagenomics as a quantitative pathogen monitoring tool with normalization.*  
> medRxiv 2026.07.14.26356442; doi: [10.64898/2026.07.14.26356442](https://www.medrxiv.org/content/10.64898/2026.07.14.26356442).

## Repository layout

- `data/`: wastewater sequencing counts, site and sample metadata, and the public comparison data (WW-PCR and NHSN).
- `code/`: the core pipeline (data loading, normalization, smoothing, correlations, and summary statistics) and the scripts for the figures and tables that come straight from it.
- `tables/` and `figures/`: outputs of `code/`.
- `revisions/ncomms-2026-11/`: analyses, tables, and figures added in the revised manuscript, including the final Figures 1 to 4. Its [README](revisions/ncomms-2026-11/README.md) maps every figure and table of the revised paper to the script and file that produce it.

## Reproducing the analysis

Install dependencies:

```bash
pip install -r requirements.txt
```

The per-site correlation and summary-statistic tables in `tables/` are pre-computed and committed. Regenerating them requires Epic Cosmos data (see "Restricted data"):

```bash
python code/compute_correlations.py      # writes tables/normalization_correlations.tsv
python code/compute_summary_stats.py     # writes tables/normalization_summary_stats.tsv
```

Figure and table scripts can be run directly from the repository root, for example:

```bash
python code/plot_si_marker_panel.py
python revisions/ncomms-2026-11/scripts/r2r_fig2_v2.py --final
python revisions/ncomms-2026-11/scripts/r2r_fig3_v2.py --dr-text
```

`code/index.qmd` renders the figures and tables produced by `code/` in one [Quarto](https://quarto.org) document (`cd code && quarto render index.qmd`). It needs Epic Cosmos data and does not cover the scripts in `revisions/ncomms-2026-11/`.

### Restricted data

Clinical encounter data from the Epic Cosmos research platform are subject to Epic Systems' data use terms and are not redistributed in this repository. Statistics computed against Cosmos data (correlations, ΔR, and their summaries) are included in `tables/` and `revisions/ncomms-2026-11/tables/`, so much of the analysis remains reproducible. The following scripts load Cosmos data at runtime and cannot be run without it:

- `code/compute_correlations.py`
- `code/plot_normalization_motivation.py`
- `code/plot_normalization_summary.py`
- `code/plot_si_pcr_normalization_comparison.py`
- `code/plot_si_source_agreement.py`
- `code/plot_si_comparison_signal_abundance.py`
- `code/plot_si_suppression_sensitivity.py`
- `code/sensitivity_smoothing_window.py` and `code/sensitivity_suppressed_values.py`
- Cosmos sections of `code/print_manuscript_stats.py`
- In `revisions/ncomms-2026-11/scripts/`: `r2r_engine.py` and everything that imports it (`r2r_analyses.py`, `r2r_dedup.py`, and `r2r_fig4_revised.py`), `r2r_fig1_v2.py`, and the `agreement`, `suppression`, `pcrnorm`, and `signals` figures of `r2r_si_legacy_figures.py`

Scripts that expect Cosmos data look for it in `data/epic/`.

## Data sources

- Wastewater sequencing data from the [CASPER](https://securebio.org/casper/) consortium ([Justen et al., 2026](https://doi.org/10.64898/2026.03.05.26345726); NCBI BioProject [PRJNA1247874](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1247874)).
- Wastewater PCR data from the National Wastewater Surveillance System (NWSS)for [SARS-CoV-2](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-SARS-CoV-2/j9g8-acpt/about_data), [influenza A](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-Influenza-A/ymmh-divb), and [RSV](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-RSV/45cq-cw4i).
- Wastewater PCR data from WastewaterSCAN ([Boehm et al., 2026](https://doi.org/10.1016/j.dib.2026.112503)) shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([terms](https://data.wastewaterscan.org/about)).
- Hospital admission data from the CDC’s National Health Safety Network (NHSN) [Hospital Respiratory Data](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy/about_data) (HRD).
- Clinical encounters from [Epic Cosmos](https://cosmos.epic.com/); not redistributed (see above).

## Citation

If you use this code or data, please cite the manuscript above and the CASPER
dataset paper ([Justen et al., 2026](https://doi.org/10.64898/2026.03.05.26345726)).