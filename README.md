# Establishing wastewater metagenomics as a quantitative pathogen monitoring tool with normalization

Data and code to reproduce the analyses and figures in:

> Justen LJ, Zulli A, Kantor RS, Linfield RY, Moskatel LS, Cunningham-Bryant D,  
> Kaufman J, Johnson MC, McLaren MR, Sabeti P. *Establishing wastewater*  
> *metagenomics as a quantitative pathogen monitoring tool with normalization.*  
> medRxiv 2026.07.14.26356442; doi: [10.64898/2026.07.14.26356442](https://www.medrxiv.org/content/10.64898/2026.07.14.26356442).

## Reproducing the analysis

Install dependencies:

```bash
pip install -r requirements.txt
```

Render every main-text and supplementary figure with [Quarto](https://quarto.org):

```bash
cd code
quarto render index.qmd
```

Individual figure scripts can also be run directly, e.g.:

```bash
python code/plot_marker_overview.py
python code/plot_baseline_and_delta_r.py
```

The per-site correlation and summary-statistic tables in `tables/` are pre-computed and committed. Regenerating them requires Epic Cosmos data (see "Restricted data"):

```bash
python code/compute_correlations.py      # writes tables/normalization_correlations.tsv
python code/compute_summary_stats.py     # writes tables/normalization_summary_stats.tsv
```

### Restricted data

Clinical encounter data from the Epic Cosmos research platform are subject to Epic Systems' data use terms and are not redistributed in this repository. While much of the analysis remains reproducible without them (e.g., correlation statistics computed against Cosmos data are included in `tables/`), the following scripts load Cosmos data at runtime and therefore cannot be run:

- `compute_correlations.py`
- `plot_normalization_motivation.py`
- `plot_normalization_summary.py` ,
- `plot_si_pcr_normalization_comparison.py`
- `plot_si_source_agreement.py`
- `plot_si_comparison_signal_abundance.py`
- Cosmos sections of `print_manuscript_stats.py`. 

## Data sources

- Wastewater sequencing data from the [CASPER](https://securebio.org/casper/) consortium ([Justen et al., 2026](https://doi.org/10.64898/2026.03.05.26345726); NCBI BioProject [PRJNA1247874](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1247874)).
- Wastewater PCR data from the National Wastewater Surveillance System (NWSS)for [SARS-CoV-2](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-SARS-CoV-2/j9g8-acpt/about_data), [influenza A](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-Influenza-A/ymmh-divb), and [RSV](https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-RSV/45cq-cw4i).
- Wastewater PCR data from WastewaterSCAN ([Boehm et al., 2026](https://doi.org/10.1016/j.dib.2026.112503)) shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([terms](https://data.wastewaterscan.org/about)).
- Hospital admission data from the CDC’s National Health Safety Network (NHSN) [Hospital Respiratory Data](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy/about_data) (HRD).
- Clinical encounters from [Epic Cosmos](https://cosmos.epic.com/); not redistributed (see above).

## Citation

If you use this code or data, please cite the manuscript above and the CASPER
dataset paper ([Justen et al., 2026](https://doi.org/10.64898/2026.03.05.26345726)).