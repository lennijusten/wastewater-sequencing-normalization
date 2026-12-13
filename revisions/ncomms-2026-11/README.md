# Analyses added in the revised manuscript

This folder holds the scripts, tables, and figures added when the manuscript was revised. The scripts build on the core pipeline in `code/` and read the data in `data/`.

- `scripts/`: analysis and figure scripts. Run them from anywhere, for example `python revisions/ncomms-2026-11/scripts/r2r_si_tables.py`.
- `tables/`: outputs of the analysis scripts (`r2r_*.tsv`).
- `figures/`: the final Figures 1 to 4 and the supplementary figures made here.
- `si/si_tables.json`: the supplementary tables as display-ready rows, written by `r2r_si_tables.py`. The captions in the published Supplementary Information supersede the ones in this file.

## Scripts

| Script | What it does | Needs Epic Cosmos data |
|---|---|---|
| `r2r_engine.py` | Reimplements the correlation pipeline of `code/compute_correlations.py` so that variants (smoothing window, week subsets, and read thinning) are fast. Imported by the scripts below. | Yes |
| `r2r_analyses.py` | Runs the added analyses and writes `tables/r2r_*.tsv`. Run all, or name the ones to run (`python r2r_analyses.py smoothing depth`). | Yes |
| `r2r_dedup.py` | Reruns the concordance analysis with deduplicated pathogen read counts. Starts from `tables/r2r_dedup_counts.tsv.gz`. | Yes |
| `r2r_si_tables.py` | Formats the supplementary tables from `tables/r2r_*.tsv`. | No |
| `r2r_fig1_v2.py` | Figure 1. | Yes |
| `r2r_fig2_v2.py` | Figure 2. | No |
| `r2r_fig3_v2.py` | Figure 3 and Supplementary Figure S7. | No |
| `r2r_fig4_revised.py` | Figure 4. | Yes |
| `r2r_si_figures.py` | Supplementary Figures S9, S13, and S18 (`comp_variation`, `depth`, and `within_site`). | No, but see the note on S18 |
| `r2r_si_legacy_figures.py` | Re-renders six supplementary figures from `code/` with rotavirus against Epic Cosmos excluded (`forest`, `agreement`, `sensitivity`, `suppression`, `pcrnorm`, and `signals`). | `agreement`, `suppression`, `pcrnorm`, and `signals` |

Epic Cosmos data cannot be redistributed (see the root README). Scripts that need it look for it in `data/epic/`.

The figure scripts for Figures 1 to 4 write to `figures_draft/`, which is not tracked. `r2r_fig1_v2.py` and `r2r_fig2_v2.py` also write the final files to `figures/` when run with `--final`. The committed Figure 3, Figure 4, and Supplementary Figure S7 are copies of the `figures_draft/` outputs named in the table below. Renders can differ by a few pixels between matplotlib versions.

Some file names carry figure numbers from an earlier draft of the Supplementary Information. The tables below give the final numbers.

## Main figures

| Figure | Command | File |
|---|---|---|
| 1 | `r2r_fig1_v2.py --final` | `figures/fig1_normalization_motivation_revised.{png,pdf}` |
| 2 | `r2r_fig2_v2.py --final` | `figures/fig2_marker_overview_revised.{png,pdf}` |
| 3 | `r2r_fig3_v2.py --dr-text` (writes `figures_draft/fig3_v2_draft_drtext`) | `figures/fig3_normalization_comparison_revised.{png,pdf}` |
| 4 | `r2r_fig4_revised.py` (writes `figures_draft/fig4_revised_draft`) | `figures/fig4_wwpcr_comparison_revised.{png,pdf}` |

## Supplementary figures

Paths starting with `code/` or `figures/` are relative to the repository root. Other paths are relative to this folder.

| Figure | Command | File |
|---|---|---|
| S1 | `code/plot_si_taxonomic_composition.py` | `figures/si_taxonomic_composition.png` (root) |
| S2 | `code/plot_si_viral_composition.py` | `figures/si_viral_composition.png` (root) |
| S3 | `code/plot_si_marker_panel.py` | `figures/si_marker_panel.png` (root) |
| S4 | `code/plot_si_tobamovirus_marker_timeseries.py` | `figures/si_tobamovirus_marker_timeseries.png` (root) |
| S5 | `code/plot_si_tobamovirus_species.py` | `figures/si_tobamovirus_species.png` (root) |
| S6 | `code/plot_si_marker_correlations.py` | `figures/si_marker_correlations.png` (root) |
| S7 | `r2r_fig3_v2.py --si --dr-text` (writes `figures_draft/si_fig_S18_v2_draft_drtext`) | `figures/si_fig_S18_normalization_comparison_other.{png,pdf}` |
| S8 | `r2r_si_legacy_figures.py signals` | `figures/si_comparison_signal_abundance_revised.png` |
| S9 | `r2r_si_figures.py comp_variation` | `figures/si_fig_S12_compositional_variation.{png,pdf}` |
| S10 | `r2r_si_legacy_figures.py forest` | `figures/si_site_forest_revised.png` |
| S11 | `r2r_si_legacy_figures.py pcrnorm` | `figures/si_pcr_normalization_comparison_revised.png` |
| S12 | `r2r_si_legacy_figures.py agreement` | `figures/si_source_agreement_revised.png` |
| S13 | `r2r_si_figures.py depth` | `figures/si_fig_S16_sequencing_depth.{png,pdf}` |
| S14 | `code/plot_si_sequencing_depth.py` | `figures/si_read_depth.png` (root) |
| S15 | `r2r_si_legacy_figures.py suppression` | `figures/si_suppression_sensitivity_revised.png` |
| S16 | `r2r_si_legacy_figures.py sensitivity` | `figures/si_sensitivity_revised.png` |
| S17 | `code/plot_si_pathogen_abundance.py` | `figures/si_pathogen_abundance_panel.png` (root) |
| S18 | `r2r_si_figures.py within_site` | `figures/si_fig_S18_within_site_regression.{png,pdf}` |

Supplementary Figure S18 is drawn from `tables/r2r_within_site_points.tsv`, which is not included here because its sample-level values are derived from Epic Cosmos weekly counts. `python r2r_analyses.py within_site_points` regenerates it when Cosmos data are available.

## Supplementary tables

| Table | Source |
|---|---|
| S1 | `code/table_si_pcr_sources.py` |
| S2 | `r2r_analyses.py rrna`, `tables/r2r_per_site_marker_rrna.tsv` |
| S3 | `r2r_analyses.py noise`, `tables/r2r_marker_counting_noise.tsv` |
| S4 | `code/generate_normalization_summary_table.py`, `tables/normalization_summary_wide.tsv` (root) |
| S5 | `r2r_analyses.py rrna`, `tables/r2r_pairwise_normalizer_differences.tsv` |
| S6 | `r2r_analyses.py smoothing`, `tables/r2r_smoothing_cells.tsv` and `tables/r2r_smoothing_ranking.tsv` |
| S7 | `r2r_analyses.py split_half`, `tables/r2r_split_half_summary.tsv` |
| S8 | `r2r_analyses.py precision`, `tables/r2r_unequal_precision.tsv` |
| S9 | `r2r_analyses.py within_site`, `tables/r2r_within_site_regression.tsv` |
| S10 | `r2r_analyses.py comp_variation`, `tables/r2r_mixed_model_variance.tsv` |
| S11 | `r2r_analyses.py population` and `comp_variation`, `tables/r2r_population_pooled_association.tsv` and `tables/r2r_composition_summary.tsv` |
| S12 | `code/generate_pcr_normalization_summary_table.py`, `tables/pcr_normalization_summary_wide.tsv` (root) |
| S13 | `r2r_analyses.py paired_pcr`, `tables/r2r_paired_mgs_vs_pcr_summary.tsv` |
| S14 | `code/table_si_pathogen_matching.py`, `tables/si_pathogen_matching.tsv` (root) |
| S15 | `r2r_dedup.py`, `tables/r2r_dedup_delta_r.tsv` and `tables/r2r_dedup_counts.tsv.gz` |

Tables S2, S3, S5 to S11, S13, and S15 are formatted for display by `r2r_si_tables.py`.

## Deduplicated read counts

`tables/r2r_dedup_counts.tsv.gz` gives, for each sample and pathogen, the read pairs before and after duplicate removal, summed over the sample's sequencing libraries from the pipeline's per-library clade counts. `r2r_dedup.py` documents how to rebuild it from those files.
