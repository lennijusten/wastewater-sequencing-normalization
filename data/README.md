# Data dictionary

Processed, de-identified datasets for the wastewater metagenomic sequencing
(WW-MGS) normalization analysis.

Every WW-MGS sample is identified by an opaque `sample_id` (`S0001`–`S1425`). Raw sequencing reads are available on NCBI SRA under BioProject [PRJNA1247874](https://www.ncbi.nlm.nih.gov/bioproject/?term=PRJNA1247874) (human reads removed prior to deposit). Read counts are numbers of read pairs assigned to a taxon, without deduplication.

## Restricted data not included here

Epic Cosmos clinical encounter data are subject to Epic Systems' data use
terms and are **not** redistributed in this repository. Correlation statistics
computed against Epic data are included in `../tables/`, and figures that use
Epic data are provided pre-rendered in `../figures/`. See the top-level
`README.md` for the list of scripts that require Epic data.

---

## `abundance.tsv` — per-sample pathogen read counts

One row per (sample × pathogen) – pathogen read counts per sample, together with library depth and identifying metadata.


| Column             | Description                                                               |
| ------------------ | ------------------------------------------------------------------------- |
| `sample_id`        | Opaque sample identifier (`S0001`–`S1425`)                                |
| `sra_accession`    | NCBI SRA BioSample accession (`SAMN…`)                                    |
| `site_name`        | Wastewater treatment plant name                                           |
| `date`             | Sample collection date (`YYYY-MM-DD`)                                     |
| `taxid`            | NCBI Taxonomy ID of the pathogen target                                   |
| `pathogen`         | Pathogen label                                                            |
| `total_read_pairs` | Total read pairs in the sequencing library                                |
| `clade_counts`     | Pathogen reads (clade-level) from the vertebrate-infecting virus pipeline |


The normalized and relative abundance are computed in memory by `load_abundance()` as `ra_total`, `ra_nonrrna`, `ra_pmmov`, `ra_tobrfv`, `ra_tobamovirus`, `ra_human`, `ra_crassvirales`, `ra_sabc`.

## `sample_metadata.tsv` — per-sample metadata


| Column             | Description                                                |
| ------------------ | ---------------------------------------------------------- |
| `sample_id`        | Opaque sample identifier                                   |
| `sra_accession`    | NCBI SRA BioSample accession                               |
| `site_name`        | Wastewater treatment plant name                            |
| `date`             | Sample collection date                                     |
| `total_read_pairs` | Total read pairs in the sequencing library                 |
| `sample_age_days`  | Days between sample collection and processing, where known |


## `site_metadata.tsv` — per-site metadata


| Column                          | Description                                                                                    |
| ------------------------------- | ---------------------------------------------------------------------------------------------- |
| `site_name`                     | Wastewater treatment plant name                                                                |
| `state`                         | U.S. state abbreviation                                                                        |
| `city`                          | City                                                                                           |
| `region`                        | U.S. census region (Northeast / Midwest / South / West)                                        |
| `population_served`             | Approximate sewershed population (NWSS estimate); `–` if the site opted to keep this anonymous |
| `location_type`                 | Sampling location type (all `WWTP`)                                                            |
| `sample_type`                   | Sample type (all `24h composite`)                                                              |
| `collection_start_date`         | First sample collection date at the site                                                       |
| `collection_end_date`           | Last sample collection date at the site                                                        |
| `n_samples`                     | Number of samples in this release                                                              |
| `median_sampling_interval_days` | Median gap between consecutive samples                                                         |


## `kraken_summary.tsv` — raw marker counts from shallow profiling

One row per sample. Marker counts come from shallow taxonomic profiling of a random subsample of read pairs.


| Column group                                                                                                           | Description                                                                     |
| ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `sample_id`, `site_name`, `date`                                                                                       | Sample identifiers                                                              |
| `total_read_pairs`                                                                                                     | Total read pairs in the library                                                 |
| `n_reads_profiled`                                                                                                     | Read pairs in the shallow-profiling subsample                                   |
| `n_reads_passed_qc`                                                                                                    | QC-passing read pairs in the subsample                                          |
| `rrna_fraction`                                                                                                        | Fraction of profiled reads classified as ribosomal RNA                          |
| `bacteria_fraction`, `archaea_fraction`, `eukaryota_fraction`, `unclassified_fraction`                                 | Domain-level fractions of profiled reads (non-rRNA)                             |
| `pmmov_counts`, `tobrfv_counts`, `tobamovirus_counts`, `virus_counts`                                                  | Raw marker counts in the subsample                                              |
| `human_nonrrna_counts`, `human_rrna_counts`, `human_total_counts`                                                      | Raw human read counts in the subsample, split by rRNA status                    |
| `crassvirales_counts`                                                                                                  | Raw Crassvirales counts in the subsample                                        |
| `*_fraction`                                                                                                           | Marker abundance as a fraction of profiled reads (used by plotting scripts)     |
| `tbrv_fraction`, `tmv_fraction`, `cgmmv_fraction`                                                                      | Fractions for individual tobamovirus species (TMV, ToMV, CGMMV)                 |
| `f_prausnitzii_nonrrna_counts`, `r_intestinalis_nonrrna_counts`, `p_dorei_nonrrna_counts`, `p_vulgatus_nonrrna_counts` | Non-rRNA counts for the four strict-anaerobe bacterial composite (SABC) species |


## `tobamovirus_species.tsv` — tobamovirus species composition

One row per (sample × tobamovirus species), for the supplementary
tobamovirus-composition figure.


| Column              | Description                                         |
| ------------------- | --------------------------------------------------- |
| `sample_id`         | Opaque sample identifier                            |
| `taxid`             | NCBI Taxonomy ID of the tobamovirus species         |
| `clade_reads`       | Clade-level read count for that species             |
| `species_name`      | Species name (common abbreviation where applicable) |
| `site_name`, `date` | Sample identifiers                                  |


## `virus_host_summary.tsv` — viral reads by host category

One row per sample. Virus reads partitioned into non-overlapping host
categories (used for the viral-composition supplementary figure).


| Column                                                                                                                                                 | Description                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------- |
| `sample_id`, `site_name`, `date`                                                                                                                       | Sample identifiers                           |
| `n_reads_virus_total`                                                                                                                                  | Total reads assigned to viruses              |
| `n_reads_vertebrate`, `n_reads_invertebrate`, `n_reads_plant`, `n_reads_fungi`, `n_reads_bacteria_phage`, `n_reads_archaea`, `n_reads_other_eukaryote` | Virus reads by predicted host group          |
| `n_reads_virus_of_virus`, `n_reads_metagenome`, `n_reads_unclassified`, `n_reads_other_entries`, `n_reads_host_root`, `n_reads_unknown`                | Virus reads without a resolved cellular host |


## `nhsn_clinical.tsv` — NHSN hospital admissions

State-level weekly hospital admissions from the CDC National Healthcare Safety
Network (NHSN) Hospital Respiratory Data. Public CDC data; can be re-downloaded
with `code/download_nhsn.py`.


| Column       | Description                                |
| ------------ | ------------------------------------------ |
| `state`      | U.S. state abbreviation                    |
| `date`       | MMWR week start date                       |
| `pathogen`   | Pathogen (COVID-19, Influenza, RSV)        |
| `admissions` | New weekly laboratory-confirmed admissions |


## `nwss/` — CDC NWSS wastewater PCR

`nwss_sars_cov_2.csv`, `nwss_influenza_a.csv`, `nwss_rsv.csv`: wastewater PCR
measurements downloaded from the CDC National Wastewater Surveillance System
Socrata API, filtered to sewersheds matched to CASPER sites. Re-downloadable
with `code/download_nwss.py`. Schema follows the CDC NWSS public datasets; the
columns used by this analysis are `site`, `sample_collect_date`,
`pcr_target_avg_conc_lin` (raw concentration), `pcr_target_mic_lin`
(includes PMMoV-normalized), and `pcr_target_flowpop_lin` (flow/population-normalized).

## `wwscan/` — WastewaterSCAN wastewater PCR

`WWSCAN_AllPlants_SDR_2025.csv`: the published WastewaterSCAN scientific data
release ([Boehm et al., 2026](https://doi.org/10.1016/j.dib.2026.112503)), gene copies per gram dry weight of wastewater
solids. Shared under a **CC BY-NC 4.0** license; see
[https://data.wastewaterscan.org/about](https://data.wastewaterscan.org/about) for terms of use. Key columns:
`Site_Name`, `Year`/`Month`/`Day`, the `*_gc_g_dry_weight` pathogen targets,
and `PMMoV_gc_g_dry_weight`.