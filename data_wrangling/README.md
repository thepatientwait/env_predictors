# data_wrangling
Pipeline for filtering ecological metagenome samples and generating representative feature sets for downstream training of ML models.  Uses data from Sandpiper + GTDB/GlobDB.

## Species-wise features (batch workflow)

`workflows/species_features.smk` computes per-genome features for one batch of genomes and is launched
once per batch by `run_species_feature_batches` (nested snakemake; profile/limits under
`runtime.species_subworkflow` in `config.yaml`). Output goes to `outputs/features/species_v2/`; the legacy
tables in `outputs/features/species/` are untouched until `species_features.use_version: v2`.
`species_parquet` converts the batch tables to `species_v2/parquet/<type>/` (one Parquet file per batch, one batch in memory at a time);
`sample_wise_features` reads that directory (`scripts/species_tables.py`). `concat_all_species_features` still builds the `<type>.csv`
tables, but nothing depends on them.

- `trnascan` / `barrnap` run per genome and are consolidated per batch (`rna/<tool>/batch_N.fa.gz`), so
  changing the counting code never reruns them.
- `nucleotide_counts`: exact overlapping 1-/2-/4-mers (gDNA 4-mers strand-collapsed to 136, cDNA all 256),
  in-frame codons, tRNA/rRNA k-mers and anticodon/subunit counts. The old `str.count` 2-mer columns ignored
  overlaps and differ by up to ~0.02 (e.g. `gDNA_GG`); 1-mers and codons are unchanged.
- `genome_spot` = GenomeSPOT table (unchanged) + amino-acid 2-mers (400) and 3-mers (8,000) of the whole
  proteome (`aa2_XY~all`, `aa3_XYZ~all`).
- Check the chain on a few genomes first: `snakemake species_test_batch` (writes `outputs/test_features/`).
- Counting code: `scripts/kmers.py`, tested against slow reference implementations in `test/test_kmers.py`.
