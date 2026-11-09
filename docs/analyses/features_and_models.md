# Features, labels and model training

What the sample- and species-wise feature tables are, how labels and partitions are made, and which model types are trained.

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).

## 1. Features

**Species-wise** (one row per GlobDB genome, `data_wrangling/workflows/species_features.smk`, one nested run per
batch of 5,000 genomes):

* `trnascan`, `barrnap` run the external RNA finders once per genome; raw output is consolidated per batch so the
  counting code can change without rerunning them.
* `nucleotide_counts`: exact *overlapping* k-mer frequencies (`scripts/kmers.py`, tested against a slow reference in
  `test/test_kmers.py`). 1-, 2- and 4-mers for genomic (gDNA) and coding (cDNA) sequence; gDNA 4-mers are collapsed
  with their reverse complement (136 columns), cDNA keeps all 256 because coding sequence is strand-specific. Plus
  in-frame codons and tRNA/rRNA counts. (The previous `str.count` implementation ignored overlaps, so the old 2-mer
  columns differ by up to about 0.02.)
* `genome_spot` = the GenomeSPOT table plus amino-acid 2-mers and 3-mers (8,400 columns) of the whole proteome.
* Set `species_features.use_version: v2` to make the sample-wise rules read these tables (outputs in `species_v2/`). They read the Parquet copy
  `species_v2/parquet/<type>/batch_N.parquet` made by rule `species_parquet`, not the concatenated CSV: polars needs about 1.9 MB of memory per row to
  read the 8,610-column genome_spot CSV (about 600 GB for 306k genomes; more memory never helped), the Parquet table is read with flat memory (about 13 GB for the filter step).

**Sample-wise** (`sample_wise_features`): each sample's feature vector is an abundance-weighted aggregate (mean,
geometric mean, ...) of the features of the species found in it. Species are linked to genomes through
`globdb_species_map.csv`. *Bug fixed:* the link used to go through `globdb_labels.csv`, whose species are mostly
`s__NA`, so only about 30 % of species strings (about half of the relative abundance) joined. The tables must be
recomputed after the fix.


## 2. Labels and partitions (`split_data`)

`label~<target>` are measured values (SRA metadata, oxygen harmonised to umol/kg). `label~<t>_partition` assigns
whole bioprojects to train (80 %) or test (20 %), stratified over the value range, so the test set is a different
set of studies. `labelgrid~<t>` are gridded estimates (WOA/GLODAP ocean, OpenLandMap pH and ERA5-Land soil
temperature on land); they are kept separate because they are modelled values, not measurements.

**Mixed layer (`data_wrangling/scripts/mixed_layer.py`).** Standalone helper (numpy + netCDF4 only, no snakemake; can be copied to other projects)
that answers "is (lat, lon, depth[, month]) inside the ocean mixed layer?": `in_mixed_layer(points, mld_dir)` returns booleans (depth <= MLD at the
nearest 1 degree cell), `mixed_layer_depth_at` returns the MLD in metres. Source: WOA18 MLD climatology (2005-2017, `A5B7`, 1 degree); WOA23 has no MLD
product. `download_woa_mld(out_dir)` (or `python mixed_layer.py download OUT_DIR`) fetches the files and renames them `jan.nc` ... `dec.nc`.
A missing month uses the mean of the 12 monthly fields. Land, sea ice and freshwater lakes have no MLD (enclosed seas such as the Caspian do): such points
take the nearest cell with an MLD within `max_distance_deg` (2) and are otherwise `False` / NaN. `ocean_annotations.py` is unchanged: it keeps its own soft
mask (1.0 inside, 0.4 below the first GLODAP level at/after the MLD) for the pH correction. Tests: `data_wrangling/tests/test_mixed_layer.py`.



## 3. Models

* **Feature selection** (Boruta on the training partition only) -> `data/selected_features/{train,test}`.
* **Model types** (`workflow.models` in `model_training/config.yaml`, built in `microbiome_ml.train.model_zoo` (the shared module, `../microbiome-ml`), grids in `hyperparameters.yaml`): random forest (`rf`), gradient boosting (`gb`), ridge regression (`ridge`), elastic net (`en`) and a neural network (`mlp`). The linear models and the MLP run behind median imputation and standardisation (the features span 1e-9 to 1e7). The shared `test_subset` pins a cheaper list (`rf`, `ridge`). Which types earn their place is read from `results/model_selection/tables/model_types.csv` (mean score, wins per feature set) and the `model_selection` figure.
* **Tuned model** (`cv_grid_search`): grid search with 5-fold CV per model type, then 10-fold `cross_val_predict` on train
  ("Train CV") and predictions on the untouched test partition. A best value at the edge of a grid means the grid should be widened.
* **LOGO / LOGI**: leave-one-group-out retrains without one bioproject / ecoregion / organism / domain and predicts
  it; LOGI trains on a single group. These are the honest "new study / new place" estimates.
* **Species-level temperature (OGT, Tmin, Tmax)** (`scripts/ogt/`): random forests on genome features, with random,
  phylum-grouped and family-grouped CV and the genomeSPOT test genomes (their families removed from training).
  Across-tree spread is saved for uncertainty.
* **Gridded-label experiments** (`scripts/gridded/`): does training on gridded labels help predict *measured* ones?
  Same forest, trained on measured / measured+gridded / gridded only, always scored on measured test samples; gridded
  samples from bioprojects that contain a test sample are removed.
