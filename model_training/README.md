# model_training

Feature selection (Boruta), cross-validated grid search, leave-one-group-out (LOGO/LOGI) validation,
ensembles, diagnostic figures, and (below) species-level temperature models and gridded-label experiments.
Final results, model comparison and publication figures live in `../downstream_analysis`.

Model types (`workflow.models` in `config.yaml`, built by `microbiome_ml.train.model_zoo` (the shared module), tuning grids in `hyperparameters.yaml`): random forest `rf`, gradient boosting `gb`, ridge regression `ridge`, elastic net `en`, neural network `mlp`. The linear models and the MLP run behind median imputation and standardisation. The shared `test_subset` uses `rf` and `ridge`. `model_zoo.py` is copied into `scripts/analysis`, `scripts/gridded` and `downstream_analysis/scripts/common` (scripts of one rule group see only their own directory); `tests/test_model_zoo.py` checks the copies. Details: `../docs/analyses/features_and_models.md`.

Run with `pixi run --frozen snakemake -c8` from this directory (see the top-level README for environments).
By default every target and every feature table on disk is modelled. `--config test_subset=true` (definition in `../paths.shared.yaml`) restricts this to a few pinned combinations for quick tests.

## Species-level temperature (OGT, Tmin, Tmax): `scripts/ogt/`

Random forests that predict growth temperatures of every GlobDB species from genome features
(`data_wrangling/outputs/features/species/{genome_spot,nucleotide}.csv`; feature sets defined under `ogt:`
in `config.yaml`, e.g. `genome_spot`, `nucleotide`, `genome_spot_nucleotide`).

| rule | output |
| --- | --- |
| `ogt_labels` | `data/ogt/labels.csv`: measured OGT/Tmin/Tmax from the genomeSPOT table (`reported_*` columns only) and the curated spreadsheet, mapped to GlobDB genomes by NCBI accession (5,790 genomes), with GlobDB taxonomy |
| `ogt_evaluate` | `results/ogt/evaluation/<set>~<target>_{predictions,metrics}.csv`: random 10-fold CV, phylum- and family-grouped CV, and the genomeSPOT test genomes with their families removed from training. Across-tree spread is stored for conformal intervals |
| `ogt_predict` | `results/ogt/predictions/<set>.csv`: prediction and tree spread for every species; `*_measured` and `labelled` mark training genomes (their predictions are in-sample) |

Random-forest settings (`n_estimators`, `max_features` = p/3, seed) are in `config.yaml`.
Not yet used: GlobDB cluster dictionaries could recover labelled genomes that are not cluster representatives
(723 genomeSPOT and 74 spreadsheet labels currently drop out).

## Gridded labels as extra training data: `scripts/gridded/`

`gridded_experiment` (one job per feature set / target / model) trains the tuned random forest on
(a) measured labels only, (b) measured + gridded labels, (c) gridded labels only, and scores all three on the
same measured test samples. Gridded samples from any bioproject that has a measured test sample are removed;
large pools are subsampled (`gridded.max_gridded_train`). Gridded values (`labelgrid~*` in the metadata) come
from WOA/GLODAP (ocean) and OpenLandMap / ERA5-Land (land) via `data_wrangling`; they are estimates, not measurements.
