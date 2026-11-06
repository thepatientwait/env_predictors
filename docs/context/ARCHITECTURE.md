# Architecture

Top-level overview is in `README.md`; method detail in `docs/analyses/` (`overview.md` first; `docs/analysis_steps.md` is only an index). This file is the map for agents.

## Data flow

```
data_wrangling  ->  model_training  ->  downstream_analysis
(features,         (feature selection,   (comparison, uncertainty, predictions,
 labels, splits)    grid search, LOGO,    niche/OGT analyses, figures, tables)
                    OGT, gridded)
```

Each directory is a separate Snakemake workflow with its own `snakefile`, `config.yaml`, `paths.yaml`, `pixi.toml`/`pixi.lock`,
`profiles/`, `scripts/`, `logs/`. Run from inside the directory. `downstream_analysis` loads configs in this order:
`../paths.shared.yaml`, `../model_training/config.yaml`, `../model_training/paths.yaml`, `config.yaml`, `paths.yaml`, and reads
`model_training` result files by path pattern (`MT_PATHS`), so it never calls into training code.

## Shared pieces

- `helpers.py`: `discover_feature_sets`, `get_test_subset`, `pixi_env`, `resolve_env_path`, `resolve_local_path`.
- `paths.shared.yaml`: shared paths and the `test_subset` switch (targets, one feature sub-type per type).
  `test_subset` must match across the three workflows.
- `*/workflow_helpers.py`: resource helpers (`get_mem_mb`, `get_runtime`); retries scale `mem_mb`/runtime per attempt.
- Environments: `<workflow>/.pixi/envs/<name>`, selected by `env("<name>")` in snakefiles (`conda:` takes the env directory).
  Names include `default` (driver), `plots`, `tables`, `ogt`, `selection`, `train`, `geo`, `genomes`, `rna-tools`.
- Logging: every rule sets `params: logfile`; scripts call `configure_logger` (`scripts/log_config.py`) which duplicates stdout/stderr into it.

## data_wrangling (phase 1)

Rules: `ecological_samples`, `all_samples`, `ecoregions`, `ocean/land_annotations`, `kegg_features`, `sample_wise_features`,
`taxonomic_features`, `split_data`, gridded labels. Species-wise features via the nested batch workflow
`workflows/species_features.smk` (per-genome group: barrnap -> tRNAscan-SE -> GenomeSPOT; exact k-mers), launched by
`dispatch_batch.py`; `species_test_batch` is an opt-in 5-genome test. Output feature tables:
`outputs/features/sample/<feature_type>/<aggregate>~<weight>.csv` (sample-wise) and `outputs/features/species_v1|v2/`
(`species_features.use_version` picks one). Feature types: `eggnog`, `kegg`, `genome_spot`, `nucleotide`, `rank_relabund`.
`scripts/mixed_layer.py` is a standalone helper (no snakemake; `in_mixed_layer`, `download_woa_mld`), not used by any rule yet; `ocean_annotations.py` keeps its own soft MLD mask.

## model_training (phase 2)

Targets `ph`, `temp`, `oxy` (config `workflow.targets`), models `rf` (+gb/en/mlp planned). Per (feature_type, sub_type, target, model):
Boruta selection (`scripts/training`), grid search with CV, final test fit, LOGO/LOGI leave-one-group-out by `group_factors`
(bioproject, ecoregion, ...), importances, `pca_plot`, visualisation rules. Species-level temperature (OGT/Tmin/Tmax):
`scripts/ogt/`; gridded-label experiments: `scripts/gridded/`. Results are patterned files (`test/results/<ft>/<st>~<target>~<model>.csv`,
pickles, LOGO predictions); paths in `paths.yaml`.

## downstream_analysis (phase 3)

- Collect rules gather upstream metrics (`collect_*`), `score_models`, then **checkpoint `select_models`** -> `results/model_selection/tables/best_strategy.csv`
  and `top_models.csv` (best aggregate/weight per feature type, top model per target), `top_models_by_group.csv` (per model group); `model_coverage` (degenerate-share check per feature set and target) feeds `score_models`; models above `scoring.degenerate.max_share` are excluded. Details: `docs/analyses/model_selection.md`.
- Everything per-target and top-model dependent uses input functions in the snakefile (`top_prediction_files`, `top_importance_files`,
  `top_row`/`ad_input`, `ensemble_members`/`ens_input`) that wait on the checkpoint.
- Analyses (script = `scripts/<name>.py`): conformal (`conformal_coverage`, `distance_conformal`), `applicability_domain`,
  `predict_unlabelled`, `baselines`, `ensemble_eval`, `feature_ensemble`, `group_models`, `tail_models`, niche (`realised_niche`,
  `loso_niche`, `realised_range_models`), OGT (`ogt_analysis`), `trait_correlations`; each `fig_*` rule has `fig_<name>.py`.
- Model types: `scripts/training/model_zoo.py` (rf, gb, ridge, en, mlp; copies in the other script directories) builds estimators and reads importances; `workflow.models` (model_training/config.yaml) lists them, the shared `test_subset.models` pins fewer, downstream inherits. `select_models` also writes `model_types.csv`.
- Niche (per variable in `niche.variables`, wildcard `{variable}`, files `results/niche/tables/<variable>/`): `niche_samples` (sample table: values of the best and the alternative model (top model of the other model group), degenerate/domain flags, models.csv)
  -> `realised_niche` (all variants + fundamental niche) -> `niche_uncertainty` (bootstrap) -> `niche_calibration` (temperature only: expected offset, calls) ->
  `niche_validation` / `niche_enrichment` / `realised_range_models`; shared code `scripts/common/niche.py`; figures `niche*` read `niche.figure_variable`. `niche_pred`/`niche_lobo`
  input functions resolve the models through `top_row` / `top_group_row` (select_models checkpoint, `top_models_by_group.csv`). Extra niche rules: `niche_regression_dilution`, `niche_degenerate_diagnostic`; `call_sensitivity.csv`. Details: `docs/analyses/niche.md`.
- Figures: `{style}` wildcard (`print`, duotone) x `{ext}` (png/pdf/svg); styles in `styles/`, shared code in `scripts/common/`
  (io, naming, stats, plotting). Outputs under `results/<analysis>/{tables,figures}` (analyses: model_selection, conformal, applicability, predictions, ensemble, group_models, tail_models, ogt, gridded, niche; figure -> analysis map = `figure_analysis` in `config.yaml`; publication tables together in `results/publication/tables`; `results/predictions/<ft>/` and `results/manifest/` unchanged). Old layouts: `scripts/migrate_results_layout.py`.
- `write_manifest.py` records provenance. Optional switches in `config.yaml`: `workflow.gridded|ogt|niche`.

## Conventions

- Config is YAML; paths relative to the workflow dir via `resolve_local_path`; upstream via `mt_path`.
- Wildcard constraints on `style`/`ext`/`target` prevent ambiguity; add targets to `TARGETS`, not literals in rules.
- Never `log:`; always `params: logfile` (snakemake deletes declared logs per attempt).
