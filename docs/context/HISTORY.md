# History (newest first)

One entry per working block. Include commit hashes. Older detail: `git log`; method detail: `docs/analysis_steps.md`.

## 2026-12-04
- Updated the downstream duotone density map to the model-training `inferno_r` subset (0.2-0.8). Verified all 154 colors against CMasher and regenerated the OIST `hexbin_top_models`, `niche`, and `niche_uncertainty` images; restored `viridis` for the applicability feature space and refreshed that slide image. Changed the validation ladder to dots, removed horizontal lines, shortened the x tick labels to prevent clipping, and corrected the taxonomy legend to cover all five ranks. Refreshed label distributions with direct domain colors (blue Marine, green Ambiguous, brown Terrestrial).

## 2026-11-09
- `sample_wise_features` genome_spot OOM (log `2026-11-09T111419`, 58 / 117 / 233 GB all killed) traced to polars: ~1.9 MB per row to read the 8,610-column CSV (10.7 GB at 5,000 rows, 20 GB at 10,000; threads irrelevant), ~600 GB for 306k rows. New rule `species_parquet` (`scripts/species_batches_to_parquet.py`, `batch_csv_to_parquet` / `union_columns` in `species_tables.py`) writes `species_v2/parquet/<type>/batch_N.parquet`; `scan_species_wise_features` reads a directory as Parquet; `FULL_SPECIES_FEATURE_MAP` v2 points to it; `sample_wise_resources` reads columns / size from a Parquet directory and uses `expected_columns` / `expected_gb` while the table is not built (before it fell back to the 4 GB minimum). Tested: unit tests, conversion of real batches is value-identical to the CSV (3 GB peak), filter step flat ~13 GB, aggregation 27 GB for 10k genomes, dry run plans `species_parquet` -> `sample_wise_features` (58 GB, 187 min). Not yet run for real.

## 2026-11-06
- Status audit from the latest snakemake/cluster logs (details in MEMORY.md 'Run status'): species_v2 recompute finished 2026-11-02 (use_version still v1); subset `model_training` finished 2026-10-31 (641/641, rank_relabund + ridge); the last `downstream_analysis` run (2026-10-30) died in `niche_samples` with `ColumnNotFoundError: real_or_pred` (cause open, now the top TODO blocker). Committed the pending mixed_layer / paths / docs changes (16b75bb, 4a46c2f). Added the 'check the latest logs' rule to AGENTS.md.
- Later 2026-11-06: diagnosed the `niche_samples` failure (snakefile edited during the run; checkpoint placeholder inputs) and added an explicit input check to `niche_samples.py`; a dry run of the current snakefile plans the full chain.

## 2026-11-04
- `data_wrangling/paths.yaml`: `climatology` paths reconciled with the snakefile and the files on disk (`mld_mask` -> `woa/woa18/mld`, `woa_do`/`woa_temp` -> `woa/woa23/{do,temp}`). The snakefile hardcodes these constants and does not read that block, so no behaviour change.

## 2026-11-02
- `data_wrangling/scripts/mixed_layer.py`: standalone (numpy + netCDF4) `in_mixed_layer(points, mld_dir)` / `mixed_layer_depth_at` plus `download_woa_mld` (WOA18 A5B7 files renamed jan.nc ... dec.nc; WOA23 has no MLD product) and a small CLI. Rule: depth <= MLD at the nearest 1 degree cell (the old soft mask also counted the first GLODAP level at/after the MLD); missing month = mean of 12 months; cells without MLD (land, ice, freshwater lakes) use the nearest cell within 2 degrees, else unknown. `ocean_annotations.py` left untouched. Tests `data_wrangling/tests/test_mixed_layer.py` pass on the real files (download mocked: the sandbox has no network); 1M points in ~9 s.

## 2026-10-30 (later)
- Model types: `ridge` added; `en` and `mlp` hyperparameter grids written; all five types (rf, gb, ridge, en, mlp) go through one factory `model_zoo.py` (scaled types are impute + standardise + model Pipelines; importances normalised to sum 1; LOGO, grid search, gridded experiment, feature ensembles, tail models and applicability domain made type-aware). `workflow.models` in model_training/config.yaml, `test_subset.models: [rf, ridge]`, downstream inherits. `select_models` writes `model_types.csv`. Tested on real selected-feature tables (ridge/en CV R2 0.80 on genome_spot temperature, 0.52 on genus; mlp 0.86), `tests/test_model_zoo.py`.
- Docs: `docs/analysis_steps.md` split into `docs/analyses/*.md` + `docs/running.md` (index left in place); `docs/decisions.md` maps each open decision to figure panels. New figure panels: `niche_calibration` E (flag-rule sensitivity) and F (regression dilution), new figure `niche_degenerate`.
- A downstream run queued from an older snakefile revision (16:49) needs cancelling: it cannot find `top_models_by_group.csv`.

## 2026-10-30
- Niche rework (user decisions after reviewing the niche walkthrough): `tax` slot replaced by `alt` = top model of the OTHER model group
  (taxonomy = rank_relabund vs genome; `select_models` writes `top_models_by_group.csv`); `soft` filter and half-width weights removed; `loso_niche` generalised to the top taxonomy rank;
  `rank_relabund: [phylum, class, order, family, genus]` in `test_subset`. Model selection: new rule `model_coverage` (degenerate share from the feature table, cheap, per feature set x target)
  -> `score_models` (score x (1 - share), flag above `scoring.degenerate.max_share` 0.02) -> `select_models` never picks flagged models. New niche outputs: `degenerate_diagnostic.csv`
  (degenerate samples: median 5 species vs 50, Shannon AUC 0.87, none of the 216 genera present: poor feature coverage confirmed), `call_sensitivity.csv` (BH over 36,006 tests makes the flag rule strict:
  2 flags vs 2,701 without FDR vs 4,431 legacy), `regression_dilution.csv` (offset slope -0.33 on measured vs -0.13 on cross-validated predicted optima; mean abs expected-offset change 0.9 degC).
  Results layout `results/<analysis>/{tables,figures}` (`figure_analysis` in config.yaml; `scripts/migrate_results_layout.py` moved the existing 199 files). Docs: `docs/terminology.md` (draft),
  `docs/analyses/{overview,niche,model_selection}.md`, AGENTS.md rule. Tested: unit tests (`tests/test_niche.py`, `test_select_models.py`), niche smoke test (analysis + figures), coverage script on real
  inputs, score/select scripts on real tables, snakemake dry runs (genus-only subset and `-R score_models`). The 5-rank subset needs `model_training` first (USER).
- Earlier the same day: `species_subworkflow.jobs` 100 -> 300 and the "snakemake only to test code" rule were committed in d82e871.
- `species_subworkflow.jobs` 100 -> 300 (cluster jobs per batch; `dispatch_slots` still 5). Corrected MEMORY: the 3 failed 2026-10-29 runs (conda 127, then mqsub python3.9 missing) ran inside the sandbox.

## 2026-10-29
- Species-feature run stopped (batch 51 `nucleotide_counts` killed on walltime 3x; no `--keep-going`). Added progress logging + stall watchdog to `nucleotide_counts.py`, a relaunch from the agent sandbox failed (no python3.9 for mqsub_aqua: all submissions error) and was killed; nothing was queued, 35/62 batches still done. USER must relaunch with `--keep-going` (27 batches left).

## 2026-10-28 (niche expansion)
- First downstream subset run: `fig_hexbin_all_models` failed (IndexError: `panel_labels` ran out of letters at 30 panels once `temp` was included). Fixed: `panel_labels` continues AA, AB...; the hexbin figure labels one letter per row.
- User reran the subset through model_training; next step is the downstream subset run (`serpent --config test_subset=true`), first real run of the niche pipeline.
- Realised temperature niche rebuilt as a per-variable pipeline (`results/niche/<variable>/`): fdd651e shared numerics `scripts/common/niche.py` (+ tests);
  316f7a5 `niche_samples` / `realised_niche` / `niche_uncertainty`; 85d0d91 `niche_calibration` (global / phylum / linear / linear+phylum offsets by family-grouped CV,
  BH-controlled calls vs the original rule); 1e9a2ab `niche_validation`, `niche_enrichment`, breadth, range models with breadth, figures `niche_filtering|uncertainty|reliability|breadth|enrichment|range_models|calibration`,
  tables `niche_variants|enrichment|calibration`. Strongest sample model is primary, genus-abundance model is the circularity comparison; strict and soft
  domain filters both kept.
- Tested only through `tests/smoke_niche.py` (stand-in best model + random domain classes) and snakemake dry runs; first real run is the user's.
  Observed on stand-in data: bootstrap SEs too small by ~1.3-1.5x in the half-sample check; offset-model gain over a single offset small (~2 % CV MAE).

## 2026-10-28
- Rebuilt the consolidated TODO from the opencode DB (`~/.local/share/opencode/opencode.db`, tables `todo`, `part` with
  `todowrite` calls); created `AGENTS.md` and `docs/context/*` so sessions share context.
- d57d1f6 `model_training`: visualisation rules (`visualisation`, `_logo`, `_logi`) start at 2000 MB.
- 880ad5c downstream: `top_importance_files`/`top_row` tolerate targets absent from a stale `top_models.csv`; dry run
  `snakemake -n` failed with `KeyError: 'temp'` because `results/tables/top_models.csv` (2026-10-22) only has ph and oxy.

## 2026-10-27
- Training run on old features. Visualisation jobs failed first on missing `seaborn`: `model_training/.pixi/envs/{plots,ogt,selection,train}`
  were symlinks to one shared env, so `pixi install --all` overwrote them in turn. Fixed by removing the symlinks and
  reinstalling. Then jobs were OOM-killed at 1 GB, hence the 2 GB change (uncommitted until 2026-10-28).
- `data_wrangling` species-feature recompute (v2) running on the cluster.

## 2026-10-26
- 137d877 feature-level ensembles and tail-aware training results with figures; ensemble prediction figure.
- cd1fc4c/fdcacfb tail-weighted training variants, feature-level ensembles (code + rules).
- 04206f7 group-specific vs general models (specific/indicator/feed-forward/residual/shrink) with cluster bootstrap.
- 0e7bff8 ensemble evaluation (mean/median/inv-error/greedy/stacking), nested LOBO + test, strata metrics, bootstrap harness.
- 0f4b37a, 44b0c47, 585f4bd binned (Mondrian) conformal by predicted value and distance; support filter for oxygen; cleaner applicability figures.

## 2026-10-23
- Species batch workflow: one group job per genome (barrnap -> tRNAscan -> GenomeSPOT), parquet manifest, quiet dispatcher with
  status files, curses monitor, retries append to the log, no "graceful last attempt" (354f7ce, c6fb260, 07365db).
- Memory fixes: protein_kmers 20 GB base, nucleotide_counts 8 GB.

## 2026-10-22 (38 commits)
- pixi lockfiles; per-rule log files for all workflows (`params: logfile`, not `log:`).
- Exact k-mer module, protein 2/3-mers, tRNAscan/barrnap as own rules, species sub-workflow revived.
- OGT (species growth temperature) labels, models, figures; KEGG/eggNOG OGT tables.
- Gridded labels as third label set; niche analysis (realised vs fundamental) with LOSO check; realised-range models.
- Applicability domain; docs/analysis_steps.md; `sample_wise_features` join fix (782a2f4: ~half of relative abundance had been dropped).
- Temperature as extra target replaced by the shared `test_subset` switch (528955d).

## 2026-10-21
- pixi environments per rule group in all three workflows; `final_*` rules moved to `downstream_analysis`; deterministic feature sets.
- downstream_analysis reimplemented as a Snakemake workflow (print + duotone styles, tables, manifest).
- Maps of predictions without cartopy (pyproj + vendored Natural Earth).

## 2026-10-20
- Initial commit; PCA plot rule. Session "env-pred 2.0" started (explore subagents mapped the training workflow, notebooks, external data).
