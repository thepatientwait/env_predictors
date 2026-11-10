# Refactor plan: move the ML workflow onto `microbiome_ml`

Drafted 2026-11-09. Branch `refactor/microbiome-ml` (this worktree, `../env_predictors_refactor`, from `5085bf1`). Module: `../microbiome-ml`,
branch `refactor/env-predictors-integration` (upstream `thepatientwait/microbiome-ml`, HEAD `682276c` when cloned).

Status lines below are claims from code reading on 2026-11-09, not run results. Verify against logs before acting on them.

## 0a. Update 2026-11-10: rules use thin scripts; LOGI, sample-wise features and visualisations moved to the module

* **Rules call scripts, not the CLI.** The snakefiles are byte-identical to the base commit; each rule's script is a 20-40 line mapping from the
  `snakemake` object to a `microbiome_ml.steps` function (grids still come from `snakemake.config`). The CLI is kept (`python -m microbiome_ml.cli`),
  for use by hand; it calls the same functions.
* **LOGO + LOGI** (`train.validation`, `steps.logo_table` / `logi_table`): the `logo` script went from ~600 to ~45 lines. Parity with the retired script:
  LOGO identical; LOGI identical for the same holdout rows (the module's holdout splitter differs by design).
* **Sample-wise features** (`wrangle.annotations`, `steps.aggregate_annotation_features` / `kegg_completeness_features`; wide tables via
  `steps.aggregate_features`): eggNOG / KEGG long tables are aggregated on a sparse matrix, never pivoted; equal to the retired local functions on real
  KEGG and eggNOG slices (relative difference <= 1e-14) and to `kegg.py` exactly. Scale: v2 `genome_spot` (306,260 genomes x 8,610 columns) geometric
  mean over 71,435 samples in 214 s / 12 GB; the 40 M-row KEGG slice in 29 s / 1.9 GB.
* **Visualisations** (`visualise.diagnostics`, `steps.plot_*`): the five plotting scripts and `visualisation_functions.py` (about 1,000 lines) became
  five 25-line scripts; every figure is pixel-identical to the retired script's.
* Parity harnesses in `tests/parity/`: `script_parity.py {cv,select,logo,swf,figs}`, `aggregation_parity.py`, `annotation_parity.py`, `kegg_parity.py`,
  `figure_parity.py`. They load the ORIGINAL scripts from git (`BASE`, commit `5085bf1`) and compare outputs.
* Not moved: `ecological_samples.py`, `split_data.py` beyond the splitter, OGT, gridded, ensembles, niche and all downstream analyses; the downstream
  figures (`fig_*`) are the next candidates for `visualise`.

## 0. Status at the end of the first working session (2026-11-09)

Module branch `refactor/env-predictors-integration` (13 commits on top of `682276c`, 420 tests passing; pytest was run from a cached copy because
the sandbox has none installed). This branch `refactor/microbiome-ml` holds the integration (2 commits). Nothing is pushed, no PR is open.

| work package | state | evidence |
| --- | --- | --- |
| M0 logging opt-in, `tee_log`, extras | done | tests; `python -m microbiome_ml.cli --log-file` keeps attempt-1-truncates / retries-append |
| M1 lazy species tables, column chunking | done | real v2 `genome_spot` (306,260 x 8,610): module = pipeline output on 60 samples x 8,610 columns, max relative diff 1e-14 |
| M2 accession -> taxonomy key, 1:1 check | done | GlobDB map is 1:1; the scan raises otherwise (or averages with `duplicate_taxa="mean"`) |
| M3 aggregation parity/fixes | done | `tests/parity/aggregation_parity.py`: means/median equal to 1e-14; max/min equal where the extreme is unique (ties averaged now); presence/absence, top-k, rare-feature filter fixed; numpy-reference tests |
| M4 model zoo | done | behaviour identical to the retired copies (rf, gb, ridge, en, mlp); 4 copies deleted |
| M5 OOF predictions, metrics, K-fold option | done | `CrossValidator.add_oof_predictions`, `oof_predictions.csv`, `fit` step (shuffled K-fold grid search + OOF + test) |
| M6 LOGO | done (LOGO), **LOGI not ported** | `leave_one_group_out`, `logo_for_dataset`, `logo` step; the `logo` rule still runs the local script (it also writes the LOGI files) |
| M7 feature selection | done | prevalence + Boruta (also run in the real `selection` env), per-feature-set subsets in CV and the trainer; real `phylum~oxy` run |
| M8 steps + CLI | done | `rank-features` ran on all 72,046 samples (4 min 15 s, 6.6 GB) and equals the pipeline's table cell for cell (16.6 M cells) |
| M9 polars deprecations, CI on 3.12 | **not done** | `Series.cut` deprecation remains; CI matrix and the module `pixi.toml` Python pin (`<3.12`) unchanged (needs a re-lock) |
| M10 bin-aware splits, `n_bins=10` | done | holdout worst-bin gap 0.164/0.103/0.133 -> 0.010/0.028/0.073 (pH/temp/oxy); CV folds fixed too (largest fold 0.54 -> 0.22 for pH) |
| M11 distance-to-train reporting, bootstrap CIs | **not done** | |
| M12 long-format eggNOG/KEGG annotation aggregation | **not done** | `sample_wise_features` still runs locally for those two feature types (needs the long-table path) |

Integration done on this branch: the four `model_zoo.py` copies removed; rules `taxonomic_features`, `feature_selection`, `cv_grid_search`,
`ensemble_cv_grid_search` call the CLI; `split_data.py` uses the module splitter; pixi features declare the module. A dry run with
`--config test_subset=true` plans exactly the same 908 `model_training` jobs per rule as the original commit, and the rendered commands were checked.
**Not run for real**: no snakemake job was executed from this branch.

Findings worth knowing:

* The module had two real bugs, both fixed with regression tests: rank features took the rows of *all descendant taxa* (max error 0.93 on a real
  profile; the filled-profile check had the same flaw), and the rare-feature filter kept the opposite of what it documented and re-evaluated the whole
  plan once per column.
* Your local `min_abundance` aggregation is arbitrary for most samples: in a 4,858-sample slice 4,129 samples tie for the lowest abundance (and 406 for
  the highest) and `first()` picks by row order. The module averages ties. Also `presence_absence~*` (12 sample-wise jobs) wrote only `richness` and
  `total_abundance`, identical for every feature type, and `median~abundance|sqrt_abundance` are silently the weighted mean (3 jobs each duplicate
  `arithmetic_mean`): consider dropping these combinations from the full run (`config.yaml: constants`).
* sklearn 1.7 with polars 2.0 does not record `feature_names_in_` when fitting on a polars frame (same for the old pickles; `predict_unlabelled.py`
  guards with `hasattr`).
* `gs_parity` style checks should not read the 14 GB `genome_spot` CSV with all columns (polars needs ~28 GB); stream rows or select columns.

What you need to do before the first run from this branch (network needed):

1. In each workflow `pixi install --all` (the `microbiome_ml` path dependency is new; re-lock and commit `pixi.lock`). Python 3.12 is fine for the
   package (`requires-python >= 3.9`); only the module's own `pixi.toml` pins `<3.12`.
2. Commit your uncommitted `data_wrangling` work on `main` (species_parquet, v2 switch, docs/context edits), then rebase this branch onto it
   (`docs/running.md` and `data_wrangling/snakefile` will conflict trivially).
3. Run `test_subset` through `data_wrangling` (only `taxonomic_features` and `split_data` differ), then `model_training` (`feature_selection`,
   `cv_grid_search`); the retrain regenerates all partitions.
4. Review/PR the module branch. The suggested PR split is: (a) logging + extras + lazy xgboost, (b) splits, (c) profiles/rank fixes, (d)
   aggregation + lazy species tables, (e) zoo + validation + selection, (f) steps/CLI.

Still open: LOGI port, M9, M11, M12, `kegg.py` completeness as an aggregation method, `sample_wise_features` via `aggregate`, replacing the
`visualisation*` / `pca_plot` scripts, and moving downstream analyses (phase 5).

## 1. Decisions already made (user, 2026-11-09)

- The module becomes the single implementation of dataset building, labels, splits, feature aggregation, training, LOGO and importances.
  The collaborator's sweep Snakefile (`microbiome-ml/workflow/Snakefile`, holdout-grouping sweep) is **not** adopted: the user holds out on
  bioproject and assesses robustness with leave-one-group-out (LOGO) across categories.
- A large retrain is planned anyway, so **partitions may change**. No need to reproduce the old `label~*_partition` columns.
- Module changes are made as small commits on the module branch, **case by case**: where the module's version is better, adopt it;
  where the local version is better, port it into the module (with tests).
- Downstream analysis moves into the module **later**, after this refactor. Phase 5 only keeps downstream working.
- **pixi integration stays.** Each rule keeps its own pixi environment through `conda: env("<name>")`. Snakemake `run:` blocks are out
  (their Python executes in the driver env, not the rule env).
- Snakemake keeps orchestrating: this repo's three snakefiles stay, the module is called from rules.
- **Your workflow settings are kept but need not be the module's defaults.** The module gains options for them (K-fold grid search
  plus out-of-fold prediction, Boruta selection, bioproject holdout + LOGO) next to its own defaults.
- **Feature selection (Boruta) becomes part of the module's default feature-selection step** (M7), not a local script.
- **Splits and folds: use the module's** (holdout splitter, stratified and group-aware CV folds), with the default binning for continuous
  labels set to **10** equal-width bins (module default is 5). The local `group_stratified_train_test_split` is retired.
- **Branch and PR:** all module work is on a branch and goes to `thepatientwait/microbiome-ml` by pull request.

## 2. Safety while a `data_wrangling` subset run is live

A `data_wrangling` run with `--config test_subset=true` (genome_spot / nucleotide sample-wise jobs, started 2026-11-09 ~15:35; log
`data_wrangling/.snakemake/log/2026-11-09T153546...`) is running on `main` in `../env_predictors`. Rules until it finishes:

1. **Do not edit, switch branches in, or run snakemake in `../env_predictors`.** All work happens in `../env_predictors_refactor`
   and `../microbiome-ml`. Never run snakemake (even `-n`) with the main tree's `.snakemake/` lock.
2. **Read-only use of the main tree**, and only of *inputs that the subset run does not rewrite*: `data_wrangling/data/filtered_*.csv`,
   `data/globdb/globdb_species_map.csv`. Do **not** open `outputs/features/species_v2/*.csv` (genome_spot.csv is 59 GB), and do not read
   `outputs/features/sample/**` while jobs are queued (they are rewritten; the `taxonomic_features` outputs are among them).
3. Parity tests therefore run the **local functions on a small slice** of `data/filtered_relabund*.csv` (a few hundred samples), not on
   output files. This is also required for correctness: every existing sample-wise table predates the join fix and is stale (TODO
   'species features v2').
4. Keep jobs in this session small (8 CPUs / 32 GB are shared with nothing else, but the user's queued jobs run elsewhere). Anything
   large goes through `mqsub`.
5. The uncommitted changes in the main tree (`species_parquet`, `species_tables.py`, `config.yaml` v2 switch, docs/context edits) are
   **not in this worktree**. When the user commits them, rebase this branch onto `main`. Do not touch `docs/context/*` here before
   then, to avoid conflicts; this plan is the only doc added.
6. The module clone has no effect on the run (it is outside every workflow dir).

## 3. Target architecture

```
microbiome_ml (module)                       env_predictors (this repo)
  wrangle/  Dataset, profiles, features,       data_wrangling/snakefile   rules call `python -m microbiome_ml.cli ...`
            aggregation, splits                model_training/snakefile   (one rule = one CLI step, wildcards -> args)
  train/    CV, ModelTrainer, LOGO, zoo,       downstream_analysis/       unchanged until phase 5
            importances, metrics
  cli.py    one subcommand per workflow step  project-specific code stays: ecoregions/ocean/land annotation, genome
                                               feature extraction, KEGG completeness, Boruta, OGT, gridded, niche
```

### 3.1 How rules call the module (pixi-compatible)

- A new `microbiome_ml/cli.py` (`python -m microbiome_ml.cli <step> --flag value ...`). Each step is a plain function taking explicit
  paths and scalars. **No step reads a `snakemake` global**, so every step is importable, testable and usable from a notebook.
- Rules use `shell:` (or a 3-line `script:` stub where the `snakemake` object is handy), inside the rule's own `conda: env("...")`.
  Log convention unchanged: `params: logfile`, `exec >> {params.logfile} 2>&1` in shell rules (attempt 1 overwrites, retries append).
- Resources, retries, `partial_zip_expand`, the zipped `feature_type`/`sub_type` wildcards, `training_resources` and the `aqua` profile
  are unchanged: the module does not own the DAG.

### 3.2 Environments

- Each pixi feature that runs module code gets `microbiome_ml = { path = "../../microbiome-ml", editable = true }` under
  `[feature.<env>.pypi-dependencies]` (the module already uses this pattern in its own `pixi.toml`). For real runs, pin to a commit
  instead of an editable path: **do not edit the module while jobs are queued** (same failure mode as the 2026-10-30 snakefile edit).
- The module's pixi pins `python >=3.9,<3.12`; every environment here is 3.12. Raise the module's range (and check CI), do not downgrade
  the workflows.
- `scikit-learn` must stay identical across `selection` and `train` (pickled models load in every env, `model_training/pixi.toml`).
  The module needs `xgboost`; `shap` is optional. Adding either to `train` is a user step (network) and re-locks.
- Boruta pins old numpy / scikit-learn. The module imports it lazily behind an optional extra (`selection`), and the `selection` pixi
  env installs the module plus `boruta_py`. The `np.int/np.float/np.bool` shims `feature_selection.py` applies today move into the
  module's selector (see M7).
- Lockfile regeneration and `pixi install --all` need the network: **USER** actions.

### 3.3 Data contract between rules

Rules stay parallel (about 1,150 training jobs), so a rule must not load a whole `Dataset` bundle. Phase 0 spike: confirm that the
module can, in one job, scan one feature set (`FeatureSet.scan` / `Dataset.scan`) plus the labels, groupings and one split, without
materialising everything. If it cannot, add that (M1). Interchange files stay per feature set, as today
(`outputs/features/sample/<feature_type>/<sub_type>.csv`, Parquet where wide), plus small label/grouping/split tables.

## 4. Disposition of existing code

Legend: **adopt** = replace local code with the module as it is; **port** = move local logic into the module first;
**local** = stays in this repo; **drop** = delete (dead code).

### data_wrangling

| Code | Disposition | Notes |
|---|---|---|
| `taxonomic_features.py` (rank features) | **adopt** `add_taxonomic_features` | Module streams in chunks and has the species rank. Check zero-fill vs null and the `Root` row (parity test P1). |
| `sample_wise_features.py` (aggregation) | **port** into `FeatureAggregator`, then adopt | Blocked on M1 (species-table scale), M2 (genome accession to taxonomy key), M3 (parity). |
| `species_tables.py` (Parquet scan, `union_columns`) | **port** into the module's species input | This is the module's missing large-table path. |
| `ecological_samples.py` | **split** | mbp / coverage / dominated QC: **adopt** `apply_preprocessing`. Study-title blacklist, organism filter, hot-spring recovery, hemisphere-aware season: **local**, stays as a pre-step producing `filtered_samples.csv`. |
| `globdb_species_map.py` | **local** (feeds M2) | Also remove the duplicate of the space-to-underscore rule in `kegg.py`. The map is 1:1 (306,260 genomes, 306,260 distinct species strings, checked 2026-11-09). |
| `kegg.py` (module completeness) | **local**, later a new aggregation method | Different semantics (set union, no weights). Output enters the module through `add_features`. |
| `split_data.py` | **adopt** `add_labels`, `create_holdout_split(grouping="bioproject")` | `label~*`, gridded labels (`geo_*`) become ordinary labels; label source stays a metadata column. Keep `unique('acc', keep='none')` as a pre-step. Delete the unused sklearn import. |
| `ecoregions.py`, `ocean_annotations.py`, `land_annotations.py`, `mixed_layer.py` | **local** | They produce grouping and label CSVs the module reads. |
| species feature extraction (barrnap, tRNAscan, GenomeSPOT, k-mers, `dispatch_batch`, `monitor`, `workflows/species_features.smk`) | **local** | |
| `comparison_samples.py`, `ogt.py`, `proteomic_features.py`, `count_aa.py`, `scripts/old/` | **drop** | Unreferenced (verify with grep before deleting). |

### model_training

| Code | Disposition | Notes |
|---|---|---|
| `model_zoo.py` (4 copies, 3 in model_training + 1 downstream) | **port** into the module zoo, delete all copies | Module has rf/gb/xgb only. Port impute-scale-model pipelines, ridge/en/mlp, normalised importances (|coef|, first-layer weights), `fit_weighted` (M4). |
| `get_metrics` (5 copies) | **port** one `metrics` into the module | r2, mae, mse, rmse, q2, pcc + p-value. The local `mae` is computed but never written; fix. |
| `cv_grid_search.py` | **adopt** `CrossValidator.run_grid` + `ModelTrainer`, after M5 | Keep the current design as a module option: `GridSearchCV(cv=5)` on holdout-train, then `cross_val_predict(cv=10)` out-of-fold predictions saved as `acc,real,pred`. The module's precomputed folds (`PredefinedSplit`) stay as its own default. |
| `final_test.py` (orphan, not in any rule) | **drop** | The test fit lives in `cv_grid_search`. |
| `logo.py`, `logo_aggregate.py` | **port** LOGO (and LOGI) into the module (M6), then adopt | LOGO is the project's robustness method, so it is first class: a CV scheme with one fold per group, a minimum group size, OOF predictions and per-group importances. Group-aware holdout with fallbacks (`get_group_holdout`) is a candidate to compare against `create_holdout_split`. |
| `feature_selection.py` (Boruta + 95 % null prefilter) | **port** into the module as its default feature-selection step (M7) | The module's todo lists feature selection as future work. Port the prefilter, shuffling, Float32 cast, `BorutaPy(RandomForest(max_depth=7), perc=85)` and the train/test column write. |
| `feature_importance.py`, `ogt/importances.py` | **adopt** module importances; add SHAP as an option | |
| `visualisation*.py`, `visualisation_functions.py`, `pca_plot.py` | **adopt** `Visualiser` where it matches; otherwise port the hexbin and PCA helpers | Case by case on look and feel; keep `styles/*.mplstyle`. |
| `ensemble_average.py`, `ensemble_features.py` (not in `rule all`) | **local**, revisit with downstream | |
| `ogt/*`, `gridded/experiment.py` | **local** | Gridded needs "train on pool X" support later; not in this refactor. |
| Per-script `log_config.py` (5 copies) | **port** `tee_log` into the module | |

### downstream_analysis (phase 5 only)

Keep working against the new training outputs by writing them in the **existing contracts** where cheap, or a thin adapter where not:

- sklearn estimators (pickles), `acc,real,pred` files, `selected_features/{train,test}` tables, LOGO metrics and importances schema,
  `fully_wrangled_metadata.csv` columns and `paths.yaml` patterns. Schemas: predictions `acc,real,pred`; LOGO metrics
  `feature,target,model,factor,r2,n_samples` (+ `mse,pcc,pval,comment`); importances `feature,importance` (+ `group` for LOGI);
  selected-feature tables `acc,target,<features>`; metadata `label~{t}` (null = unlabelled), `label~{t}_partition`, `bioproject`
  (null filled with `NA`), `domain`.
- `selected_features/{train,test}` is the only place the partition and the feature selection are encoded; the module's holdout and
  feature-subset outputs must either reproduce it or the loaders in `scripts/common/loaders.py` get one adapter.
- Moving downstream into the module is out of scope here (candidates, per the inventory: conformal, applicability domain, baselines,
  ensembles, `predict_unlabelled`, plotting helpers in `scripts/common`).

## 5. Module work packages (commits on `refactor/env-predictors-integration`)

Each is a small commit with tests; none depends on the cluster. Order is by what unblocks the workflows.

| # | Package | Why | Blocks |
|---|---|---|---|
| M0 | Make `setup_logging()` opt-in (not on import); relax the Python pin; add `tee_log(logfile)` | Double logging under Snakemake; 3.12 envs | all |
| M1 | Scalable species input: scan Parquet/CSV lazily into `SpeciesFeatureSet`; aggregate without `collect()`; column-chunked aggregation | Today `add_species_features` reads the whole table into numpy. The v2 tables (306,260 genomes, up to 8,610 columns) are what OOM-killed genome_spot. | aggregation |
| M2 | (done) Key the species table by taxonomy: accept a genome-accession to taxonomy map, rename the key, and **assert the map is 1:1** (error or explicit option if a species has several rows) | The module joins profiles to species features on `taxonomy`; the local table is keyed by genome accession. GlobDB is 1:1 today, so numbers do not change | aggregation |
| M3 | Aggregation parity and fixes: `presence_absence` (module vs local richness/total), `top_k_abundant`, weighted median, pseudocount parameter, uncommon-feature filter as a prevalence fraction (local: 5 % of genomes; module: null-count cutoff 10) | Case by case; keep the better of the two | aggregation |
| M4 | Model zoo: ridge, en, mlp, pipelines, normalised importances, sample weights | Training and downstream pickles | training |
| M5 | CV options: K-fold grid search + `cross_val_predict` OOF strategy alongside the predefined-folds strategy; OOF predictions (`acc,real,pred`), full metric set, best params as YAML | Keeps current workflow settings; downstream (conformal, hexbin, ensembles) needs the files | training |
| M6 | LOGO / LOGI schemes, minimum group size, per-group metrics and importances | The project's robustness method | training |
| M7 | Feature selection: `FeatureSelector` (Boruta, optional dependency, with the prefilter) writing a per-feature-set / label column list the CV step reads; shape-stable per-feature-set loader | Boruta becomes a module default; parallel jobs must not load the whole dataset | training |
| M8 | `cli.py`: one subcommand per step (`rank-features`, `aggregate`, `labels`, `holdout`, `grid-search`, `logo`, `importances`, `plots`) | Rules call these | all rules |
| M9 | Polars deprecations, CI on 3.12, tests on the repo's own slice fixtures | Hygiene | |
| M10 | Splits: `n_bins` default 10 for holdout and CV folds; replace the size-only post-pass of `_stratified_split` with a **bin-aware group assignment**: minimise per-bin deviation from the quota (sum over bins of ((test_b - quota_b)/sqrt(quota_b+1))^2, overshoot weighted x3 so training is never depleted), by greedy init + flip/swap hill-climbing with seeded restarts (30). Categorical labels use classes as bins; `grouping=None` keeps the current path. Tests: skewed label, few groups, determinism, empty/tiny bins. Then check the CV-fold code (`create_cv_folds`) for the same flaw | Prototype 2026-11-09, 20 seeds on the real metadata (bins with n>=20): worst-bin deviation from 0.20 was 0.164 / 0.103 / 0.133 (pH / temp / oxy) for the module and 0.014 / 0.027 / 0.057 bin-aware; worst single-bin test share 0.55 / 0.61 / 0.38 (module) vs 0.20 / 0.21 / 0.22; KS(test, train) on the label 0.102 / 0.112 / 0.259 vs 0.076 / 0.076 / 0.081. Cost: oxygen test fraction 0.17 (module 0.20) because 25 groups cannot hit both | holdout |
| M11 | Holdout/LOGO reporting: score by distance-to-train (nearest-neighbour Bray-Curtis) and bioproject-cluster bootstrap intervals | Oxygen has 25 bioprojects; a single low R2 hides that most of it comes from test samples with no near neighbour in train | reporting |

## 6. Phases and exit criteria

**Phase 0: spikes and parity harness** (this session or next; no cluster, no main-tree edits)
- `tests/parity/` in this worktree builds a tiny fixture (a few hundred samples of `data/filtered_relabund*.csv`, a matching slice of
  `globdb_species_map.csv`, a synthetic 50-column species feature table) and runs, side by side: local `taxonomic_features`,
  `sample_wise_features` (importable functions, with the `snakemake` global stubbed) versus the module. Exit: documented differences per
  method (P1 rank features, P2 each aggregation x weighting, P3 uncommon-feature filter).
- Spike: scan one feature set plus labels plus split without a full `Dataset` load (M7 feasibility).
- Spike: install the module into one pixi env (needs network, **USER**); confirm `python -m microbiome_ml.cli --help` works in the rule env.

**Phase 1: low-risk swaps** (no result changes expected)
- M0, M8 skeleton. Replace `log_config.py` copies, `get_metrics` copies, `model_zoo.py` copies (after M4), `taxonomic_features` rule.
- Exit: `snakemake -n` (dry run only) plans the same jobs in `data_wrangling` and `model_training` with `--config test_subset=true`.

**Phase 2: data_wrangling features and labels**
- M1, M2, M3, then the `sample_wise_features` rule calls `aggregate`; `split_data` calls `labels` + `holdout`.
- Exit: subset run (USER) reproduces the existing subset tables within the documented differences; genome_spot peak memory read with
  `tools/resource_history.py` and resources in `config.yaml` updated.

**Phase 3: model_training**
- M4, M5, M6, M7. Rules `cv_grid_search`, `logo`, `logo_aggregate` become CLI steps; importances and plots follow.
- Exit: subset run (USER) trains rf + ridge on the pinned feature sets with OOF predictions and LOGO metrics in the existing schemas.

**Phase 4: full retrain** (USER). Partitions change, so all downstream results are regenerated. Decide the model types to keep
(`docs/decisions.md` section 6) before launching ~1,150 combinations.

**Phase 5: downstream compatibility**
- Adapter or contract-preserving writers; then plan moving the analyses into the module (separate plan).

## 7. Documentation and conventions to honour

- Docs follow code: any rule, config key or output change updates `docs/analyses/*.md` or the READMEs in the same commit; new terms in
  `docs/terminology.md`. Add a short "microbiome_ml integration" section to `docs/running.md` in phase 1.
- Update `docs/context/{TODO,HISTORY,ARCHITECTURE,MEMORY}.md` at the first commit after the main-tree changes are merged (see section 2.5).
- Commit only when asked; stage only intended files; terse commit style.
- Agents never launch real runs; dry runs, `test_subset` checks and small trials only.

## 8. Open decisions (user)

Settled 2026-11-09: keep current CV settings as module options (not defaults); Boruta goes into the module; module work goes by branch + PR.
Dropped: the genome-to-species weighting question (the GlobDB map is 1:1, see M2).

1. ~~Bioproject holdout algorithm~~ settled 2026-11-09: the module's splitter and folds, `n_bins=10`, plus M10. Still to check in phase 3:
   whether the module's CV folds behave on the real bioproject groups (`strict`, fold profile); only the holdout was compared so far.
2. **Collaborator coordination:** PRs against `thepatientwait/microbiome-ml` `main`; whether R-Nurdiansyah reviews, and whether to split
   M0 (logging / Python pin) into its own early PR so the rest can rebase on it.

## 9. Oxygen: low bioproject count and diverse samples (known limitation)

Quick check 2026-11-09 (class-level `rank_relabund`, untuned RF 200 trees, one split, so indicative only): oxygen has 25 bioprojects and
38 % of its holdout test samples lie farther from any training sample than 90 % of a random split's test samples do (temp 40 %, pH 25 %).
Oxygen R2: 0.32 on the bioproject holdout vs 0.80 on a random holdout; 0.57 on test samples near training data vs 0.07 on far ones.
Mitigations, none of which changes the data: (1) report by distance-to-train and with bioproject-cluster bootstrap intervals (M11);
(2) the gridded-label augmentation experiment as the lever that adds coverage; (3) an optional similarity-aware holdout, clearly labelled as
interpolation across studies, never the default; (4) wider conformal intervals where the training data is sparse (already downstream).
Do not tune the split or model to raise this score.

## 10. Risks

- Sample-wise features change where M3 picks the module's behaviour over yours: intended, but the retrain must be treated as a new experiment, not a refactor check.
- Pickle compatibility across envs if sklearn versions diverge (keep one pin).
- The module's larger surface (Dataset bundle) may be heavier than a rule needs; mitigated by M7 and the Phase 0 spike.
- Network-only steps (pixi install, relock) stall the plan until the user runs them outside the sandbox.
- Editing the module or snakefiles while jobs are queued (known failure mode); pin commits for real runs.
