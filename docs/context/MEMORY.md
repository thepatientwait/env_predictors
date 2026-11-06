# Memory: gotchas, decisions, environment facts

Verified facts and lessons. Remove entries when they stop being true.

## Environment / cluster
- RULE (user, 2026-10-30): the agent does not run snakemake except to test code (dry runs, `test_subset`, small smoke tests). The user launches all real/cluster runs. Do not start or restart the species recompute or any training/downstream run.
- Sandbox (`mqyolo`) has no network and 8 CPUs / 32 GB; heavy jobs go through `mqsub` or the aqua snakemake profile
  (`--profile /home/n9985158/git/hpc_scripts/snakemake_configs/aqua`). User aliases: `serpent` (snakemake with the aqua profile), `snk`.
- Cluster job stdout/stderr: `~/qsub_logs/<YYYY-MM-DD>/<rule>.<jobid>/*.OU|.ER`. Snakemake rule logs: `<workflow>/logs/<rule>/`. Read the `.ER` file for tracebacks.
- Retries inside one PBS job do NOT raise that job's memory limit (only the first request counts), so an OOM-killed job
  fails identically on every attempt. Set the base `mem_mb` right in `config.yaml` (`rule_resources`).
- Pixi: `pixi install --all` needs network (run outside the sandbox). NEVER symlink several `.pixi/envs/<name>` to one directory:
  `install --all` then installs each env over the same directory and the last wins (this removed seaborn from `plots` on 2026-10-27).
  `~/.pixi/envs/geo` is shared with other projects.
- Snakemake 9.27 (no `from snakemake.script import snakemake` in scripts). Rules use `conda:` pointing at pixi env dirs.
- opencode history: `~/.local/share/opencode/opencode.db` (sqlite; `todo`, `session`, `part` tables; open read-only). `todo` keeps only the latest list per session; full history is in `part` rows with `"tool":"todowrite"`.

## Run status (read from the latest logs on 2026-11-06; re-check with the log protocol in AGENTS.md before relying on it)
- `data_wrangling`: species_v2 recompute is COMPLETE. Nested workflow 15,007/15,007 steps (log `2026-11-02T043203`, finished 06:41 on 2026-11-02); outer run `2026-10-30T104013` finished 07:12 with 29/29 steps (2 d 20 h). `outputs/features/species_v2/{nucleotide.csv (3.5 GB), genome_spot.csv (59.6 GB)}` exist. `species_features.use_version` in `data_wrangling/config.yaml` is still `v1`: next step is to flip it to `v2` and rerun `sample_wise_features`. No cluster jobs since 2026-11-02 (`~/qsub_logs`).
- `model_training` (`--config test_subset=true`, OLD v1 features): run `2026-10-30T170209` finished 641/641 steps on 2026-10-31 16:57 (24 h). It trained rank_relabund (phylum..genus) and ridge. `visualisation` (3x) and `visualisation_logi` (7x) failed transiently and were retried to success. Earlier run `2026-10-30T162512` (rf only) was superseded.
- `downstream_analysis` (`--config test_subset=true`): last run `2026-10-30T164909` (47 min) FAILED in `niche_samples` (variable `temp`, 3 attempts): `polars.ColumnNotFoundError: "real_or_pred"`. DIAGNOSED 2026-11-06 (not a code bug): the run started at 16:49 from the snakefile of db0ca00 (16:16); the snakefile was edited at 16:58 (246974b, 16:59) while the run was active. Cluster jobs re-parse the snakefile when they start; at 17:32 the new snakefile saw the `select_models` checkpoint outputs incomplete (`top_models_by_group.csv`, `model_types.csv` missing), so the input functions raised `IncompleteCheckpointException` and Snakemake handed the job the checkpoint's output (`best_strategy.csv`) in place of `pred_best` / `pred_alt` (the job's `--wait-for-files` list shows `best_strategy.csv` twice). Current snakefile: a dry run (`snakemake -n results/niche/tables/temp/models.csv --config test_subset=true`, target BEFORE `--config`) correctly plans `model_coverage` (27) -> `score_models` -> `select_models` -> `applicability_domain` -> `niche_samples`. `niche_samples.py` now fails with an explicit message when its input is not a predictions table. Rule: never edit the snakefile (or scripts) while a run has jobs queued; start the run from the committed snakefile.
- Not yet run: `select_models` with the new model types on the new training, `fig_*` rules listed in TODO, the full (non-subset) experiment.

## Workflow gotchas
- Species batches (data_wrangling): `nucleotide_counts` attempts have hung for the full PBS walltime (1/2/3 h, batch 51 failed all 3; ~12 kills overall) with the CPU work finished (~22 min cput, ~1.2 GB) and idle afterwards, cause unknown (suspects: slow /work reads, pool/polars hang at the end). `scripts/nucleotide_counts.py` now logs progress/stage timings, and on a stall (no genome done for `NUCLEOTIDE_COUNTS_STALL_MINUTES`, default 20, or table not written in that time) dumps the stack of the parent and every worker into the job log and exits 1 so the retry starts quickly. READ the stack in `logs/species_features/batch_N/nucleotide_counts.log` if it triggers.
- Cluster submission failed from inside the mqyolo/opencode sandbox (all three 2026-10-29 runs ran there: host cpu1n001, `/container_home` paths in tracebacks; whoever launched them) and probably works from a normal login shell. A `python3.9 -> /usr/bin/python3.11` symlink on PATH makes `mqsub_aqua` start (untested for real submission): the aqua profile calls `~/git/hpc_scripts/bin/mqsub_aqua` (`#!/usr/bin/env python3.9`), and python3.9 is missing in the sandbox, so every job submission fails (297 errors per batch within minutes; a run started from here burned retries and had to be killed 2026-10-29). Start/restart snakemake runs yourself (`serpent --keep-going <targets>` in tmux); the agent can do dry runs (`-n`) and read logs. Always use `--keep-going` for the species run: one failed batch otherwise ends the multi-day run.
- 2026-10-28: the user reran the SUBSET (`--config test_subset=true`) through `model_training` (old `sample` features, rf only; temp models included). Downstream must also use `--config test_subset=true`. The first downstream run reruns `select_models` (stale `top_models.csv`), then the DAG extends (checkpoint). The niche results from it are provisional (old features).
- `test_subset` must be identical in data_wrangling, model_training and downstream_analysis; otherwise downstream wants models that were not trained.
- `snakemake -n` evaluates checkpoint-dependent input functions against the EXISTING checkpoint outputs. A stale `results/model_selection/tables/top_models.csv`
  (e.g. lacking a target trained later) used to raise `KeyError`; now tolerated (880ad5c). A real run reruns `select_models` and re-evaluates.
- `downstream_analysis` fails/skips targets with no models: train `temp` (or restrict `workflow.targets`) first.
- Do not edit `species_features.smk` or `data_wrangling/config.yaml` while a species recompute runs (nested snakemake lacks `--rerun-triggers mtime`).
- Training with the current `sample` features is provisional: they predate the `sample_wise_features` join fix (782a2f4).
- Rules in `downstream_analysis` with "missing provenance/metadata" in a dry run are new rules that never ran; expected.

- WOA23 has no mixed layer depth product (its `DATA/` has only temperature, oxygen, salinity, nutrients ...); the MLD comes from WOA18 (`.../WOA18/DATA/mld/netcdf/A5B7/1.00/woa18_A5B7_M02<nn>_01.nc`, nn 00 annual, 01-12 months, 13-16 seasons). The MLD files live in `data/climatology/woa/woa18/mld`; `paths.yaml` and the snakefile agree since 2026-11-04 (the snakefile hardcodes these constants and does not read the `climatology` block of `paths.yaml`).
- MLD grid has no freshwater lakes (masked), 37 % of cells masked in total; `create_mixed_layer_mask` turns them into MLD=0 (surface only).

## Niche analysis
- Checkpoint outputs and new upstream rules were not planned for an up-to-date results directory (seen 2026-10-30: `model_coverage` and the new `select_models` outputs were skipped; a niche job then failed on a missing `top_models_by_group.csv`). Fixed by listing `top_models*.csv`, `model_types.csv` and the coverage tables in `rule all`; a plain `serpent --config test_subset=true` now plans model_coverage -> score_models -> select_models -> niche. Do not start a run from an OLDER snakefile revision while the results are in the new layout.
- Model types (`model_training/scripts/training/model_zoo.py`, copies in `scripts/analysis`, `scripts/gridded`, `downstream_analysis/scripts/common`; `tests/test_model_zoo.py` checks the copies agree): rf, gb, ridge, en, mlp. The scaled types are sklearn Pipelines (`impute`, `scale`, `model`); hyperparameters are written as `model__<name>`. `workflow.models` in model_training/config.yaml (full run: all five; shared `test_subset.models`: rf, ridge); downstream inherits. Subset timing on 3,600 samples x 155 features: ridge 5 s, en 38 s, mlp 9 s per grid search. The edge of a grid (ridge alpha) moves with the feature set (0.1 for genome_spot, 1000 for rank_relabund): wide grids are needed. rf-only analyses (applicability leaf support, the OGT models, Boruta) stay rf; leaf support is NaN for other types.
- `model_coverage` reads wide feature tables in 2,500-row windows (polars needs ~0.5 MB parse buffer per row for thousands of columns; one 6 GB, 6,100-column kegg table was OOM-killed at 33 GB when read at once). kegg takes ~6 min and ~19 GB; the rule requests 8 x base memory.
- Degenerate share (input check, unlabelled samples, temp, subset): phylum 0.9 %, class 1.1 %, order 1.6 %, genome_spot 1.5 %, nucleotide 1.8 %, eggnog 1.9 %, family 2.2 %, kegg 2.5 %, genus 4.3 %. `scoring.degenerate.max_share: 0.02` is a judgement call; kegg and family fall just outside.
- The niche model slots are `best` and `alt` (alt = top model of the other model group, taxonomy vs genome); variant names `best_*|alt_*`; columns `alt_*` in the species table belong to the alternative VARIANT. The `soft` filter is gone (half-widths are diagnostics, not weights).
- Results live in `downstream_analysis/results/niche/tables/<variable>/` (layout `results/<analysis>/{tables,figures}` since 2026-10-30; per-variable since 2026-10-28; `loso_niche.csv` and the range-model files sit directly in `results/niche/tables/`). Existing results were moved with `scripts/migrate_results_layout.py --apply` (reversible with `--reverse`).
- Envs: `tables` has polars/numpy/scipy only (no sklearn, pandas, statsmodels): use numpy/scipy (`common/niche.py` has BH, EB shrinkage, Huber, grouped folds). `predict` adds sklearn. No network to add packages.
- Test scripts without snakemake: `tests/harness.py` fakes the `snakemake` object (run_name must be `__main__`); `tests/smoke_niche.py analysis|figures [dir]` runs everything on the real inputs with a stand-in best model. Unit tests: `python tests/test_niche.py` (tables env).
- Degenerate predictions: identical values for >= 20 samples (genus model: 65.9 degC in ~2,800 samples with none of the selected genera). Detected generically, never for measured labels.
- `niche_uncertainty` perturbs predicted sample values with leave-one-bioproject-out residuals binned by predicted value; study resampling is a cluster bootstrap. Half-sample check (z_check.csv) can only validate the study part.
- `snakemake -n` with extra variables: `--configfile ../paths.shared.yaml ../model_training/config.yaml ../model_training/paths.yaml config.yaml paths.yaml extra.yaml` (extra.yaml deep-merges `downstream_analysis.niche.variables`).
- Domain class for BOTH niche sample models (best and alt) comes from the best model's applicability analysis (the alt model has none): an approximation, noted in `docs/analyses/niche.md`. Half-widths are not used.

## Decisions
- Figures are produced in `print` and duotone styles via the `{style}` wildcard; PNG for duotone.
- Logging via `params: logfile`, not `log:`.
- Species batches: one group job per genome; failures leave marker outputs so a failed batch keeps its tables.
- Temperature is a regular target (no longer an opt-in extra) since 528955d.
- Maps use pyproj + vendored Natural Earth (cartopy unavailable in the sandbox).

## Open questions
- Why the pickled model and a refit disagree on unlabelled samples (eggNOG oxygen r~0.76).
- Whether to keep the gb model for temperature.
