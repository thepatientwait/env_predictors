# TODO (single source of truth; mirror the in-session todo list here)

Last consolidated: 2026-11-06 from the latest snakemake logs (see MEMORY.md 'Run status'); earlier: 2026-10-30 (niche expansion 2026-10-28, niche rework 2026-10-30) (merged from 19 todo snapshots of the "env-pred 2.0" session, 2026-10-20..26, plus the
2026-10-27 and 2026-10-28 sessions). Status: `[ ]` open, `[~]` in progress / waiting, `[x]` done recently.
Owner `USER` = needs network, a decision, or an action outside the sandbox.

## High

- [x] Visualisation OOM fix: `mem_mb` 2000 (d57d1f6); the subset `model_training` run of 2026-10-30/31 completed 641/641 (3 `visualisation` and 7 `visualisation_logi` jobs failed once and were retried to success). Check `~/qsub_logs/<date>/` after the next full run.
- [x] 2026-11-06 `niche_samples` failure of 2026-10-30 diagnosed: the snakefile was edited during the run (checkpoint placeholder inputs), not a code bug; a dry run with the current snakefile plans the whole chain correctly (MEMORY 'Run status'). USER: rerun `downstream_analysis` from the committed snakefile and do not edit it while jobs are queued.
- [~] **Niche rework 2026-10-30** is coded, smoke-tested and dry-run clean. Sequence (USER runs, `test_subset` everywhere): (1) DONE: `model_training --config test_subset=true` trained rank_relabund (phylum..genus) + ridge on the OLD v1 features (finished 2026-10-31); (2) `downstream_analysis`: `serpent --keep-going --config test_subset=true` (cancel any job queued from an older snakefile first; do not edit the snakefile during the run). Then check:
      `results/model_selection/tables/model_scores.csv` (`degenerate_share`, `excluded_degenerate`) and the log of `score_models` (which models are excluded at 2 %);
      `results/niche/tables/temp/models.csv` (best vs alt); `degenerate_diagnostic.csv`; `call_sensitivity.csv`; `regression_dilution.csv`; `z_check.csv` (if SD(z) > 1 set `niche.uncertainty.se_inflation`);
      `variant_summary.csv` / figure `niche_filtering` (do best vs alt or the strict filter change the niches? pick `headline`); `call_comparison.csv`; `niche_enrichment`.
- [ ] DECIDE (niche calibration): the flag rule marks 2 of 36,006 species vs 4,431 legacy because BH over 36,006 tests meets a denominator whose tau absorbs the population scatter (`call_sensitivity.csv`, `docs/analyses/niche.md` section 4). Choose the question ("colder than typical" vs "outlier from typical scatter"), then rule, FDR scope, or tau definition. Also decide whether the flags use the regression-calibrated offset (`regression_dilution.csv`: slope -0.33 vs -0.13).
- [ ] Review `scoring.degenerate.max_share` (0.02) once all ranks are scored; consider a feature-coverage criterion beyond identical rows.
- [ ] Review `docs/terminology.md` (agent draft) together with the agent, then rename old terms in code (`call`, `tax`, `disagrees`); user postponed this 2026-10-30.
- [ ] DECISIONS: `docs/decisions.md` lists each open decision with the figure panels that inform it (flag question, regression-calibrated offset, degenerate cut-off, headline variant, SE inflation, which model types to keep).
- [ ] Decide whether publication tables should also move into per-analysis folders (now together in `results/publication/tables`).
- [ ] Niche follow-ups: oxygen / pH realised niches (enable `niche.variables.oxy|ph` with `fundamental: false`; sample table, niches, intervals and validation
      run, but there are no figures for them yet: generalise `fig_niche_filtering|uncertainty|reliability` over variables); oxygen needs the
      facultative/aerotolerant definition and the Zenodo labels for any fundamental comparison. Prediction errors in the bootstrap are drawn independently per
      sample (study-shared errors not captured). Regression dilution of the offset model (calibrated on measured optima, applied to predicted ones) is not corrected.
- [~] **genome_spot sample-wise OOM (2026-11-09)**: fix written (`species_parquet` rule + Parquet reader, see MEMORY 'Run status'), not yet run. USER: `serpent --config test_subset=true` in `data_wrangling/` (builds `species_v2/parquet/{nucleotide,genome_spot}`, ~25 min each, then the 4 sample-wise jobs); afterwards read the genome_spot peak with `tools/resource_history.py` and update `mb_per_column` / `minutes`; re-run `model_training` / `downstream_analysis` on the v2 subset.
- [~] **Species features v2 are DONE and verified (2026-11-02; checked 2026-11-06)**: 306,260 genomes in both tables, no duplicates, no failed batches. `species_features.use_version` is set to `v2` in the working tree (UNCOMMITTED: commit when you start the run). Dry runs 2026-11-06: `data_wrangling` full = 72 `sample_wise_features` jobs (4 feature types x 18; ALL predate the join fix, v2 only changes nucleotide / genome_spot), each 50 GB / 8 h at attempt 1 (x2 per retry); `--config test_subset=true` = 4 jobs (genome_spot job requests 116 GB `disk`, ignored by mqsub; read 60 GB). Order: (1) `serpent --config test_subset=true` in `data_wrangling/` (watch genome_spot memory/time; raise `rule_resources.sample_wise_features.mem_mb` in config.yaml if it OOMs), (2) the same subset through `model_training` and `downstream_analysis` to compare v1 vs v2, (3) the full `data_wrangling`, then full `model_training` (~1,150 model combinations: 77 feature sets x 3 targets x 5 types; consider dropping gb / en / mlp first, docs/decisions.md section 6) and `downstream_analysis`. Fixed 2026-11-06: `data_wrangling --config test_subset=true` failed (pinned `rank_relabund` is a list, the snakefile wrapped it in another list).
- [~] Temperature target / model types: ridge, en, mlp and gb are implemented (`model_zoo.py`; full run trains all five, subset rf + ridge). Run the full experiment, read `model_types.csv` and the `model_selection` figure, then decide which types to keep (`docs/decisions.md` section 6).
- [ ] Run the new `fig_*` rules through snakemake for real (they were drawn with a stand-in script): `fig_ensemble`,
      `fig_ensemble_predictions`, `fig_feature_ensemble`, `fig_group_models`, `fig_tail_models`, `fig_distance_conformal`,
      `fig_conformal_bins`. Real run will rerun `select_models` first (its `top_models.csv` is stale, dated 2026-10-22).
- [ ] Pickle-vs-refit disagreement on unlabelled samples (eggNOG oxygen r~0.76; yaml params == pickle params, cause unknown).
      Consider deterministic seeds / retraining.

- [ ] **DECIDE before the full run: feature selection on the v2 `genome_spot` table** (8,610 columns, ~194 GB / ~45 h per job x 54 jobs, at the 48 h queue limit; see MEMORY 'Resources'). Options: prefilter columns (variance, correlation, or a quick importance screen) before Boruta; select once on one aggregation and reuse the columns for the other 17 sub-types; or drop the amino-acid k-mers from the Boruta input. Resource requests are now per job (`rule_resources.job_resources`, `sample_wise_features`); after the v2 subset runs, recompute the v2 coefficients with `tools/resource_history.py`.

## Medium

- [ ] OGT: rerun figures with KEGG/eggNOG sets, check `ogt_detail` layout fix; `data_wrangling` must produce `ogt_preds.csv`
      for OGT-vs-sample-temperature (no rule, `ogt.py` stale, GTDB vs GlobDB keys, lossy species join); use GlobDB cluster
      dictionaries to recover OGT labels.
- [ ] Realised-range models: now in the default targets (breadth added, figure `niche_range_models`); KEGG/eggNOG were OOM-killed earlier, script is leaner: watch memory.
- [ ] Oxygen: low-end follow-up (hypoxic-habitat covariate or more low-oxygen studies); paper data from Zenodo (USER, needs
      network; see `docs/analyses/overview.md`, section "Planned and pending"), oxygen labels, facultative/aerotolerant definition, oxygen realised ranges.
- [ ] Conformal extras: locally-weighted intervals (tree spread), covariate-shift-weighted calibration for unlabelled
      predictions, conformal for OGT.
- [ ] Publication analyses remaining: SHAP/permutation, learning curves, label-noise ceiling, PERMANOVA.
- [ ] Feature-importance panels (enable `importances` rule for the subset, port discussion figure); discussion per-feature
      maps and correlation grids.
- [ ] USER: confirm `pixi install --all` in all three workflows; re-lock and commit lockfiles (downstream lock last changed 2026-10-21).
- [ ] Group-model comparison on more groups once more organisms/biomes have >= 4 labelled bioprojects (`docs/analyses/overview.md`).

## Low

- [ ] All aggregate x weight supplement figure (needs the full 5x18 grid trained).
- [ ] Prediction caveats (shrinkage to the mean, population mismatch) in figure captions (README already has them).
- [ ] Test the downstream environment in a clean env (add cartopy); fix PRJEB74305 coordinates upstream in `data_wrangling`;
      Antarctica polygon seam in maps; `comparison_samples` (human gut/wastewater): path typo in `paths.shared.yaml`, rewire the rule.
- [ ] Convert the analysis notebooks into scripted rules (top-level README TODO).

## Done recently (details in HISTORY.md)

- [x] 2026-12-04 OIST duotone density figures now match the model-training `inferno_r` subrange; refreshed `hexbin_top_models`, `niche`, and `niche_uncertainty`, restored `viridis` for the applicability feature space, changed the validation ladder to a dot plot with fixed tick labels, no horizontal lines, and a correct all-ranks taxonomy label, and colored label distributions by domain.
- [x] 2026-11-02 Standalone `mixed_layer.py` (`in_mixed_layer`, `download_woa_mld`), tested; USER: run `python scripts/mixed_layer.py download <dir>` once outside the sandbox if the WOA18 files are needed elsewhere. 2026-11-04: `paths.yaml` climatology paths (`mld_mask`, `woa_do`, `woa_temp`) corrected to the on-disk `woa/woa18/mld`, `woa/woa23/{do,temp}`.
- [x] 2026-10-30 Niche rework: alt model = top model of the other model group, soft filter removed, degenerate-share model selection (`model_coverage`), call sensitivity, regression-dilution check, degenerate diagnostic, results layout `results/<analysis>/{tables,figures}`, docs `docs/analyses/*` and `docs/terminology.md`.
- [x] 2026-10-28 Niche expansion: strongest-vs-taxonomic sample model, degenerate/strict/soft filters, bootstrap intervals, calibrated offset + FDR calls, validation, enrichment, breadth, 7 new figures + 4 tables (commits fdd651e..).
- [x] 2026-10-28 Dry-run `KeyError: 'temp'` in `fig_importances` (stale `top_models.csv`) fixed, 880ad5c.
- [x] 2026-10-26 Sample-overlap check, evaluation harness, ensembles, group-specific models, tail-weighted training, binned conformal, support filter.
