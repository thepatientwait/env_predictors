# TODO (single source of truth; mirror the in-session todo list here)

Last consolidated: 2026-10-28 (niche expansion added the same day) (merged from 19 todo snapshots of the "env-pred 2.0" session, 2026-10-20..26, plus the
2026-10-27 and 2026-10-28 sessions). Status: `[ ]` open, `[~]` in progress / waiting, `[x]` done recently.
Owner `USER` = needs network, a decision, or an action outside the sandbox.

## High

- [~] Visualisation OOM fix: `mem_mb` 2000 committed (d57d1f6). Rerun `serpent --rerun-triggers mtime --keep-going` in
      `model_training/` (add `--config test_subset=true` for the subset); check `~/qsub_logs/<date>/` for remaining `cgroup/OOM`. (USER runs)
- [~] **Realised niche (temperature) expansion is coded and smoke-tested, not run on real inputs.** model_training subset rerun done 2026-10-28; USER runs downstream
      `--config test_subset=true` next (select_models reruns first) (the niche reads the strongest temp model and `results/applicability/temp.csv`). Then:
      (1) check `results/niche/temp/z_check.csv` / figure `niche_uncertainty` panel D: if SD(z) > 1 set `niche.uncertainty.se_inflation`;
      (2) read `variant_summary.csv` / `niche_filtering`: does best vs tax (circularity) or the strict/soft filter change the niches? pick `headline`;
      (3) check `call_comparison.csv` and `calibration_models.csv` (which offset model wins, how many calls change);
      (4) look at `niche_enrichment` and `trait_associations.csv`, drop analyses that turn out unreliable; (5) range models run by default now (heavy, mqsub).
- [ ] Niche follow-ups: oxygen / pH realised niches (enable `niche.variables.oxy|ph` with `fundamental: false`; sample table, niches, intervals and validation
      run, but there are no figures for them yet: generalise `fig_niche_filtering|uncertainty|reliability` over variables); oxygen needs the
      facultative/aerotolerant definition and the Zenodo labels for any fundamental comparison. Prediction errors in the bootstrap are drawn independently per
      sample (study-shared errors not captured). Regression dilution of the offset model (calibrated on measured optima, applied to predicted ones) is not corrected.
- [~] Species-feature recompute (`data_wrangling`, output `outputs/features/species_v2/`): 35/62 batches done; USER: relaunch `serpent --keep-going <species_v2/nucleotide.csv> <species_v2/genome_spot.csv>` from data_wrangling/ (27 left, incl. batch 51); check `python scripts/batch_monitor.py`, failed batches in `logs/dispatch/*.json`; then: When done:
      set `species_features.use_version: v1 -> v2` in `data_wrangling/config.yaml`, rerun `sample_wise_features`, then redo
      training and downstream. All current results are provisional (old features, rf only).
- [ ] Temperature target: train temp models for the full experiment (5 test results exist for the subset), decide on keeping
      the gb model, add other model types (gb, en, mlp) so ensembles/group comparisons use them.
- [ ] Run the new `fig_*` rules through snakemake for real (they were drawn with a stand-in script): `fig_ensemble`,
      `fig_ensemble_predictions`, `fig_feature_ensemble`, `fig_group_models`, `fig_tail_models`, `fig_distance_conformal`,
      `fig_conformal_bins`. Real run will rerun `select_models` first (its `top_models.csv` is stale, dated 2026-10-22).
- [ ] Pickle-vs-refit disagreement on unlabelled samples (eggNOG oxygen r~0.76; yaml params == pickle params, cause unknown).
      Consider deterministic seeds / retraining.

## Medium

- [ ] OGT: rerun figures with KEGG/eggNOG sets, check `ogt_detail` layout fix; `data_wrangling` must produce `ogt_preds.csv`
      for OGT-vs-sample-temperature (no rule, `ogt.py` stale, GTDB vs GlobDB keys, lossy species join); use GlobDB cluster
      dictionaries to recover OGT labels.
- [ ] Realised-range models: now in the default targets (breadth added, figure `niche_range_models`); KEGG/eggNOG were OOM-killed earlier, script is leaner: watch memory.
- [ ] Oxygen: low-end follow-up (hypoxic-habitat covariate or more low-oxygen studies); paper data from Zenodo (USER, needs
      network; see `docs/analysis_steps.md` section 11), oxygen labels, facultative/aerotolerant definition, oxygen realised ranges.
- [ ] Conformal extras: locally-weighted intervals (tree spread), covariate-shift-weighted calibration for unlabelled
      predictions, conformal for OGT.
- [ ] Publication analyses remaining: SHAP/permutation, learning curves, label-noise ceiling, PERMANOVA.
- [ ] Feature-importance panels (enable `importances` rule for the subset, port discussion figure); discussion per-feature
      maps and correlation grids.
- [ ] USER: confirm `pixi install --all` in all three workflows; re-lock and commit lockfiles (downstream lock last changed 2026-10-21).
- [ ] Group-model comparison on more groups once more organisms/biomes have >= 4 labelled bioprojects (analysis_steps 7c).

## Low

- [ ] All aggregate x weight supplement figure (needs the full 5x18 grid trained).
- [ ] Prediction caveats (shrinkage to the mean, population mismatch) in figure captions (README already has them).
- [ ] Test the downstream environment in a clean env (add cartopy); fix PRJEB74305 coordinates upstream in `data_wrangling`;
      Antarctica polygon seam in maps; `comparison_samples` (human gut/wastewater): path typo in `paths.shared.yaml`, rewire the rule.
- [ ] Convert the analysis notebooks into scripted rules (top-level README TODO).

## Done recently (details in HISTORY.md)

- [x] 2026-10-28 Niche expansion: strongest-vs-taxonomic sample model, degenerate/strict/soft filters, bootstrap intervals, calibrated offset + FDR calls, validation, enrichment, breadth, 7 new figures + 4 tables (commits fdd651e..).
- [x] 2026-10-28 Dry-run `KeyError: 'temp'` in `fig_importances` (stale `top_models.csv`) fixed, 880ad5c.
- [x] 2026-10-26 Sample-overlap check, evaluation harness, ensembles, group-specific models, tail-weighted training, binned conformal, support filter.
