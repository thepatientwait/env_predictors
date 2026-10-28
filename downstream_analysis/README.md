# downstream_analysis

Final results, model comparison and publication endpoints. Runs after `model_training`
and only reads its outputs; nothing here trains a model.

## What it produces

| Endpoint | Path |
| --- | --- |
| Figures: `print` (PDF, SVG, PNG) and `duotone` (slides, PNG) | `results/figures/<style>/{model_selection, hexbin_top_models, hexbin_all_models, label_distributions, logo_by_factor, prediction_distributions, latitude_relationship, temporal_trend, prediction_maps}.*` |
| Publication tables (CSV + LaTeX booktabs) | `results/tables/publication/{model_performance, model_ranking, dataset_summary, logo_by_factor, prediction_summary, latitude_stats, temporal_trend}.{csv,tex}` |
| Predictions for unlabelled samples | `results/predictions/<feature_type>/<sub_type>~<target>~<model>.csv` (`acc, value, real_or_pred`) |
| Analysis tables | `results/tables/{inventory, test_metrics, logo_metrics, model_scores, best_strategy, top_models}.csv` |
| Provenance (git commit, config, SHA-256 of inputs and outputs) | `results/manifest/run_manifest.json` |

## Pipeline

```
inventory ─┬─ collect_test_metrics ─┐
           └─ collect_logo_metrics ─┴─ score_models ─ select_models ─┬─ fig_* (5 figures)
                                                                     ├─ publication_tables
                                                                     ├─ predict_unlabelled (top models only) ─ fig_prediction_distributions,
                                                                     │                                          fig_latitude_relationship, fig_temporal_trend
                                                                     └─ run_manifest
```

- `inventory` schema-checks every upstream file and records feature counts.
- `collect_test_metrics` recomputes R², MAE, RMSE and Pearson r from the raw test
  predictions with bootstrap 95% CIs, and warns if R² differs from what `model_training` reported.
- `score_models`: combined score = mean(test R², mean LOGO R²). LOGO factors are averaged
  after the exclusions in `config.yaml` (`domain`; `organism` for oxygen, as in the old notebook).
  An optional feature-count penalty is off by default (`scoring.feature_penalty.enabled`).
- `predict_unlabelled`: refits the selected model (same hyper-parameters) on all labelled
  samples and predicts every unlabelled one, reading only the selected feature columns of the
  multi-GB sample table. `select_models` is a checkpoint, so only the top model of each target
  is predicted. It logs the correlation with the train-only pickle as a sanity check.
- `select_models`: best (aggregate, weight) per feature type, then the top model per target
  (`scoring.top_model_exclude_feature_types`, empty by default so eggNOG competes).

## Configuration

Targets, group factors and feature sets are inherited from `../model_training/config.yaml`
(override under `downstream_analysis.workflow`), and upstream file patterns come from
`../model_training/paths.yaml`, so both workflows describe the same experiment. Only the
models, scoring, statistics and figure settings live in `config.yaml`.

Figures use `styles/publication.mplstyle` (85 mm / 180 mm column widths, Okabe-Ito colours).

## Run

```bash
cd downstream_analysis
snk -n                 # dry run   (snk = pixi run --frozen snakemake, see top-level README)
snk -c4                # everything
snk -c4 figures        # or: tables
```

## Maps

Maps use `scripts/common/maps.py` (pyproj Robinson projection and the vendored Natural Earth 110m land
layer in `assets/natural_earth/`, public domain), so they need neither cartopy nor network access.

## Styles and train CV

- Every figure is built once per style (`results/figures/<style>/<name>.<ext>`, one job per file).
  Styles, widths and formats are set under `visualization.styles` in `config.yaml`; colours the scripts
  choose themselves come from the theme dict in `scripts/common/plotting.py`.
- "Train (10-fold CV)" comes from `model_training/grid_search/*.csv` (random k-fold on the training
  partition; hyper-parameters were tuned on the same data). It is shown next to test and LOGO but is
  **not** part of the score. The gap between it and Test/LOGO is the cost of group structure (samples
  from the same bioproject are not independent).

## Conformal prediction (what the intervals mean)

`conformal_coverage` turns prediction errors into prediction intervals with a *guaranteed* coverage
(split conformal prediction): take the absolute errors `|y - yhat|` on a calibration set, let `q` be their
`ceil((n+1)*0.9)`-th smallest value, and report `yhat +- q`. Then 90 % of new samples fall inside the
interval **provided they behave like the calibration samples** (exchangeability). That proviso is the point:

| calibration residuals | evaluated on | what it shows |
| --- | --- | --- |
| random 10-fold CV | test partition / unseen bioprojects | random CV is over-optimistic: intervals under-cover |
| per-domain quantiles (Mondrian) | test | does conditioning on domain help? |
| leave-one-group-out (LOGO) | unseen groups, test | group-aware calibration restores coverage (wider intervals) |

The table is `results/tables/conformal_coverage.csv` (levels 0.8/0.9/0.95); `fig_conformal` plots coverage
and width at the headline level. Interval width is also a second, more honest ranking of feature sets than
R2. Not implemented yet: locally-weighted intervals (width scaled by the forest's tree spread) and
covariate-shift-weighted calibration for the unlabelled-sample predictions.

## More analyses

- **Validation ladder** (`validation_ladder`): R2 under random CV -> grouped test split -> LOGO per factor, with
  metadata-only baselines (`baselines`: mean, domain/organism means, random forest on lat/lon/depth). Oxygen
  shows why: a geography-only forest reaches R2 ~0.37 on the grouped test split but ~0 under leave-one-bioproject-out.
- **Error analysis** (`error_analysis`): leave-one-bioproject-out residuals vs domain, latitude, depth, year.
- **Gridded labels** (`gridded_experiments`, `gridded_agreement`; needs `workflow.gridded: true` and
  `model_training/results/gridded/*`): effect of training on climatology/model labels, and how well those labels
  agree with measurements.
- **Niche analysis** (`workflow.niche: true`; temperature also needs the OGT outputs of `model_training`; full description in
  `docs/analysis_steps.md` section 8). Results are written per variable to `results/niche/<variable>/` (`niche.variables` in `config.yaml`;
  temperature is the only variable switched on, oxygen and pH can be added with `fundamental: false`).
  `niche_samples` builds the sample table (strongest model `best` and the genus-abundance model `tax`, degenerate-prediction and
  applicability-domain flags); `realised_niche` the abundance-weighted niche of every species for every variant (`best|tax` x
  `none|artefact|strict|soft`) and the genome-based niche; `niche_uncertainty` bootstrap intervals (studies + sample prediction error);
  `niche_calibration` the cross-validated expected offset and the FDR-controlled disagreement calls; `niche_validation`,
  `niche_enrichment` and the `realised_range_models` the checks and follow-ups. Figures: `niche`, `niche_calibration`,
  `niche_filtering`, `niche_uncertainty`, `niche_reliability`, `niche_breadth`, `niche_enrichment`, `niche_range_models`; tables
  `niche_disagreements`, `niche_calibration`, `niche_variants`, `niche_enrichment`. `loso_niche` removes each species from its own samples
  and re-predicts (taxonomic model) as a circularity check. Quick test of the scripts without snakemake: `tests/smoke_niche.py`.

## Caveats for interpreting the prediction figures

- Predictions for unlabelled samples are extrapolations: they are shrunk towards the training
  mean (e.g. marine pH) and a random forest cannot predict outside the measured range.
- The unlabelled set is a different population (mostly terrestrial) from the labelled one, so the
  "measured" and "predicted" curves are not expected to match; the figures are descriptive.
- Samples with impossible coordinates (|lat| > 90 or |lon| > 180, 25 samples from PRJEB74305)
  are treated as missing in the latitude analysis.

## Not yet ported

- XX
- Discussion material: feature-importance panels, per-feature maps and correlations.
- OGT vs sample temperature (needs `data_wrangling` to produce `ogt_preds.csv`).
- Supplementary comparison across all aggregate x weight combinations (needs the full grid trained).
