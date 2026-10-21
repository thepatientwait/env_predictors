# downstream_analysis

Final results, model comparison and publication endpoints. Runs after `model_training`
and only reads its outputs; nothing here trains a model.

## What it produces

| Endpoint | Path |
| --- | --- |
| Figures (PDF, SVG, PNG) | `results/figures/{model_selection, hexbin_top_models, hexbin_all_models, label_distributions, logo_by_factor}.*` |
| Publication tables (CSV + LaTeX booktabs) | `results/tables/publication/{model_performance, model_ranking, dataset_summary, logo_by_factor}.{csv,tex}` |
| Analysis tables | `results/tables/{inventory, test_metrics, logo_metrics, model_scores, best_strategy, top_models}.csv` |
| Provenance (git commit, config, SHA-256 of inputs and outputs) | `results/manifest/run_manifest.json` |

## Pipeline

```
inventory ─┬─ collect_test_metrics ─┐
           └─ collect_logo_metrics ─┴─ score_models ─ select_models ─┬─ fig_* (5 figures)
                                                                     ├─ publication_tables
                                                                     └─ run_manifest
```

- `inventory` schema-checks every upstream file and records feature counts.
- `collect_test_metrics` recomputes R², MAE, RMSE and Pearson r from the raw test
  predictions with bootstrap 95% CIs, and warns if R² differs from what `model_training` reported.
- `score_models`: combined score = mean(test R², mean LOGO R²). LOGO factors are averaged
  after the exclusions in `config.yaml` (`domain`; `organism` for oxygen, as in the old notebook).
  An optional feature-count penalty is off by default (`scoring.feature_penalty.enabled`).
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
snakemake -n                 # dry run
snakemake -c4                # everything
snakemake -c4 figures        # or: tables
```

## Not yet ported (see the migration plan in the repo history)

- Predictions on unlabelled samples (`predict_unlabelled`) and the figures that need them:
  predicted-label distributions, latitude vs oxygen, temperature by year, maps.
- Discussion material: feature-importance panels, per-feature maps and correlations.
- OGT vs sample temperature (needs `data_wrangling` to produce `ogt_preds.csv`).
- Supplementary comparison across all aggregate x weight combinations (needs the full grid trained).
