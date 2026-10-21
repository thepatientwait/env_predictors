# env_predictors

Snakemake/Python pipelines for training and evaluating machine-learning models that
predict environmental parameters (temperature, pH, oxygen, …) from metagenome-derived
features. Features are built from Sandpiper + GTDB/GlobDB annotations.

## Layout

| Directory | Purpose |
| --- | --- |
| `data_wrangling/` | Phase 1 — filter ecological metagenome samples and build representative feature sets (Sandpiper + GTDB/GlobDB). Rules: `ecological_samples`, `all_samples`, `ecoregions`, `ocean/land_annotations`, `kegg_features`, `sample_wise_features`, `taxonomic_features`, `split_data`. |
| `model_training/` | Phase 2 — feature selection, (LOGO) cross-validated grid search, ensembling, importances, PCA/diagnostic figures. Final results, model comparison and publication figures live in `downstream_analysis/`. |
| `downstream_analysis/` | Phase 3 — validate phase-2 outputs, build canonical summary tables/figures, write a provenance manifest with checksums. See `downstream_analysis/README.md`. |
| `melbourne/` | Standalone exploratory analysis of optimal growth temperature vs environmental temperature. |
| `helpers.py` | Shared helpers used across the pipelines. |
| `paths.shared.yaml` | Shared path configuration. |

Each pipeline directory carries its own `README.md`, `config.yaml`, `paths.yaml`,
`environment.yml` and `snakefile`.

## Running

From inside a pipeline directory:

```bash
snakemake -j 20 --use-conda
```

Configuration lives in `config.yaml` / `paths.yaml` (and `file_paths.yaml` for
`model_training`). Test fixtures are wired up via `test_config.json` and
`test_subworkflow_config.json`.

## Version control notes

- Large data, caches, model binaries, generated outputs and notebooks are
  deliberately **not** versioned — see `.gitignore`. Regenerate or fetch them
  from the original sources instead of committing them.
- `data_wrangling` previously lived as a standalone repository
  (github.com/thepatientwait/data_wrangling); it was folded into this repo. Its
  prior history is preserved in a `git bundle` outside this tree
  (`data_wrangling-history.bundle`).

## TODO

- [ ] Convert the analysis notebooks (`discussion_sandbox.ipynb`,
      `ogt_vs_sample_temp_analysis.ipynb`, `final_results_sandbox.ipynb`,
      `data_wrangling/data_wrangling.ipynb`, `model_training/*_sandbox.ipynb`)
      into scripted rules in the `downstream_analysis` pipeline so results are
      reproducible from `snakemake` rather than from one-off notebook runs.
      Notebooks are currently untracked (`.gitignore`d) because of their size.
