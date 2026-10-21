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
`pixi.toml` and `snakefile`.

## Environments and running

Each pipeline directory has a `pixi.toml` (and, once solved, a committed `pixi.lock`). The
`default` environment is the Snakemake driver; every group of similar rules has its own
environment (`[feature.*]` tables, and `env("<name>")` in the snakefile). Snakemake 9 has no
native pixi support, but its `conda:` directive accepts an existing environment directory, so
rules point straight at `.pixi/envs/<name>`.

One-off setup per pipeline directory (needs network):

```bash
pixi install --all          # solves, writes pixi.lock, creates .pixi/envs/*
```

Run from inside a pipeline directory (`profiles/default/` turns on `--use-conda`):

```bash
pixi run --frozen snakemake -c8
# alias for ~/.alias:  alias snk='pixi run --frozen snakemake'
```

Notes: conda must be reachable, because Snakemake activates rule environments with conda's
`activate` (`pixi.toml` prepends `/mnt/weka/pkg/cmr/sw/conda/condabin` to `PATH`). If pixi keeps
environments elsewhere (`detached-environments`), pass `--config pixi_envs_dir=/path/to/envs`.
Lockfiles are marked as generated in `.gitattributes` and collapse in diffs.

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
