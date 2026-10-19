# downstream_analysis

Phase-1 downstream workflow that runs after model_training.

## Scope (phase 1)

- Validate required upstream model_training outputs.
- Build canonical downstream summary tables.
- Build two canonical figures:
  - test vs LOGO scatter for top models
  - OGT vs sample temperature scatter (when OGT data is available)
- Write a run manifest with provenance and file checksums.

## Run

From this directory:

```bash
snakemake -j 20 --use-conda
```

To require OGT input, set `downstream_analysis.workflow.require_ogt: true` in config.
