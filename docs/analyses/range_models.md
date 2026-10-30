# Realised temperature range predicted from the genome

`realised_range_models` (part of the niche pipeline, `docs/analyses/niche.md`).

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).


`realised_range_models` (in the default targets; `snakemake results/niche/tables/range_models_metrics.csv` runs it alone, config `niche.range_models`).
Question: does the genome carry the information that determines where a species is found, or only its lab optimum?
* **Targets**: realised q05 / q50 / q95 and the breadth q95 - q05 of each well supported species (>= 20 samples, >= 3 bioprojects), headline
  variant of `docs/analyses/niche.md`.
* **Predictors** (one genome per species string): `genome_spot_nucleotide`, plus KEGG and eggNOG tables for the
  supported species (`niche_annotation_table`; features present in < 1 % of species dropped; an optional
  `annotation_subsets` list restricts them, e.g. to the COG/KO subset selected in the bioRxiv paper).
* **Validation**: family-grouped 5-fold CV. Reference models: taxonomy-only (nearest rank with training members) and
  `fundamental_niche_only` (linear fit of the realised value on the genome-predicted Topt, Tmin and Tmax: how far the fundamental
  niche alone explains the realised one). Figure `niche_range_models`; switch off with `niche.range_models.enabled: false`.
* **Outputs**: `results/niche/tables/range_models_metrics.csv`, `..._cv_predictions.csv`, and
  `predicted_realised_ranges.csv` (every species with a genome: predicted q05/q50/q95, ready to use in other projects).
* **Interpretation**: if the genome models beat both references, the derived ranges are genomically supported, not
  just a property of where samples happened to be taken.
