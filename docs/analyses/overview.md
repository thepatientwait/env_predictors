# Analyses: overview

One file per analysis in this directory (`docs/analysis_steps.md` is now only an index). Terms:
`docs/terminology.md`. Rule: when a pipeline step, rule, config key, output or statistical method changes, update its file in the same commit.

| analysis | file | purpose | feeds |
| --- | --- | --- | --- |
| running the workflows | `docs/running.md` | layout, `--config` switches, logs, species batches | |
| features, labels, model training | `analyses/features_and_models.md` | sample- and species-wise features, labels, model types (rf, gb, ridge, en, mlp) | everything |
| model selection | `analyses/model_selection.md` | score models, exclude degenerate ones, pick the top model per target and group, compare model types | all downstream analyses |
| conformal prediction | `analyses/conformal.md` | prediction intervals for new studies | applicability, predictions |
| applicability domain | `analyses/applicability.md` | which unlabelled samples a model can predict; distance-based intervals | niche (domain classes), predictions |
| predictions for unlabelled samples | `analyses/predictions.md` | model predictions for all samples; maps and trends | niche (sample values) |
| ensembles (sample- and feature-level) | `analyses/ensembles.md` | combining models; the evaluation harness | predictions |
| group-specific models | `analyses/group_models.md` | specific versus general models | predictions |
| tail-aware training (oxygen) | `analyses/tail_models.md` | weighting and two-stage models for the oxygen tails | predictions |
| species-level models (OGT, KEGG / eggNOG) | `analyses/species_models.md` | growth temperature (fundamental niche) with annotation features | niche |
| open decisions | `docs/decisions.md` | the questions that need your choice, the figure panels that inform them | |
| realised niche | `analyses/niche.md` | where species occur versus what their genomes imply | enrichment, range models |
| realised range from the genome | `analyses/range_models.md` | does the genome carry the realised range? | niche |

How they link: `model_training` trains sample models and species-level (OGT) models. `model_selection` scores them and picks the top model per target
and per group. The top models predict every unlabelled sample (`predictions`), and their applicability domain classifies the predictions. The niche
analysis combines the sample values (best and alternative model), the domain classes and the OGT-based fundamental niche into per-species realised
niches, deviation flags and enrichment results.

## Planned and pending (moved from `analysis_steps.md`; the task list is `docs/context/TODO.md`)

* **Re-run after the sample-wise recompute**, with temperature and other model types (gb, elastic net, mlp) included; ensembles and group
  comparisons then use all of them as members.
* **Habitat covariates for the oxygen tail** (depth, ecosystem/ENVO terms) as extra model inputs, tested in the harness against the tail strata.
* Group-model comparison on more groups once more organisms/biomes have >= 4 labelled bioprojects.

* Recompute everything after the `sample_wise_features` fix and (optionally) with `use_version: v2` species tables.
* Realised ranges for oxygen (needs a taxonomic oxygen model for species occurrence) and the paper's COG/KO subset; oxygen labels from Koldaeva & Szollosi (bioRxiv 10.64898/2026.06.29.735159).
  Data: Zenodo 10.5281/zenodo.21018005 (`data_aerob.tar.gz` 6.5 GB, `data_ogt.tar.gz` 5.6 GB,
  `data_preparation.tar.gz` 0.3 GB with the GTDB metadata; the sandbox has no network, so these must be downloaded
  outside it, e.g. `wget https://zenodo.org/api/records/21018005/files/data_aerob.tar.gz/content`).
  Code: github.com/oist/phenotype_prediction. The paper's labels are binary (oxygen use), so facultative / aerotolerant
  classes have to come from the genome-predicted aerobe probability plus the realised oxygen distribution.
