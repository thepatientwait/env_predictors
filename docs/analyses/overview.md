# Analyses: overview

One file per analysis in this directory. Files not yet moved still live in `docs/analysis_steps.md` (section numbers below). Terms:
`docs/terminology.md`. Rule: when a pipeline step, rule, config key, output or statistical method changes, update its file in the same commit.

| analysis | file | purpose | feeds |
| --- | --- | --- | --- |
| features, labels, training | `analysis_steps.md` sections 1 to 3 | sample- and species-wise features, labels, models | everything |
| model selection | `analyses/model_selection.md` | score models, exclude degenerate ones, pick the top model per target and group | all downstream analyses |
| conformal prediction | `analysis_steps.md` section 5 | prediction intervals for new studies | applicability, predictions |
| applicability domain | `analysis_steps.md` section 6 | which unlabelled samples a model can predict | niche (domain classes), predictions |
| predictions for unlabelled samples | `analysis_steps.md` section 7 | model predictions for all samples; maps and trends | niche (sample values) |
| ensembles, group models, tail models | `analysis_steps.md` section 7b | combining models; specific vs general models | predictions |
| realised niche | `analyses/niche.md` | where species occur versus what their genomes imply | enrichment, range models |
| species-level models (OGT, KEGG / eggNOG) | `analysis_steps.md` sections 9 and 10 | growth temperature (fundamental niche), realised range from genome | niche |

How they link: `model_training` trains sample models and species-level (OGT) models. `model_selection` scores them and picks the top model per target
and per group. The top models predict every unlabelled sample (`predictions`), and their applicability domain classifies the predictions. The niche
analysis combines the sample values (best and alternative model), the domain classes and the OGT-based fundamental niche into per-species realised
niches, deviation flags and enrichment results.
