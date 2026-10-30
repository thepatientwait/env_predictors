# Model selection

Chooses which trained models the downstream analyses use. Rules: `score_models`, `select_models` (checkpoint); inputs: test and leave-one-group-out
(LOGO) metrics, and the input-coverage check `model_coverage`. Config: `downstream_analysis/config.yaml`, block `scoring`. Code:
`scripts/score_models.py`, `scripts/select_models.py`, `scripts/model_coverage.py`. Outputs: `results/model_selection/tables/model_scores.csv`, `best_strategy.csv`,
`top_models.csv`, `top_models_by_group.csv`, and `results/model_selection/tables/coverage/<feature_type>/<sub_type>~<target>.csv`.

## Score

`combined_r2 = (test R2 + mean LOGO R2) / 2`, LOGO averaged over the group factors not excluded in the config (`logo_exclude_factors`,
`logo_exclude_by_target`). Test R2 measures accuracy on held-out samples of known studies; LOGO R2 measures transfer to unseen studies, which is what
predicting unlabelled samples needs. An optional penalty on large feature spaces (`feature_penalty`, off by default) multiplies the score by
1 - alpha x ln(n_features / min n_features).

## Degenerate predictions (added 2026-10-30)

A model whose selected features are all absent in a sample gives that sample a constant prediction (the same for every such sample). A model can
score well on labelled samples and still be unusable for many unlabelled ones: the genus-abundance temperature model predicted 65.9 degC for about
4.5 % of all predicted samples (all of which have no selected genus, median 5 species against 50 in other samples; see
`docs/analyses/niche.md` section 9).

`model_coverage` measures this for every candidate WITHOUT the fitted model, from its inputs: per feature set and target it reads the selected
features (header of the selected-feature table), and counts the unlabelled samples whose selected-feature row is empty (all zero or missing) or
identical to at least `degenerate.min_samples` (20) other unlabelled samples. Rows are compared through a projection on a fixed random vector (equal
rows give equal values; different rows collide with negligible probability); features are read as float32 in windows of 2,500 rows. The input check
is a slight lower bound of the share of identical predictions (4.3 % against 4.5 % for the genus model). Output per feature set: `n_unlabelled`,
`empty_share`, `degenerate_share`, `largest_group`, `median_nonzero_features`.

Selection rules (`scoring.degenerate`):

* models with `degenerate_share` > `max_share` (0.02) are flagged `excluded_degenerate` and never become best strategy, top model or top model of a
  group (`select_models`),
* the others are scored as `score x (1 - degenerate_share)` (`penalty: true`), so a model with fewer degenerate predictions is preferred at equal accuracy.

Subset values (temperature, unlabelled samples): phylum 0.9 %, class 1.1 %, order 1.6 %, genome_spot 1.5 %, nucleotide 1.8 %, eggnog 1.9 %,
family 2.2 %, kegg 2.5 %, genus 4.3 %. With 2 % the genus and family taxonomy models and kegg are excluded; the threshold is a config value, not a
statistical constant.

Figure `niche_degenerate` (panel A) shows the degenerate share of every candidate model. Established practice: no single standard test exists. Related ideas are applicability-domain coverage (the share of samples a model may predict),
duplicate-input detection, and per-sample feature-coverage scores; `model_coverage` combines the first two, and the niche diagnostic
(`niche_degenerate_diagnostic`) checks the third (richness, Shannon index, selected-feature presence; Mann-Whitney U and AUC).

## Model groups and the top model per group

`scoring.model_groups` lists feature types of the *taxonomy* group (`rank_relabund`); all other feature types form the *genome* group.
`select_models` also writes `top_models_by_group.csv` (best eligible model of each target and group). The niche analysis uses it to compare a
taxonomy-only with a genome-feature sample model (`docs/analyses/niche.md` section 1).

## Comparison of models

`inventory` validates inputs; `collect_*` recompute metrics from raw predictions with bootstrap CIs; `score_models`
combines test R2 and mean LOGO R2 (`combined = (test + LOGO)/2`, LOGO excluding `domain`, and `organism` for
oxygen); `select_models` (a checkpoint) picks the best strategy per feature type and the top model per target. Train
CV is shown but is not part of the score. The **validation ladder** shows R2 falling from random CV to the grouped
test split to LOGO, next to metadata-only **baselines** (mean, domain/organism means, a random forest on
lat/lon/depth). The **error analysis** shows where the top model is biased (domain, latitude, depth, year).

## Model types

`model_types.csv` (written by `select_models`) summarises each model type per target across the feature sets: number of feature sets, mean, median and maximum score, mean test and LOGO R2, `wins` (feature sets where the type ranks first) and the number of exclusions for degenerate predictions. Use it with the `model_selection` figure (one marker per model type) to decide which types to keep; the types are rf, gb, ridge, en and mlp (`docs/analyses/features_and_models.md`).
