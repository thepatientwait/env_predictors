# Open decisions and the figures that inform them

Written 2026-10-30. For each open decision: the question, which figure panels or tables to look at, what to look for, and what each outcome changes.
Figure paths are under `downstream_analysis/results/<analysis>/figures/{print,duotone}/`; tables under `results/<analysis>/tables/`. Numbers quoted
come from the subset on the OLD features and will change after the species recompute: read them as examples of what the figure shows.

Figures marked NEW were added with this document and exist only after the next downstream run (they are drawn with stand-in data in the smoke test).

## 1. What should a "deviation flag" ask?

Currently: the flag fires only if a species' z-score is significant after Benjamini-Hochberg control over all supported species AND two other
estimates confirm it. On the subset it flags 2 of 36,006 species; the legacy rule flags 4,431.

Look at
* `niche/figures/niche_calibration` panel A: the offset (realised median - measured optimum) against the optimum. The spread around the fitted
  line (vertical scatter of +-10 to +-20 degC) is large compared with the slope. This is the "typical scatter" the rule compares against.
* panel D: species flagged by the legacy rule only, by both, by the calibrated rule only. The orange bar (legacy only) is almost everything.
* NEW panel E: species flagged when one ingredient of the rule is changed or removed (log scale). Compare "current rule" with "no FDR control"
  (2,701), "without niche SE" and "legacy rule". The step from 2 to 2,701 is the FDR control; the step from 2,701 to 4,431 is the other
  ingredients (spread, OGT model error, confirmation).
* `niche/figures/niche` panels A and B: realised against genome-based optimum; panel C: histogram of the offset for measured (blue) and predicted
  (pink) optima. The whole population sits 8 degC below the 1:1 line, so "colder than expected" needs a reference.

Question to decide
* A. "Is this species colder (warmer) than TYPICAL species of its kind?" -> the legacy-style question: keep a z-score against the population offset,
  report an effect size (degC) and a rank, and use FDR only within a pre-chosen candidate list (for example species with >= 6 bioprojects).
* B. "Is it an outlier from the typical scatter?" -> the current rule. Almost nothing is an outlier by construction, because the spread (tau) is
  estimated from the population including its tails. Then report the few outliers and drop the enrichment analyses that need many flags.
* C. Do not flag; report a continuous deviation (z or degC) with its interval and analyse it directly (enrichment as correlations instead of
  Fisher tests). This avoids a threshold altogether.

## 2. Should the offset be fitted on measured or on cross-validated predicted optima (regression dilution)?

Look at
* NEW `niche_calibration` panel F: blue = offset against the MEASURED optimum (the fit used now, slope -0.33), orange = against the cross-validated
  PREDICTED optimum (what the offset is applied to for 98 % of species, slope -0.13). The predicted-optimum cloud is horizontally compressed
  (predictions are shrunk towards the mean: SD 6.2 against 7.7 degC) and its line is flatter.
* `results/niche/tables/temp/regression_dilution.csv`: the two fits, the mean absolute change of the expected offset (0.9 degC) and the number of
  species whose expected offset changes by more than 1 and 2 degC (9,316 and 3,891 of 35,206).
* `niche/figures/niche` panel B: the predicted-optimum population (n = 35,206) is concentrated at 25 to 45 degC, where the two lines differ little.

Decision: use the predicted-optimum fit for species with a predicted optimum (recommended: calibrating on the same kind of predictor the offset is
applied to), keep the measured-optimum fit for species with a measured optimum, or keep one fit for all. The change matters most at the extremes
(psychrophiles and thermophiles).

## 3. Is 2 % the right degenerate-prediction cut-off?

Look at
* NEW `niche/figures/niche_degenerate` panel A: degenerate share of every candidate model by target; outlined cells are excluded at the current
  threshold. Models just outside the line (family, kegg) are the ones the decision changes.
* panel B and `niche/tables/temp/degenerate_diagnostic.csv`: for the genus model, degenerate samples have a median of 5 species against 50, a lower Shannon
  index (AUC 0.87) and none of the model's selected genera (AUC 0.999). That is poor feature coverage, not a modelling accident.
* `model_selection/figures/model_selection` (one marker per model type once the new types are trained): whether the excluded models are also the
  best-scoring ones. If an excluded model leads by a large margin, a softer penalty-only rule loses real accuracy.
* `model_selection/tables/model_scores.csv`: columns `degenerate_share`, `excluded_degenerate`, `score`.

Decision: keep 2 % (excludes the genus models and kegg-like feature sets), raise it to about 3 % (keeps family and kegg, still excludes genus), or use
the penalty only. A degenerate share is also a property of the INPUTS, so a model can be rescued by imputing or falling back to a coarser rank for
the empty samples (not implemented).

## 4. Do best versus alt models, or the strict filter, change the niches?

Look at
* `niche/figures/niche_filtering`: A samples left after each filter for best and alt, B supported species per variant, C agreement of each variant
  with the measured optimum and with the niche from measured labels only, D the species' median under the two models. Points on the diagonal in D
  mean the choice of sample model does not matter.
* `niche/tables/temp/models.csv`: which two models were chosen.

Decision: the `headline` variant (best_strict is the default) and whether `alt_strict` is a useful second opinion.

## 5. Are the niche standard errors trustworthy?

Look at
* `niche/figures/niche_uncertainty` panel D: standardised difference between half-sample medians. SD 1.28 (robust 1.20) means the SEs are about 20 to 30 %
  too small; the curve should match the red standard normal.
* panels B and C: SE falls with sample number; most of the SE comes from sample prediction error rather than study sampling for the tail quantiles.

Decision: set `niche.uncertainty.se_inflation` to about the SD of the z-check (1.2 to 1.3) before any flagging decision.

## 6. Which model types earn a place? (new: ridge, elastic net, mlp, gradient boosting)

Look at (after `model_training` has run the new types)
* `model_selection/figures/model_selection`: one marker shape per model type; compare test R2, LOGO R2 and the final score per feature set.
* `model_selection/tables/model_types.csv`: per target and type, mean score across feature sets and `wins`.

Decision: drop types that never win; keep ridge as the linear baseline even if it loses (it shows how much non-linearity matters). Note that the
leave-one-group-out and group-model analyses reuse the chosen hyperparameters, so adding a type multiplies the training cost.
