# Tail-aware training for oxygen

`tail_models`; figure `tail_models`; `results/tail_models/`. Uses the shared evaluation harness (`docs/analyses/ensembles.md`).

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).


Nested leave-one-bioproject-out over the training partition (11 bioprojects, 1,363 samples), all variants on the top model's features and
hyper-parameters (100 trees). Variants: plain refit, inverse-density sample weights (gamma 0.5 and 1, weights capped at 20 x median),
label-distribution-smoothing weights, two-stage (classifier for < 50 umol/kg + separate regressors), histogram gradient boosting with and
without weights, and an isotonic correction of the plain prediction. Strata: < 25 (n = 172), 25-100 (77), >= 100 (1,114) umol/kg.

| | MAE < 25 | bias < 25 | MAE >= 100 | overall RMSE |
| --- | --- | --- | --- | --- |
| plain refit | 149 | +149 | 44 | 91.4 |
| inverse density, gamma 0.5 | 160 (+11, CI -1..16) | +160 | 46 | 96.4 (+4.9, CI 0.6..9.4) |
| inverse density, gamma 1 | 168 (+19) | +168 | 44 | 97.1 (+5.7) |
| label-smoothing weights | 168 (+19) | +169 | 45 | 97.0 (+5.6) |
| two-stage | 174 (+25, CI 1.6..31) | +174 | 44 | 96.2 (+4.7) |
| gradient boosting / weighted | 147 / 169 | +147 / +169 | 46 / 48 | 94.8 / 102.9 |
| isotonic correction | 142 (-6.7, CI -19..31) | +140 | 65 | 108.1 (+16.6, CI 2.6..42) |

**No variant improves the tail**: every re-weighting makes tail error equal or larger and the overall error larger; the isotonic correction
lowers the tail error a little at a large cost in the bulk. The reason is in the data, not the loss (panel F): 67 % of the samples below
50 umol/kg (119 of the 172 below 25) come from one bioproject, a lake (PRJEB38681; the rest from a few marine studies). With that
bioproject held out the tail MAE is 152 umol/kg; with its bioproject in training (ordinary random CV) it is 39. There is no other low-oxygen
lake data to learn from, so up-weighting the few remaining tail samples cannot help a model predict that study; it only distorts the fit
elsewhere. Remedies are data, not weights: more low-oxygen studies (especially freshwater/sediment), or a covariate that identifies
hypoxic habitat (depth, habitat metadata) fed into the model. The earlier group-model result that a residual correction helps the marine tail
(section above) is a within-marine effect and does not change this.
