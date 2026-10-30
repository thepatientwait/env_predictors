# Ensembles and the evaluation harness

Combining models (`ensemble_eval`, `feature_ensemble`) on the shared evaluation harness.

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).

Shared harness (`scripts/common/harness.py`): every variant is scored on the same samples overall and **within label strata** (oxygen:
< 25, 25-100, >= 100 umol/kg; `ensemble.strata`), and compared with a reference by paired differences in MAE/RMSE whose 95 % interval comes
from a **cluster bootstrap over bioprojects** (the unit of shift). Results below are provisional: current (old) sample-wise features,
pH and oxygen only (temperature is included automatically once its models exist), `rf` only.


## Ensembles (`ensemble_eval`, figure `ensemble`; `results/ensemble/tables/<target>_{metrics,deltas,test_predictions}.csv`)

Members = best aggregate/weighting of each feature type and model type (`best_strategy.csv`; other model types plug in when trained), on
the samples they share (pH 1,147 LOBO / 262 test, oxygen 1,363 / 205). Strategies: mean, median, inverse-MSE weights, greedy selection with
replacement (Caruana), non-negative stacking, and stacking per domain. Combination weights are fitted on the members' leave-one-bioproject-
out (LOBO) predictions and judged (a) on the test partition and (b) by a nested LOBO (weights of a held-out bioproject come from the
other bioprojects' LOBO predictions). The reference is the best single member by LOBO RMSE. Caveat shared by all strategies: a member's
LOBO prediction for another bioproject came from a model that saw the held-out one in training.

| | reference | best ensemble (nested LOBO) | RMSE change, 95 % CI | best ensemble (test) | RMSE change, 95 % CI |
| --- | --- | --- | --- | --- | --- |
| pH | GenomeSPOT, RMSE 1.02 | greedy / inverse-MSE | +0.01 (-0.06, +0.07) | stacking per domain | -0.01 (-0.09, +0.07) |
| Oxygen | eggNOG, RMSE 91.6 | inverse-MSE / mean | +11 (-9, +28) | stacking | -0.4 (-3.1, +1.7) |

So **no ensemble beats the best single model beyond noise**: for pH the combinations are indistinguishable from GenomeSPOT, and for oxygen
they are no better than eggNOG (stacking and per-domain stacking are clearly worse in nested LOBO, R2 -0.2 against 0.25, because 11
bioprojects are too few to learn weights that transfer). In the oxygen tail (< 25 umol/kg, n = 172) every strategy has a large positive
bias (+150 for eggNOG, +200 for the ensembles): the models essentially cannot predict hypoxic samples for a new bioproject, and averaging
makes it worse because the other members are worse. Feature-level ensembles (top-k features per set, one model) are not implemented yet.


## Feature-level ensembles (`feature_ensemble`, figure `feature_ensemble`; `results/ensemble/tables/<target>_feature_{metrics,deltas}.csv`)

Top-k features (k = 10, 25, 50, 100) of every feature set (impurity importance of a model fitted on that set), concatenated, one model of
the top model's type; plus "all selected features of all sets". Evaluated by 5-fold CV grouped by bioproject over the training partition
(importances are recomputed inside each fold, so held-out bioprojects play no part in choosing features) and by train -> test; reference =
best single set by CV RMSE (GenomeSPOT for pH, eggNOG for oxygen). The Boruta pre-selection of each set used the whole training partition
and is shared by every variant.

* **pH:** in grouped CV the top-10 combination is better than GenomeSPOT alone: RMSE 0.96 vs 1.01, change -0.047 (95 % CI -0.088 to -0.012);
  top-25/50/100 move in the same direction but are not significant, and "all selected features" is worse (+0.09). On the test partition no
  combination differs from GenomeSPOT (top-100 +0.01, CI -0.06 to +0.11; top-10 +0.08, CI -0.05 to +0.27), so the CV gain does not carry over.
* **Oxygen:** no combination beats eggNOG in either scheme (CV: +13 to +14 for every k, CIs include 0; test: top-100 +1.0, top-10 +8.6).

Together with the prediction-level ensembles this gives the same answer: with these features, combining feature sets does not improve on the
best single set beyond what the data can resolve.
