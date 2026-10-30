# Conformal prediction: what it shows
Prediction intervals for new studies (rules `conformal_coverage`, figures `conformal`, `conformal_bins`; tables in `results/conformal/tables`).

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).

**Recipe (split conformal).** Take the model's absolute errors `|y - yhat|` on a calibration set; `q` is their ceil((n+1)*0.9)-th smallest
value; the interval for a new prediction is `yhat +- q`. If the new sample is exchangeable with the calibration samples it is covered with
probability >= 90 %, whatever the model (`conformal_quantile` in `scripts/common/conformal.py`).

**Binned (Mondrian) conformal.** Split the calibration errors into bins of a covariate and compute one `q` per bin, so the interval width
follows where the model is more or less reliable. The guarantee then holds within each bin. Four versions are computed:

| version | calibration errors | binned by | where |
| --- | --- | --- | --- |
| pooled | one set | nothing: one `q` | `conformal` figure |
| by domain (`cv_domain`) | random-CV errors | marine / terrestrial / both | `conformal_coverage.csv` |
| by predicted value (`logo_predbin:<factor>`) | leave-one-bioproject-out (LOGO) errors | 5 equal-count bins of the predicted value (`conformal.bins`) | `conformal_bins` figure, `conformal_bins.csv`, `halfwidth_pred` |
| by distance to the labelled data | LOGO errors | 5 equal-count bins of the kNN distance score (`applicability.bins`) | `applicability` figure, `halfwidth_dist` |

A bin with fewer than 20 calibration errors uses the pooled quantile. For LOGO calibration a held-out bioproject never calibrates
its own bin: its bin edges and quantiles come from the other bioprojects only.

**Reading the `conformal` figure.** The calibration set varies:

| calibrated on | checked on | observed |
| --- | --- | --- |
| random 10-fold CV errors | test set | covers only ~58-83 % |
| random 10-fold CV errors | an unseen bioproject | ~59-82 % |
| leave-one-bioproject-out errors | an unseen bioproject | ~86-90 % |
| leave-one-bioproject-out errors | test set | ~78-99 % (test is an easier split) |

Random-CV errors are far too small because samples within one study are near duplicates (CV R2 ~0.85 vs test ~0.4-0.5), so intervals built
from them are overconfident for new studies. Group-aware calibration restores coverage at roughly twice the width; for oxygen the honest
90 % interval is a few hundred umol/kg, comparable to the whole measured range. Interval width is a second ranking of feature sets.

**Reading the `conformal_bins` figure** (top model per target). Top row: the 90 % error quantile of each bin of the predicted value
against the pooled quantile. For pH the error clearly depends on the prediction (half-width 0.9 for predictions of 7.6-7.9, 2.0 for 5.3-6.9);
for oxygen the pattern is irregular (118-212 umol/kg). Bottom row: coverage per bin for a held-out bioproject with the pooled interval and
with the bin's interval. Overall coverage is about the same (pH 0.89 binned vs 0.90 pooled; oxygen 0.86 vs 0.87): binning moves width to
where it is needed (the pooled interval under-covers the 5.3-6.9 pH bin at 0.81 and over-covers 7.6-8.7 at 0.96-0.98) without changing the
average. With ~230-270 errors per bin from a few hundred bioprojects, bin quantiles are noisy.

**Prediction intervals for unlabelled samples** (`results/applicability/tables/<target>.csv`): `pred` is the refitted model's prediction,
`halfwidth_pred` the half-width of its predicted-value bin (pooled fallback), `pred_lower`/`pred_upper` the interval, clipped to physical
limits (`applicability.physical_bounds`). `halfwidth_dist` (half-width of its distance bin) is reported alongside, with `p_good` and the class.

**Caveats.** Coverage is marginal (an average over samples, or over the bin) and holds only in expectation. LOGO calibration treats
bioprojects as the unit of shift; other shifts (depth, season) are not covered.

## Reading list: conformal prediction

* Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*
  (arXiv:2107.07511, https://arxiv.org/abs/2107.07511). Start here: a self-contained, example-driven introduction with Python code,
  including the split-conformal recipe used here, group/conditional coverage and distribution shift.
* Shafer & Vovk, *A Tutorial on Conformal Prediction*, Journal of Machine Learning Research 9 (2008), 371-421. The classic short
  introduction by the originators of the method.
* Tibshirani, Barber, Candes & Ramdas, *Conformal Prediction Under Covariate Shift*, NeurIPS 2019 (arXiv:1904.06019). Weighted
  conformal prediction when new samples come from a different feature distribution (relevant to the unlabelled samples).
* Barber, Candes, Ramdas & Tibshirani, *Conformal Prediction Beyond Exchangeability*, Annals of Statistics 51 (2023)
  (arXiv:2202.13415). What can still be guaranteed when the exchangeability assumption fails.
* Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*,
  Ecography 40 (2017). Why random cross-validation overstates accuracy for grouped environmental data (the motivation for
  leave-one-bioproject-out calibration).
