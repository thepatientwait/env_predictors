# Applicability domain and distance-based intervals
Which unlabelled samples a model can predict well (`applicability_domain`, `distance_conformal`; `results/applicability/`). The prediction half-widths are model DIAGNOSTICS: the niche analysis does not use them to select or weight samples.

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).

`applicability_domain` (one job per target, using that target's top model). The aim is to answer, per unlabelled
sample, "how much should I trust this prediction?" without squeezing the data into two dimensions.

1. **Space.** Selected features are standardised (labelled mean/SD, clipped at +-10) and projected on the PCA
   components that keep 95 % of the variance of the labelled samples (21 components for pH/GenomeSPOT, 124 for
   oxygen/eggNOG). Distances are computed here, not in the 2-D plot.
2. **kNN distance score** (`knn_rel`). Mean distance to the 5 nearest labelled samples, divided by the median of the
   same quantity over labelled samples. For *labelled* samples, neighbours from their own bioproject are excluded, so
   the score mimics "a sample from a study the model never saw", which is the situation of an unlabelled sample.
3. **Adversarial score** (`adv_prob`). A random forest tries to tell labelled from unlabelled samples (bioproject-
   grouped folds); its out-of-fold probability of "unlabelled" is a covariate-shift measure, and its AUC summarises
   how different the two populations are (pH 0.69, oxygen 0.90).
4. **RF leaf support** (`rf_support`). Mean over trees of log(1 + training samples in the sample's leaf): how
   densely the model's own partition covers the sample (diagnostic; correlates with test error, rho about -0.3 to -0.4).
5. **Calibration.** Using the model's leave-one-bioproject-out errors:
   * isotonic regression of `P(|error| <= tolerance)` on the kNN score gives `p_good` (tolerances in `config.yaml`:
     pH 1.0, oxygen 75 umol/kg, temperature 5 C);
   * score-bin ("Mondrian") conformal quantiles give a 90 % interval half-width that grows with the score;
   * classes: confident (`p_good >= 0.6`), borderline (0.4-0.6), low (< 0.4), out of domain (score above the 99th
     percentile of labelled scores).
6. **Outputs.** `results/applicability/tables/<target>.csv` (scores, `p_good`, expected error, half-width, class, PC1/2),
   `<target>_calibration.csv`, the figure `applicability` (PCA with the unlabelled cloud behind the labelled samples,
   error vs score, score distributions, stacked bars of the class shares overall and by domain) and the table `applicability_summary`.

Reading the result: the kNN score tracks leave-one-bioproject-out error for oxygen (Spearman ~0.57), so confidence
there is informative, and most unlabelled samples (73 %, 84 % of terrestrial ones) are low confidence. For pH the
score is only weakly related to error (~0.15), most samples are classed confident, and the classes should be read
as a weak guide.


## Distance and conformal intervals (`distance_conformal`, figure `distance_conformal`)

Question: do samples that sit close to the labelled data get narrower prediction intervals? Everything is evaluated out-of-bioproject (bin
edges, quantiles and the sigma model of a held-out bioproject come from the other bioprojects only), on the distance score above.
Methods: **pooled** (one quantile), **distance-binned** (5 equal-count bins) and **normalised** (`pred +- q*sigma(distance, pred)`, sigma a
shallow boosted-tree model of |error|). Also a **cut-off curve**: keep only labelled samples up to a distance cut-off, recalibrate within them,
and report width, coverage and the share of unlabelled samples that qualify. Results (90 % level):

| | pH | Oxygen |
| --- | --- | --- |
| width, nearest 20 % of labelled samples (distance-binned) / pooled | 2.1 / 2.9 | 146 / 375 µmol/kg |
| width, farthest 20 % (distance-binned) / pooled | 5.4 / 2.9 | 443 / 291 |
| coverage in the farthest 20 %, pooled interval | 0.79 | 0.51 |
| coverage overall, distance-binned / pooled | 0.90 / 0.90 | 0.90 / 0.87 |
| unlabelled samples within the cut-off that gives ~0.9 coverage and a width of 2.0 (pH) / 120 (oxygen) | 12 % | 3 % |

So close samples do get narrower intervals (pH about 30 % narrower, oxygen about 60 %), and the pooled interval over-covers near the data and
under-covers far from it (oxygen 0.51 in the farthest bin). The domain check shows this is not just marine vs terrestrial: within marine
oxygen the width still rises from 147 to 458 across the bins, within terrestrial pH from 2.1 to 5.4. Terrestrial oxygen has no labelled samples in
the nearest bins at all, and the pooled interval covers only 0.44 of it. The normalised interval is mostly narrower than the distance-binned
one with slightly lower coverage (0.86-0.87).
