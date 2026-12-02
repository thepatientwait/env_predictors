# Realised niche analysis

Question: where do species actually occur (realised niche), how does that compare with what their genomes imply (fundamental niche), and which
species lie outside what is expected? Implemented for temperature (`niche.variables.temp`); oxygen and pH can be added with `fundamental: false`
(everything except the genome-based comparison, calibration and enrichment then runs unchanged). Terms: `docs/terminology.md`. Overview of all
analyses: `docs/analyses/overview.md`. Config: `downstream_analysis/config.yaml`, block `niche`. Code: `downstream_analysis/scripts/niche_*.py`,
`realised_niche.py`, `common/niche.py`. Results: `downstream_analysis/results/niche/tables/<variable>/`.

Numbers quoted below are from the test subset on the OLD features (provisional): they show what each check looks like, not final results.

## Data flow

```
select_models (top model per target, per model group)
   -> niche_samples        samples.csv, sample_funnel.csv, models.csv
   -> realised_niche       species_niche.csv, variants.csv
   -> niche_uncertainty    intervals.csv
   -> niche_calibration    calls.csv, calibration_*.csv, call_comparison.csv, call_sensitivity.csv
   -> niche_regression_dilution   regression_dilution.csv
   -> niche_validation     variant_summary, variant_agreement, reliability, z_check, ... (see below)
   -> niche_enrichment     enrichment.csv, trait_associations.csv
   -> niche_degenerate_diagnostic  degenerate_diagnostic.csv
   realised_range_models (genome -> realised range) and loso_niche (circularity check) run beside this chain
```

## 1. Sample models and sample table (`niche_samples`)

Every sample carries a value from two **sample models** (models.csv records which models):

* `best`: the top model of the target after `select_models` (score and degenerate-share rules: `docs/analyses/model_selection.md`).
* `alt`: the comparison model, the top model of the model group `best` is NOT in. Model groups (`scoring.model_groups`): *taxonomy* (feature type
  `rank_relabund`: taxonomic abundance only) and *genome* (every other feature type). If `best` uses genome features, `alt` is the best taxonomy
  model, otherwise the best genome model. The pipeline stops with an error if the other group has no eligible model.

Why two models: genome-feature predictions and genome-based niches are not independent (both come from the same genomes). Niches built from the
taxonomy model, which uses no genome features, show whether this circularity matters. `loso_niche` is a second check (below).

**Sample filters** (cumulative; a niche variant is `<model>_<filter>`):

| filter | keeps |
| --- | --- |
| `none` | all samples with a value, minus unsupported predictions (e.g. oxygen outside the support filter) |
| `artefact` | `none` minus degenerate predictions |
| `strict` | `artefact`, and only measured labels or predictions of the applicability classes `strict_classes` (confident, borderline) |

A `measured` niche (measured labels only, whatever the model) is the independent reference. `headline` (`best_strict`) feeds the columns `realised_*`;
`alternative` (`alt_strict`) feeds `alt_*`. (The `alt_*` columns are the alternative variant of the alternative model: the name is historical.)

*Degenerate prediction*: a prediction shared (to 6 decimals) by at least `degenerate_min_samples` (20) different predicted samples. A forest gives the
same output to identical inputs; for the genus model these are the samples that contain none of its 216 selected genera (one constant, 65.9 degC,
for about 2,800 samples). Such values carry no sample-specific information and put a spike into the niche of every species found in those samples.
Measured labels are never flagged.

*Domain class*: from the applicability analysis of the best model (`docs/analyses/applicability.md`). Samples outside the domain are less
reliable. The same classes are used for `alt` (the alt model has no applicability analysis of its own). Prediction half-widths are model diagnostics
and are NOT used to select or weight samples: an earlier `soft` filter that down-weighted by half-width was removed (2026-10-30; its weights were
constant because the distance-based half-width saturates at one value, and the value-based half-width would shrink the niche tails by construction).

## 2. Realised niche (`realised_niche`)

Per species (SingleM/Sandpiper species string), over the samples it occurs in with relative abundance >= `min_relabund` (0.001), weights = relative
abundance:

* weighted quantiles q05, q25, q50, q75, q95 (smallest value whose cumulative weight reaches q of the total), weighted mean, and the
  **study-balanced mean** (mean of per-bioproject weighted means; protects against one study dominating),
* **realised breadth** = q95 - q05.

A species is **supported** with >= `min_samples` (20) samples from >= `min_bioprojects` (3) bioprojects. The dominant organism, domain and biome
(abundance-weighted) are recorded for enrichment. Fundamental niche (temperature only): per species the mean over its genomes of the OGT model's Tmin,
Topt (OGT) and Tmax, measured values winning over predicted ones; `fund_breadth` = Tmax - Tmin; `frac_below_tmin` / `frac_above_tmax` = weight share
outside [Tmin - e, Tmax + e] with e the family-CV RMSE of the OGT model.

## 3. What `niche_uncertainty` measures

It measures how well each species' niche numbers (q05 ... q95, study-balanced mean, breadth) are known, NOT how variable the species is. Each of
`n_boot` (100) replicates

1. resamples the species' bioprojects with replacement (**cluster bootstrap**: samples within a study are not independent, so the study is the unit),
2. adds to every predicted sample value a random error drawn from the leave-one-bioproject-out (LOBO) residuals (real - predicted) of the sample model
   in the same bin of the predicted value (6 equal-count bins; bins with < 30 residuals use the pooled distribution; measured labels get no error),
3. recomputes all statistics.

The spread over replicates gives the **niche SE** (SD, ddof 1) and the 95 % percentile interval. Limits: with 3 bioprojects there are only 10 distinct
resamples; 100 replicates is thin for 2.5 / 97.5 % percentiles; errors are drawn independently per sample (study-shared error is not captured);
`niche.uncertainty.se_inflation` rescales the SEs when the check in section 7 shows they are too small.

## 4. Fundamental versus realised: offset, z-score and deviation flag (`niche_calibration`)

Species are usually found colder than their laboratory optimum (median about -7 to -8 degC), so a species only deviates when its offset
(realised q50 - optimum) leaves what is expected for its kind.

**Expected offset.** Fitted on the calibration species (supported, MEASURED optimum; about 800). Four models, compared by **family-grouped,
repeated cross-validation** (5 folds x 5 repeats; a family never appears in both training and validation) on mean absolute error:

* `global`: one offset (median); the original baseline,
* `phylum`: global offset plus phylum offsets shrunk by **empirical Bayes** (winsorised at 3 robust SD, >= 5 species per phylum),
* `linear`: a + b x optimum fitted by **Huber regression** (robust to outliers; psychrophiles and thermophiles are offset differently),
* `linear_phylum`: both.

`offset_model: auto` picks the lowest CV MAE (currently `linear`: intercept 2.3, slope -0.33).

**Spread tau.** The biological spread of the offset around its expectation, solved so that the cross-validated residuals divided by
sqrt(tau^2 + niche SE^2) have unit robust SD (robust SD = 1.4826 x MAD, so heavy tails count as signal, not as spread).

**z-score** = (realised q50 - optimum - expected offset) / sqrt(tau^2 + niche SE^2 + rmse_OGT^2), where rmse_OGT (family-CV RMSE of the OGT model)
enters only if the optimum is predicted. Computed for three estimates: the headline q50, the alternative variant's q50, and the study-balanced mean.
A missing niche SE (species absent from the interval table) is replaced by the median SE.

**Deviation flag** (`disagrees`; `direction` colder if z < 0, else warmer): the headline z is significant after **Benjamini-Hochberg** control of the
false discovery rate (`fdr` 0.05, two-sided normal p-values over all supported species), AND the other two estimates agree in sign with
|z| > `z_threshold` (2). The legacy rule (`disagrees_legacy`: single offset, spread = robust SD of the offset, no niche SE, |z| > 2 on all three)
is kept for comparison (`call_comparison.csv`).

**Why so few flags? (`call_sensitivity.csv`)** On the subset data the flag rule marks 2 of 36,006 species against 4,431 with the legacy rule. The
sensitivity table recomputes the flags with one ingredient changed:

| rule | species flagged |
| --- | --- |
| current rule | 2 |
| without confirmation by the alternative variant and study-balanced mean | 2 |
| without FDR control (|z| > 2 on the headline) | 2,701 |
| single offset instead of the selected model | 1,714 |
| without the OGT model error in the denominator | 4,818 |
| without niche SE | 422 |
| legacy rule | 4,431 |

The strictness comes from FDR control over 36,006 tests combined with a denominator in which the spread tau already absorbs the heavy tails of the
population: the z-scores are close to N(0,1) by construction, and 2,701 species above |z| = 2 are only about 900 more than the 1,800 expected by
chance, too few for BH to single any out. In plain terms: almost no species is an outlier relative to the typical scatter of species around the
expected offset. Whether the legacy question ("is this species colder than the typical species?") or the current one ("is it an outlier from the
typical scatter?") is wanted is a decision, not a statistical fact. Status: open (TODO).

## 5. Regression dilution (`niche_regression_dilution`)

The offset model is fitted on species with a measured optimum and applied mainly (35,206 of 36,006 species) to species with a predicted optimum. A
predicted optimum is a noisy, shrunk version of the true one, so the slope fitted on measured optima does not carry over (classical regression
dilution). The fix used here is **regression calibration**: refit the offset on the same kind of predictor it is applied to. For the calibration
species the OGT model's family-held-out prediction exists (OGT evaluation, `scheme == family`), so the offset (realised q50 - predicted optimum) is
regressed on that prediction. Subset result: slope -0.33 (measured optimum) versus -0.13 (cross-validated prediction), mean absolute difference of the
expected offset 0.9 degC (3,891 species differ by more than 2 degC); the correlation of measured and cross-validated optimum is 0.76. The corrected
fit is reported, not yet used for the flags (decision pending).

## 6. Breadth

Realised breadth (q95 - q05, with bootstrap interval) is compared with fundamental breadth (Tmax - Tmin): `breadth_ratio`, `breadth_diff`.
Tail quantiles rise with sampling effort and prediction error, so compare species at similar sample sizes.

## 7. Validation (`niche_validation`) and tests used

| output | what it does | statistic | what it tells us |
| --- | --- | --- | --- |
| `variant_summary` | per variant: supported species, agreement of q50 with the measured optimum and with the niche from measured labels (>= 5 samples) | Pearson / Spearman correlation | which sample filter / model gives niches closest to independent information |
| `variant_agreement`, `model_agreement_phylum` | headline vs other variants, best vs alt by phylum | correlation, mean difference | whether circularity or model choice matters, and where |
| `threshold_sensitivity` | grid min samples (5 ... 100) x min bioprojects (1 ... 10) | species kept, offset, correlation with measured optimum | how arbitrary the support thresholds are |
| `reliability`, `reliability_by_n` | 20 random splits of a species' bioprojects into halves (each >= 10 samples, >= 2 studies) | correlation of the two halves, **Spearman-Brown** corrected 2r / (1 + r) | whether a species' niche is reproducible; by statistic and sample size |
| `z_check` | species with >= 6 bioprojects, 60 bootstraps: difference of half-sample medians / combined niche SE | SD of the z-values (should be 1) | whether the niche SEs are too small (SD > 1). The half-sample SEs include the prediction noise (since 2026-11-23; before, study resampling only, so SD > 1 was expected and did not show the reported SEs were too small) |
| `uncertainty_components` | splits the SE into study sampling and prediction error | variance shares | what limits precision |
| `shrinkage_samples` | sample model on real labelled samples, leave-one-bioproject-out predictions: mean prediction per equal-count bin of the REAL value, SD of both, slope of prediction on measurement | slope (1 = none), SD ratio | whether the model pulls predictions towards the mean (cold samples too warm, hot too cold) |
| `shrinkage_species` | species niche q05 / q50 / q95 from the same labelled samples, once from measured values and once from the predictions (same weights, same support rule) | predicted - measured, per species | how much of the offset between realised and fundamental niche shrinkage alone could produce. Labelled samples are mostly marine and inside the domain: it is a lower bound for the other samples |
| `range_coverage` | share of abundance outside the genome-based range, measured vs predicted bounds | proportion | whether the fundamental range contains the realised one |

Subset result of `z_check` BEFORE the 2026-11-23 change (half-sample SE from study resampling only): SD(z) about 1.3 (q50), 1.45 (q05), 1.56 (q95). Not a valid test of the reported SEs, which also include prediction noise (median total / study-only SE: 1.4 for q50, 2.4 for q05, 4.0 for q95). 

Subset result AFTER the change (run of 2026-11-25, log `downstream_analysis/.snakemake/log/2026-11-25T181940*`): SD(z) 0.92 (q50), 0.70 (q05), 0.46 (q95). The reported SEs are not too small; they are conservative, more so in the tails (likely because the prediction noise is drawn on top of a study bootstrap that already reflects part of it; not tested). `se_inflation` stays 1. The check cannot see a bias common to both halves, such as shrinkage.

Shrinkage, same run: sample slope (predicted on real) 0.87 over 3,598 labelled samples. Species medians from predictions differ from medians from real values by about 1 degC (median absolute) for the 2,883 species with a real median below 30 degC, by -1.7 degC for 21 at 30 to 45 degC, and by -28 degC for the 2 at 45 degC or more.

## 8. Enrichment (`niche_enrichment`)

* **Fisher exact tests** (2 x 2: flagged colder / warmer vs not, in a group or not) for phylum, class, dominant organism type, domain and biome;
  groups with < 30 species skipped; **Benjamini-Hochberg** over all of these tests. Tells us which taxa or habitats concentrate the deviating
  species. Habitat results are partly tautological (habitat determines the sample temperatures).
* **Spearman rank correlation** of GenomeSPOT genome traits (genome size, proteins, pI, GRAVY, Zc, thermostable residues, C content) with z, and the
  **AUC** of each trait for flagged vs other species; separate BH. Done over all species and over species with a measured optimum only (the
  predicted optimum comes from the same traits, which confounds the all-species version).

## 9. Degenerate-prediction diagnostic (`niche_degenerate_diagnostic`)

Tests the hypothesis that degenerate predictions come from poor feature coverage: sparse, low-diversity communities. For degenerate versus other
predicted samples it compares species richness, Shannon index, summed relative abundance and (taxonomy models) the number and abundance of the model's
selected features present: medians, AUC = P(degenerate sample has the lower value) and the **Mann-Whitney U** test (p-values are tiny for 70,000
samples; read the AUC). Subset result for the genus model: degenerate samples have a median of 5 species (others 50), Shannon 1.10 (3.50, AUC 0.87),
and none of the 216 selected genera present (AUC 0.999). The hypothesis holds: the degenerate samples are the ones the model cannot see. The same
check is applied at model selection (`docs/analyses/model_selection.md`).

## 10. Species-level checks beside the chain

* `loso_niche` (leave-one-species-out): for species whose taxon at the taxonomy model's rank is a selected feature, remove the species from each of its
  samples (feature -= its relative abundance), re-predict with the same model, and report the shift of its realised niche (median about 0.01 degC,
  at most `loso_max_samples` samples per species). Tells us whether a species predicts its own samples.
* `realised_range_models`: random forests (100 trees, `min_samples_leaf` 3, family-grouped 5-fold CV) predicting q05, q50, q95 and breadth from genome
  features, a taxonomy-only baseline and a linear model on the predicted Tmin / OGT / Tmax. Heavy: submit with mqsub.

## 11. Figures

`results/niche/figures/{print,duotone}/`: `niche` (realised against fundamental optimum; offset histograms), `niche_calibration` (A offset against optimum,
B cross-validated error of the four offset models, C offsets by phylum, D legacy against calibrated flags, E how strict is the rule (flags when one
ingredient is changed), F regression dilution), `niche_filtering` (samples and species per variant, agreement with independent information, best against
alt), `niche_uncertainty`, `niche_reliability`, `niche_breadth`, `niche_enrichment`, `niche_degenerate` (degenerate share per candidate model and the
richness / coverage comparison), `niche_range_models`. `docs/decisions.md` says which panels inform which open decision.

## 12. Known limitations

* Realised niches are built from PREDICTED sample values (shrunk towards the training mean; a random forest cannot predict outside the measured range).
* The calibration species (measured optimum, 2.2 % of species) are not a random sample of species.
* Niche SEs are too small (section 7); prediction errors are independent per sample.
* Weights are raw relative abundance; dominant samples drive a species' niche (the study-balanced mean and the reported largest sample share only mitigate this).
* Agreement of variants with the measured labels shares samples with them; filters that drop predictions raise the measured share and so favour `strict`.
