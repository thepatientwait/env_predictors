# Publication figures: stock-take and targets

Written 2026-11-24 from the 34 figure families in `downstream_analysis/results/*/figures/print/` (all drawn 2026-11-16 to 2026-11-20 on the `test_subset` run, so the
numbers are provisional). Every figure was viewed on a contact sheet. Papers: 1 = predictors, feature analysis, Sandpiper; 2 = niche analysis; 3 = ancestral niche reconstruction
(visit, `VISIT_PLAN.md`). Verdicts are the agent's; change them freely.

## 1. What is broken, and why

**Diverged ridge fits wreck seven figures.** Eleven of the 54 scored models have test R2 < -1 or LOGO R2 < -5, and all eleven are ridge (nucleotide, eggnog, kegg, rank_relabund; the
worst: temperature, kegg, test R2 -1.3e7). Their points set the axis range, so the real models are squeezed onto a line. Affected: `ensemble`, `ensemble_predictions` (the "mean of
members" panels), `feature_ensemble`, `gridded_experiments`, `hexbin_all_models` (also unreadable: 50 tiny panels with overlapping text), `logo_by_factor`, `model_selection`.
Two fixes, both small: (a) drop fits with R2 < -1 (or non-finite) from every plot and say how many were dropped; (b) find out why ridge diverges (some test samples have extreme
standardised features; clip predictions to the label range, or raise the lower end of the alpha grid). `model_types.csv` already shows ridge with a mean score of about -868,000
for temperature, so this also bears on decision D6.

**Other problems seen:** `conformal` x labels overlap; `niche_breadth` panel B has a spike at 3 (clipped ratio); `prediction_maps` is too small to read; `latitude_relationship`
is overplotted; `importances` shows one dominant feature per target and little else; `group_models` and `tail_models` are crowded and mostly negative results
(oxygen tail R2 = -0.05).

## 2. Verdict per figure (34)

| Verdict | Figures |
| --- | --- |
| **Main, ready (3)** | `hexbin_top_models`, `label_distributions`, `validation_ladder` |
| **Main after a fix (7)** | `logo_by_factor` (ridge), `conformal` (labels), `niche` (A, B, D), `niche_breadth` (clip), `niche_enrichment`, `niche_uncertainty` (A, D), `prediction_maps` (larger) |
| **Main, redesign (1)** | `importances` (see P1-4) |
| **Supplement (15)** | `applicability`, `distance_conformal`, `conformal_bins`, `error_analysis`, `latitude_relationship` (bin it), `prediction_distributions`, `model_selection` (ridge), `ogt`, `ogt_detail`, `traits`, `niche_calibration` (split in two), `niche_degenerate`, `niche_filtering`, `niche_reliability`, `niche_range_models` |
| **Park, not in the default targets (8)** | `ensemble`, `ensemble_predictions`, `feature_ensemble` (rerun after D6 if ensembles stay), `gridded_experiments` (a table is enough), `group_models`, `hexbin_all_models` (a table), `tail_models` (negative result), `temporal_trend` |

Parking means: the rule stays, but it leaves the default `all` target so a run does not spend time on it or fail on it.

## 3. Target figures

### Paper 1: predictors, feature analysis, Sandpiper (7 main)

| # | Figure | Claim | From |
| --- | --- | --- | --- |
| P1-1 | Study design: pipeline schematic with label distributions (pH, temperature, oxygen by domain) | 300k genomes and 70k metagenomes; few labels, mostly marine | `label_distributions` + new schematic |
| P1-2 | Predicted vs measured, train CV and held-out test | Accuracy per target (test R2: pH 0.73, temperature 0.82, oxygen 0.75, subset) | `hexbin_top_models` |
| P1-3 | R2 against validation severity: random CV, grouped, leave-one-organism / ecoregion / bioproject / domain out; taxonomy-only and geography-only baselines | Models do not transfer across ecosystems (domain-holdout R2 below 0); what the genome adds over taxonomy | `validation_ladder` + `logo_by_factor` (fixed) |
| P1-4 | Feature importance, and overlap of top features across ecosystems | Oxygen features are not shared across ecosystems (3 eggNOG, 0 KEGG); biology of COG3046 / COG3573 | **new** (from `importances`, `logo_importances.csv`) |
| P1-5 | Uncertainty: conformal coverage by bin, and the applicability domain | Which predictions to trust; coverage holds out of study | `conformal` + `applicability` A to D |
| P1-6 | Global predictions: maps, latitude trend, agreement with gridded products | Predictions agree with WOA / ERA5 where those are good (ocean) and not on land | `prediction_maps`, `latitude_relationship`, `gridded_agreement` table |
| P1-7 | Sandpiper integration | The predictions are searchable | **new, not started** |

Supplement: aggregation strategies (21 sub-types), model types after D6, error analysis, applicability detail, conformal bins, temporal trend (if wanted), traits.

### Paper 2: niche analysis (7 main)

| # | Figure | Claim | From |
| --- | --- | --- | --- |
| N-1 | Concept and example species: fundamental range (Tmin to Tmax) against realised range, three example species | The question, and what a deviation looks like | `niche_uncertainty` A, redrawn with prevalence curves |
| N-2 | Coverage and availability. A: our marine samples against the area-weighted real ocean (WOA23; land panel to follow from ERA5-Land). B to D, for three species: the temperatures of its detections over those of all samples (medians marked), and enrichment `p_b / p` on a log axis with Tmin to Tmax and the optimum | The median of where a species is found reflects where samples are; enrichment does not. Coverage shows which temperatures are unresolved | **new** (`design_prevalence_niche.md`; prototype 2026-11-25) |
| N-3 | Deviation across species: realised against optimum (measured and predicted), expected offset and interval, distribution of the deviation | Species sit colder than their optimum, by about -6 to -9 °C, with a long cold tail | `niche` A to C, as continuous deviation (D1 = C) |
| N-4 | Where deviations concentrate: clade enrichment, and deviation on a tree | Dehalococcoidia, Chloroflexota and other clades | `niche_enrichment` A, B + **new** tree |
| N-5 | Hardiness and breadth: overlap with [Tmin, Tmax], share found below Tmin / above Tmax, realised against fundamental breadth, exposure to annual and diurnal range (ERA5) | Which species persist outside the range they can grow in | `niche_breadth` + **new** range categories |
| N-6 | Genome traits and the realised niche: trait associations, and how well the genome predicts the realised range | Genome features predict realised median (R2 0.34) better than breadth (0.21) | `niche_enrichment` C, D + `niche_range_models` |
| N-7 | Robustness: shrinkage on labelled samples, best against alt model, split-half reliability, SE check | The result is not an artefact of the sample model | **new** shrinkage panel + `niche_filtering`, `niche_reliability`, `niche_uncertainty` D |

Supplement: calibration (offset models), degenerate predictions, support thresholds.

### Paper 3: ancestral niche reconstruction (from `VISIT_PLAN.md`, 6 main)

Species tree with label coverage; extant accuracy by holdout level; ancestral predictions on the tree; confidence against node age; LBCA and LUCA with alternative roots; noise-scheme
comparison. Nothing exists yet. `ogt` and `ogt_detail` are the template for the holdout panels.

## 4. Work to get there (agent's estimate)

| Item | Effort |
| --- | --- |
| Drop diverged fits from plots, clip or fix ridge, move parked figures out of the default target | under half a day |
| Fixes to labels, clipping, map size, binning | half a day |
| `importances` redesign (P1-4) | about a day |
| Prevalence niche and N-2 / N-5 figures | 2 to 3 days (see `design_prevalence_niche.md`); land coverage panel needs the ERA5-Land download (`era5_land_global_all`, 2009-2024) |
| Deviation tree (N-4), schematic (P1-1) | about a day each |
| All of it needs a full-data run before the numbers are final | |
