# Analysis steps: what each step does and why

This document walks through the analyses in the order the data flows. File and rule names are given so every
statement can be checked against the code. Numbers quoted are from the test subset (random forests;
targets pH and oxygen; five pinned feature sets) and will change when the features are recomputed.

## 0. Layout and how to run things

| workflow | job |
| --- | --- |
| `data_wrangling` | filter samples, build species-wise and sample-wise feature tables, labels, train/test partitions |
| `model_training` | feature selection (Boruta), tuned random forests, leave-one-group-out (LOGO/LOGI), species-level temperature models, gridded-label experiments |
| `downstream_analysis` | model comparison, uncertainty (conformal, applicability domain), predictions for unlabelled samples, niche analysis, publication figures (print + duotone) and LaTeX tables |

Run from inside a workflow directory with `pixi run --frozen snakemake -c8` (alias `snk`). Each rule group has its
own pixi environment (`pixi.toml`); see the top-level README.

### Run options: named rules and `--config` switches

Snakemake builds what you ask for. `rule all` is what you get with no target. Anything else is opt-in:

* **`species_test_batch`** (data_wrangling). It is a rule that is *not* in `rule all`; it only runs when you name it:
  `snakemake species_test_batch`. It takes the first `runtime.species_subworkflow.test_genomes` (5) genomes of batch 0,
  writes a batch config JSON, and launches the nested species-feature workflow on just those genomes, writing to
  `outputs/test_features/`. It exercises the whole chain (tRNAscan-SE, barrnap, k-mer counting, GenomeSPOT, merge) in
  minutes, so problems show up before the 62 real batches (`run_species_feature_batches`) are launched.
* **`test_subset`** (all three workflows) is the one switch for quick end-to-end tests. Off (default) = the full
  experiment: every target (`ph`, `temp`, `oxy`) and every feature type x aggregation x weighting (and every
  taxonomic rank) found on disk. On = only the combinations pinned in `paths.shared.yaml: shared.test_subset`
  (targets plus one sub-type per feature type). Enable it with `snakemake --config test_subset=true` in
  `data_wrangling` (builds only the pinned feature tables), `model_training` and `downstream_analysis`
  (models, metrics and figures for the pinned combinations), or set `shared.test_subset.enabled: true` to make it
  permanent. Use the same setting in all three, otherwise downstream looks for models that were not trained.
* Boolean analysis switches in `downstream_analysis/config.yaml`: `workflow.gridded`, `workflow.ogt`, `workflow.niche`
  (each needs the corresponding `model_training` outputs).

### Logs

Every rule names a log file in `params: logfile=...` (`logs/<rule>/<wildcards>.log`, or `logs/<rule>.log`) rather than `log:`,
because snakemake deletes declared log files at the start of every attempt. Stdout and stderr (python `logging`, `print`,
subprocess output, tracebacks) go into it: `script:` rules via `scripts/log_config.py` (`configure_logger` redirects fd 1/2),
shell rules with `exec >> file`. **Attempt 1 overwrites the file (a fresh run replaces the old log); retries append**, each
section starting with `=== rule, attempt N, time ===`. The attempt number is the resource `attempt_no`
(`default-resources: attempt_no=attempt` in each `profiles/default`).

Species workflow: one log per genome, `logs/species_features/batch_<id>/<acc>.log`, shared by barrnap, tRNAscan-SE and GenomeSPOT
(barrnap truncates it on attempt 1, the others append); the batch-level rules have one log each. Local dispatchers
(`run_species_feature_batches`, `species_test_batch`) use a plain `log:` file rewritten per run. Raw PBS output stays in
`~/qsub_logs`; a job killed by OOM or walltime leaves little in the rule log, so look there too.

**Retries:** resources grow with every attempt (`helpers.get_mem_mb/get_runtime/get_threads`: memory doubles, runtime and threads
scale with the attempt number) - there is no reduced "graceful" last attempt. Snakemake's `retries` counts retries, so
attempts = retries + 1 (`retries: TOTAL_ATTEMPTS - 1`). A failure re-runs the whole job (for species batches: all three tools of
that genome).

### Species-feature batches: dispatch, chunks and monitoring

`serpent run_species_feature_batches ...` (or `species_test_batch` for 5 genomes) starts one local **dispatcher** per batch
(`scripts/dispatch_batch.py`). Each dispatcher builds its batch config from the parquet manifest, runs the nested
snakemake quietly (full output in `logs/run_species_feature_batches/<batch>.log`), prints one line when it starts and one
when it ends, and writes `logs/dispatch/<batch>.json` (progress per rule, failed jobs, retries, peak memory of the nested
snakemake). It forwards Ctrl-C/kill to the nested run.

* **Limit:** `species_subworkflow.dispatch_slots` (5) is registered as the resource `dispatch_slot`; every dispatcher uses
  one slot and one CPU, so at most 5 run at once (head node: 8 GB).
* **Monitor:** `python scripts/monitor.py` (separate terminal; q quits and the dispatchers keep running) is a curses table in
  the style of `mqwatch`: one row per batch (state R/D/F/?, time, done/total per tool, retries, peak MB, percent done),
  a dashed rule and a centred summary line at the bottom (running, done, failed, peak, ETA), colours, and keys `a` (hide/show finished) and `f` (failed only).
  Columns drop when the terminal is narrow. Only this process draws, so concurrent batches cannot clash. Without a terminal
  it prints a line per change; `--once` prints the table once.
* **One cluster job per genome:** barrnap, tRNAscan-SE and GenomeSPOT are chained (each takes the previous rule's output as an
  unused input) in one snakemake group (`--group-components genome=1`), so each genome is one cluster job that runs the three
  tools one after another: 1 CPU, memory = the largest of the three, runtime = their sum. Every rule keeps its own conda
  environment. `per_genome_runtime` (40m) is the budget of each tool; `snakemake_mqsub` rounds the job's minutes DOWN to whole
  hours (0 h = killed at once), so keep 3 x it >= 60 min.
* **A failed batch keeps its tables:** the dispatch rules' declared outputs are small markers (`batches/done/batch_<id>.done`,
  `test_features/test.done`, touched only after the nested run succeeds), not the batch tables. Snakemake deletes the outputs of a
  failed job, so with the tables as outputs a batch failing at its last step lost everything it had written. The concat rule depends
  on the markers and reads the tables via `params`. To redo a batch whose markers are missing, rerun its command: finished
  per-genome outputs are kept and only the missing steps run.
* **Batch-level memory** (`species_subworkflow` in `config.yaml`, first attempt, doubled on each retry): `protein_kmers_mem_mb` 20000 and
  `nucleotide_counts_mem_mb` 8000, both measured on a 5,000-genome batch (about 13 GB and 1.3 GB peak). Scale them with `batch_size`.
* **Concatenation:** `concat_all_species_features` takes the union of columns over batches. For the `nucleotide` table a column missing
  from a batch (a tRNA anticodon or rRNA subunit none of its genomes has) is filled with 0, as inside a batch; other tables keep null.
* **barrnap** writes `barrnap.bed` into its working directory, so concurrent jobs in one directory overwrote each other's file
  (`bedtools getfasta` errors, recovered by retries). Each barrnap job now runs in its own `mktemp -d` directory.
* **Memory:** the snakefile no longer holds three dicts of 306k paths. `outputs/features/species_v2/manifest.parquet`
  (acc, batch, domain, genome/cds/protein path) is built at parse time when missing or stale (patterns, labels file or
  batch size changed; first build globs 306k files, about 6 min) and each dispatcher reads only its own rows.
  Parsing now takes about 1 s and 95 MB.

## 1. Features

**Species-wise** (one row per GlobDB genome, `data_wrangling/workflows/species_features.smk`, one nested run per
batch of 5,000 genomes):

* `trnascan`, `barrnap` run the external RNA finders once per genome; raw output is consolidated per batch so the
  counting code can change without rerunning them.
* `nucleotide_counts`: exact *overlapping* k-mer frequencies (`scripts/kmers.py`, tested against a slow reference in
  `test/test_kmers.py`). 1-, 2- and 4-mers for genomic (gDNA) and coding (cDNA) sequence; gDNA 4-mers are collapsed
  with their reverse complement (136 columns), cDNA keeps all 256 because coding sequence is strand-specific. Plus
  in-frame codons and tRNA/rRNA counts. (The previous `str.count` implementation ignored overlaps, so the old 2-mer
  columns differ by up to about 0.02.)
* `genome_spot` = the GenomeSPOT table plus amino-acid 2-mers and 3-mers (8,400 columns) of the whole proteome.
* Set `species_features.use_version: v2` to make the sample-wise rules read these tables (outputs in `species_v2/`).

**Sample-wise** (`sample_wise_features`): each sample's feature vector is an abundance-weighted aggregate (mean,
geometric mean, ...) of the features of the species found in it. Species are linked to genomes through
`globdb_species_map.csv`. *Bug fixed:* the link used to go through `globdb_labels.csv`, whose species are mostly
`s__NA`, so only about 30 % of species strings (about half of the relative abundance) joined. The tables must be
recomputed after the fix.

## 2. Labels and partitions (`split_data`)

`label~<target>` are measured values (SRA metadata, oxygen harmonised to umol/kg). `label~<t>_partition` assigns
whole bioprojects to train (80 %) or test (20 %), stratified over the value range, so the test set is a different
set of studies. `labelgrid~<t>` are gridded estimates (WOA/GLODAP ocean, OpenLandMap pH and ERA5-Land soil
temperature on land); they are kept separate because they are modelled values, not measurements.

## 3. Models

* **Feature selection** (Boruta on the training partition only) -> `data/selected_features/{train,test}`.
* **Tuned random forest** (`cv_grid_search`): grid search with 5-fold CV, then 10-fold `cross_val_predict` on train
  ("Train CV") and predictions on the untouched test partition.
* **LOGO / LOGI**: leave-one-group-out retrains without one bioproject / ecoregion / organism / domain and predicts
  it; LOGI trains on a single group. These are the honest "new study / new place" estimates.
* **Species-level temperature (OGT, Tmin, Tmax)** (`scripts/ogt/`): random forests on genome features, with random,
  phylum-grouped and family-grouped CV and the genomeSPOT test genomes (their families removed from training).
  Across-tree spread is saved for uncertainty.
* **Gridded-label experiments** (`scripts/gridded/`): does training on gridded labels help predict *measured* ones?
  Same forest, trained on measured / measured+gridded / gridded only, always scored on measured test samples; gridded
  samples from bioprojects that contain a test sample are removed.

## 4. Model comparison (downstream_analysis)

`inventory` validates inputs; `collect_*` recompute metrics from raw predictions with bootstrap CIs; `score_models`
combines test R2 and mean LOGO R2 (`combined = (test + LOGO)/2`, LOGO excluding `domain`, and `organism` for
oxygen); `select_models` (a checkpoint) picks the best strategy per feature type and the top model per target. Train
CV is shown but is not part of the score. The **validation ladder** shows R2 falling from random CV to the grouped
test split to LOGO, next to metadata-only **baselines** (mean, domain/organism means, a random forest on
lat/lon/depth). The **error analysis** shows where the top model is biased (domain, latitude, depth, year).

## 5. Conformal prediction: what it shows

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

**Prediction intervals for unlabelled samples** (`results/applicability/<target>.csv`): `pred` is the refitted model's prediction,
`halfwidth_pred` the half-width of its predicted-value bin (pooled fallback), `pred_lower`/`pred_upper` the interval, clipped to physical
limits (`applicability.physical_bounds`). `halfwidth_dist` (half-width of its distance bin) is reported alongside, with `p_good` and the class.

**Caveats.** Coverage is marginal (an average over samples, or over the bin) and holds only in expectation. LOGO calibration treats
bioprojects as the unit of shift; other shifts (depth, season) are not covered.

### Reading list: conformal prediction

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

## 6. Applicability domain: which unlabelled samples can be predicted well?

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
6. **Outputs.** `results/applicability/<target>.csv` (scores, `p_good`, expected error, half-width, class, PC1/2),
   `<target>_calibration.csv`, the figure `applicability` (PCA with the unlabelled cloud behind the labelled samples,
   error vs score, score distributions, stacked bars of the class shares overall and by domain) and the table `applicability_summary`.

Reading the result: the kNN score tracks leave-one-bioproject-out error for oxygen (Spearman ~0.57), so confidence
there is informative, and most unlabelled samples (73 %, 84 % of terrestrial ones) are low confidence. For pH the
score is only weakly related to error (~0.15), most samples are classed confident, and the classes should be read
as a weak guide.

## 7. Predictions for unlabelled samples

`predict_unlabelled` refits the selected model on all labelled samples and predicts the rest. Predictions are shrunk towards the training
mean (random forest), the unlabelled population differs from the labelled one, and the applicability-domain classes above should be used to
qualify any map or distribution of predictions.

**Support filter** (`applicability.support_filter`, currently `oxy: organism`). For these targets an unlabelled sample is *supported* only if
its value in the named metadata column also occurs among the labelled samples of the target (a left join on the training metadata); samples
without a value are unsupported. For oxygen and `organism`, 23,462 of 66,992 unlabelled samples are supported (the biome column would keep
43,666 of 70,643, 21,952 have no biome; switch with `support_filter: {oxy: biome}`). All samples are still predicted and carry `supported` in
the prediction file; the prediction figures and tables (`common.loaders.load_top_predictions`) drop unsupported ones, while the applicability
analysis reports both groups: "All" is then the **negative control** (the unfiltered analysis) next to "Supported" and "Unsupported" rows.
The filter does not change what is trained on. For oxygen, supported samples are classed confident or borderline in 55 % of cases, unsupported
ones almost all low (90 %), which is the filter doing what the distance score already suggests.

### Distance and conformal intervals (`distance_conformal`, figure `distance_conformal`)

Question: do samples that sit close to the labelled data get narrower prediction intervals? Everything is evaluated out-of-bioproject (bin
edges, quantiles and the sigma model of a held-out bioproject come from the other bioprojects only), on the distance score of section 6.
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

## 7b. Ensembles, group-specific models and the evaluation harness

Shared harness (`scripts/common/harness.py`): every variant is scored on the same samples overall and **within label strata** (oxygen:
< 25, 25-100, >= 100 umol/kg; `ensemble.strata`), and compared with a reference by paired differences in MAE/RMSE whose 95 % interval comes
from a **cluster bootstrap over bioprojects** (the unit of shift). Results below are provisional: current (old) sample-wise features,
pH and oxygen only (temperature is included automatically once its models exist), `rf` only.

### Ensembles (`ensemble_eval`, figure `ensemble`; `results/ensemble/<target>_{metrics,deltas,test_predictions}.csv`)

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

### Group-specific versus general models (`group_models`, figure `group_models`; `results/group_models/<target>_*.csv`)

For each group (factor domain / biome / organism, groups with >= 100 labelled samples from >= 4 bioprojects) every bioproject of the
group is held out in turn and predicted by: **general** (the existing LOBO prediction), **specific** (same model type and hyper-parameters,
trained on the group's other bioprojects only, trees capped at 150), **indicator** (general training set plus one-hot group columns),
**feed-forward** (group model with the general model's out-of-bioproject prediction as an extra feature), **residual** (group model fitted
to y minus the general prediction, added back), **shrink** (n/(n+100) * specific + rest * general). The general predictions of training
samples are their LOBO predictions (small leak, as above). Pooled paired RMSE differences against the general model (positive = worse):

| | specific | indicator | feed-forward | residual | shrink |
| --- | --- | --- | --- | --- | --- |
| pH, domain (59 bioprojects) | +0.04 (-0.05, +0.13) | +0.00 (-0.02, +0.02) | +0.03 (-0.06, +0.14) | +0.08 (+0.01, +0.17) | +0.01 (-0.05, +0.06) |
| pH, biome (28) | +0.12 (+0.01, +0.31) | -0.00 | +0.10 (+0.01, +0.24) | +0.07 | +0.06 |
| pH, organism (16) | +0.13 (+0.02, +0.29) | +0.01 | +0.12 (+0.03, +0.25) | +0.08 (+0.02, +0.16) | +0.07 |
| Oxygen, domain (8) | -3.3 (-23, +5) | +1.1 (+0.1, +2.7) | +0.7 (-7, +5) | +9.4 (-0.2, +22) | -3.7 (-22, +5) |
| Oxygen, organism (6) | +14 (+2, +24) | +1.2 | +15 (-0, +26) | +3.8 | +12 (+1, +20) |

Groups with enough data are few (pH: 2 domains, 3 biomes, 2 organisms; oxygen: marine only / Gyre / marine metagenome), so these are mostly
**the large terrestrial or marine groups against the rest, not a comparison across biomes**. Findings: specialising never helps
significantly; it usually hurts (pH marine, freshwater, temperate forest) because the group has fewer training bioprojects, and the largest
group (pH terrestrial, 864 samples) is the only one where specific/feed-forward are not worse. Group indicators change nothing.
Feed-forward is not better than the specific model, i.e. the general prediction adds no information a group model cannot already get.
The **residual** model changes the oxygen tail: in the marine domain it lowers the error of samples < 25 umol/kg (MAE 86 -> 62, bias +86 ->
+50, RMSE change -22 with CI -25..-20, n = 46) at the price of the bulk (>= 100: +12, CI +2..+24). Tail stratum sizes are small, so this
is a lead for the tail-weighted loss work and not a result.

### Feature-level ensembles (`feature_ensemble`, figure `feature_ensemble`; `results/ensemble/<target>_feature_{metrics,deltas}.csv`)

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

### Tail-aware training for oxygen (`tail_models`, figure `tail_models`; `results/tail_models/oxy_*.csv`)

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

## 7c. Planned (not started)

* **Re-run after the sample-wise recompute**, with temperature and other model types (gb, elastic net, mlp) included; ensembles and group
  comparisons then use all of them as members.
* **Habitat covariates for the oxygen tail** (depth, ecosystem/ENVO terms) as extra model inputs, tested in the harness against the tail strata.
* Group-model comparison on more groups once more organisms/biomes have >= 4 labelled bioprojects.

## 8. Realised niche analysis (temperature; any sample-level variable)

Per variable (`niche.variables`, results in `results/niche/<variable>/`). Temperature is on; oxygen and pH can be added with
`fundamental: false` (everything except the genome-based comparison, calibration and enrichment then runs unchanged).

**Sample table (`niche_samples`)**. Each sample carries the value of two sample models: `best` = the strongest model of the target
(`select_models`; its applicability analysis supplies the domain class and prediction half-width) and `tax` = the genus-abundance forest,
which uses no genome features. Two quality problems are handled explicitly:
* *degenerate predictions*: a forest gives the same value to every sample with identical inputs (for the genus model, every sample in which none of
  its selected genera occurs: 65.9 degC in ~2,800 samples). A prediction shared by >= `degenerate_min_samples` (20) samples carries no
  sample-specific information and puts a spike into the niche of every species found there. Measured labels are never flagged.
* *domain*: predictions outside the applicability domain (section 6) are less reliable.

**Variants** = `<best|tax>_<none|artefact|strict|soft>`: `none` all supported samples; `artefact` drops degenerate predictions; `strict` also keeps only
measured labels and predictions of the `strict_classes` (confident, borderline); `soft` drops degenerate predictions and down-weights the rest by
min(1, (hw_ref / hw)^2) (hw = distance-based half-width, hw_ref = median of the confident class) instead of discarding samples. A `measured` niche
from measured labels only is the independent reference. `niche.headline` (best_strict) feeds the main columns (`realised_*`), `niche.alternative`
(tax_strict) the second opinion (`alt_*`). Comparing best vs tax at each filter tests whether circularity between genome-feature predictions and
genome-based niches matters; comparing filters shows how much out-of-domain predictions move the niches (`niche_validation`: `variant_summary.csv`,
`variant_agreement.csv`, figure `niche_filtering`). The best-supported variant is the one that agrees most with independent information (measured
optimum, niche from measured labels).

**Realised niche (`realised_niche`)**: per species (SingleM/Sandpiper string) the abundance-weighted q05/q25/q50/q75/q95, mean and study-balanced mean
of the sample values (trace occurrences < `min_relabund` ignored). A species is *supported* with >= 20 samples from >= 3 bioprojects. The dominant habitat
(metagenome type, domain, biome; abundance-weighted) is recorded for the enrichment analysis.

**Uncertainty (`niche_uncertainty`)**: every quantile has a Monte-Carlo bootstrap interval that combines (1) resampling of the studies a species was found in
(cluster bootstrap over bioprojects) and (2) the error of each predicted sample value, drawn from the leave-one-bioproject-out residuals of the sample model in
the same bin of the predicted value (measured labels are not perturbed). Outputs: bootstrap mean, SE and 95 % percentile interval for q05..q95, the
study-balanced mean and the breadth q95 - q05. Prediction errors are drawn independently per sample, so errors that are shared within a study are not
captured; `uncertainty.se_inflation` scales the SEs if `niche_validation` shows they are too small (see below).

**Fundamental niche and calibrated comparison (temperature; `niche_calibration`)**. Predicted Tmin/Topt/Tmax per genome (section 3, averaged per species
string; measured values win). Species are usually found colder than their lab optimum (median about -7 to -8 degC), so a species only *disagrees* when it
leaves the offset expected for its kind. The expected offset is estimated from supported species with a MEASURED optimum with four models, compared by
family-grouped, repeated cross-validation: a single offset (the original baseline), shrunk phylum offsets (empirical Bayes), a linear function of the optimum
(Huber), and both. The best by CV mean absolute error is used (`calibration.offset_model: auto`; `calibration_models.csv`, figure `niche_calibration`).
z = (realised median - optimum - expected offset) / sqrt(tau^2 + SE^2 + rmse_OGT^2 [predicted optima only]), tau = biological spread chosen so the
cross-validated calibration residuals have unit robust SD. The same is done for the alternative sample model and the study-balanced mean. **Calls**:
headline z significant after Benjamini-Hochberg control (`fdr` 0.05) and the other two estimates agree in sign with |z| > `z_threshold`; colder / warmer in
`direction`. The original rule (single offset, no sampling error) is kept as `disagrees_legacy`; `call_comparison.csv` quantifies the change.
`outside_range` flags species with > 50 % of their abundance outside the genome-based [Tmin - e, Tmax + e].

**Breadth**: realised breadth = q95 - q05 (with bootstrap CI) against the genome-based breadth Tmax - Tmin (figure `niche_breadth`). Breadth is estimated from
tail quantiles, so it rises with sampling effort and is inflated by prediction error; compare species at similar sample sizes.

**Validation (`niche_validation`)**: *split-half reliability* (bioprojects randomly divided in two halves, Spearman-Brown corrected correlation of the two
estimates, by statistic and by sample size); *standard-error check* (differences of half-sample medians divided by their combined bootstrap SE should have SD 1;
an SD > 1 means the SEs are too small; the check uses the study bootstrap only because prediction error cannot be split-half validated); *threshold
sensitivity* (min samples x min studies: species kept, calibration offset, correlation with measured optima); best-vs-tax agreement by phylum; the share of
abundance outside the genome range for measured and predicted bounds (`range_coverage.csv`); decomposition of the SE into study sampling and prediction error.

**Enrichment (`niche_enrichment`)**: Fisher exact tests (BH over all tests) of the colder / warmer calls among phyla, classes, dominant metagenome types,
domains and biomes; rank correlation and AUC of genome traits (GenomeSPOT table: genome size, proteins, pI, GRAVY, Zc, thermostable residues, C content) with z,
over all species and over species with a measured optimum only.

**Leave-one-species-out (`loso_niche`)**: removes each species from its own samples and re-predicts with the genus model (median niche shift 0.01 degC). The two
sample models can now be compared directly (above), which makes this check less central.

**Caveats**: realised niches are built from *predicted* sample values (shrunk towards the training mean; a random forest cannot predict outside the measured
range); the offset is calibrated on species with measured optima, which are not a random sample of species; the OGT model error enters through `rmse_OGT`
only for predicted optima; the calibration uses the measured optimum while most species have a predicted one (regression dilution is not corrected).

## 9. Species-level models with KEGG / eggNOG features

The GlobDB annotation files are long (`feature, acc, count`, ~10 GB each). `ogt_annotation_table` streams them once,
keeps the 5,790 temperature-labelled genomes, drops features present in fewer than 1 % of them
(`ogt.min_prevalence`) and pivots to a wide table (`model_training/data/ogt/annotations/{eggnog,kegg}.csv`:
12,878 eggNOG OGs, 14,467 KOs). The sets `eggnog`, `kegg` and `genome_spot_nucleotide_eggnog` are evaluated with the
same schemes (random, family-grouped, genomeSPOT test) as the genome-feature sets and appear in the OGT figures.
They cannot predict all 306k genomes yet because their tables only cover labelled genomes (`OGT_PREDICT_SETS`).

## 10. Predicting the realised temperature range from the genome

`realised_range_models` (in the default targets; `snakemake results/niche/range_models_metrics.csv` runs it alone, config `niche.range_models`).
Question: does the genome carry the information that determines where a species is found, or only its lab optimum?
* **Targets**: realised q05 / q50 / q95 and the breadth q95 - q05 of each well supported species (>= 20 samples, >= 3 bioprojects), headline
  variant of section 8.
* **Predictors** (one genome per species string): `genome_spot_nucleotide`, plus KEGG and eggNOG tables for the
  supported species (`niche_annotation_table`; features present in < 1 % of species dropped; an optional
  `annotation_subsets` list restricts them, e.g. to the COG/KO subset selected in the bioRxiv paper).
* **Validation**: family-grouped 5-fold CV. Reference models: taxonomy-only (nearest rank with training members) and
  `fundamental_niche_only` (linear fit of the realised value on the genome-predicted Topt, Tmin and Tmax: how far the fundamental
  niche alone explains the realised one). Figure `niche_range_models`; switch off with `niche.range_models.enabled: false`.
* **Outputs**: `results/niche/range_models_metrics.csv`, `..._cv_predictions.csv`, and
  `predicted_realised_ranges.csv` (every species with a genome: predicted q05/q50/q95, ready to use in other projects).
* **Interpretation**: if the genome models beat both references, the derived ranges are genomically supported, not
  just a property of where samples happened to be taken.

## 11. Pending and planned

* Recompute everything after the `sample_wise_features` fix and (optionally) with `use_version: v2` species tables.
* Realised ranges for oxygen (needs a taxonomic oxygen model for species occurrence) and the paper's COG/KO subset; oxygen labels from Koldaeva & Szollosi (bioRxiv 10.64898/2026.06.29.735159).
  Data: Zenodo 10.5281/zenodo.21018005 (`data_aerob.tar.gz` 6.5 GB, `data_ogt.tar.gz` 5.6 GB,
  `data_preparation.tar.gz` 0.3 GB with the GTDB metadata; the sandbox has no network, so these must be downloaded
  outside it, e.g. `wget https://zenodo.org/api/records/21018005/files/data_aerob.tar.gz/content`).
  Code: github.com/oist/phenotype_prediction. The paper's labels are binary (oxygen use), so facultative / aerotolerant
  classes have to come from the genome-predicted aerobe probability plus the realised oxygen distribution.
