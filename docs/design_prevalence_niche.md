# Design: prevalence-based temperature niche (draft, 2026-11-24)

Status: design plus a prototype (outside the repo) on 53 species and a prototype of figure N-2. The only pipeline change is the ERA5-Land download rule (`era5_land_global`, data_wrangling).

## Why

The realised niche in `realised_niche.py` is the abundance-weighted quantiles of the temperatures of the samples a species occurs in. That mixes two things: where the species
is, and where samples were taken. Hot samples are 3 % of the data (2,314 of 71,415 at 45 °C or more), so a species found at the same rate everywhere has a median near 20 °C.
*Thermus thermophilus* is the example: detected in 0.5 to 1.2 % of samples at every temperature from 0 to 45 °C, 0.74 % at 60 to 80 °C, none above 80 °C, median 22.8 °C.

## Definition

For one niche variant (headline: best_strict) and every species:

* `A_b`: number of samples in temperature bin `b` (5 °C bins, from all supported samples, whether or not the species is there). Bins with `A_b` < 30 are dropped.
* `D_b`: samples in bin `b` where the species is detected (relative abundance >= 0.001, the existing threshold).
* Prevalence `p_b = D_b / A_b`; overall prevalence `p`; enrichment ratio `R_b = p_b / p`.
* Intervals: cluster bootstrap over bioprojects (resample bioprojects, recompute `A_b` and `D_b`), so a study with 200 samples at one temperature cannot dominate a bin.

Summaries per species, all from `R_b` and its interval:

| Summary | Meaning |
| --- | --- |
| preferred range | bins where the lower interval of `R_b` is above 1 |
| peak bin | bin with the largest `R_b` among bins with at least 5 detections |
| informativeness | KS distance between the temperatures of its detections and of all samples (0 = no preference), with a bootstrap interval |
| overlap | `R` inside [Tmin, Tmax] against outside (genome-based range) |
| below / above | share of detections below Tmin and above Tmax, against the background share |

The abundance-weighted niche stays for comparison (call it the occurrence-weighted niche). Quantiles of the reweighted distribution are NOT reported: with 4 to 7 detections in a
bin of about 950 samples they are unstable (*Thermus* q95 came out at 74 °C from 7 detections).

## Prototype results (53 species with a measured optimum and at least 200 samples)

* KS distance below 0.15 (close to the background): 8 of 53; at least 0.3 (clear preference): 27 of 53. *Thermus* is 0.09 and *Cognaticolwellia polaris* 0.69.
* Correcting for availability moves the median toward the lab optimum (median difference -8.9 to -5.9 °C) but does not make it track the optimum: Pearson r with the optimum
  is 0.24 raw and 0.26 corrected. A large offset remains.
* The prevalence peak sits at 10 to 30 °C for most species (matches the median), at under 10 °C for several marine species, and at 30 to 60 °C for *Planifilum*, *Comamonas*,
  *Bacteroides graminisolvens* and *Macellibacteroides*.

## Figure N-2 (two-panel design, prototype 2026-11-25)

Plotting prevalence in % of samples made the medians look wrong: the median is a quantile of where the detections fall, which follows where samples exist, while prevalence divides that out. The two do not belong on one axis. The figure now has:

* **A, coverage:** our marine samples against the area-weighted real ocean (WOA23 annual climatology, surface and 0 to 200 m). Marine samples are close to the 0 to 200 m ocean (binned KS 0.10; 0.19 against the surface), over-sampled at 5 to 20 °C and under-sampled in warm tropical surface water; 30 to 60 degrees latitude holds 42 % of samples but 13 % of ocean area. The land panel needs a global ERA5-Land grid (download rule `era5_land_global_all`, 2009 to 2024, soil levels 1 to 4).
* **B to D, per species, top:** detections and all samples as shares summing to 1, with both medians, Tmin to Tmax and the optimum. The medians are valid here.
* **B to D, per species, bottom:** enrichment `R_b = p_b / p` on a log axis (1 = no preference) with the 95 % bioproject-bootstrap band. Filled points have at least 5 detections in the bin, hollow ones fewer.

What it shows: *Cognaticolwellia* is enriched about 10 times at 0 to 5 °C (robust), *Planifilum* about 8 times at 35 to 50 °C, and *Thermus* is not enriched below 40 °C; its 70 to 75 °C point (3 detections in 3 bioprojects, 151 samples) is hollow and its band includes 1, so it is not evidence of a preference.

To fix in the real figure: density panels over 0 to 60 °C (the hot tail is invisible), marine panel A against all-sample panels B to D (not aligned yet).

## Integration

* New rule `niche_prevalence` in `downstream_analysis/snakefile` (inputs `samples.csv`, `RELABUND_SPP`, the OGT range from `species_niche.csv`; outputs `prevalence_curves.csv`,
  `prevalence_summary.csv`), script `scripts/niche_prevalence.py`, helpers in `scripts/common/niche.py` with a unit test.
* Bootstrap as a sparse matrix product: species x samples (detections) times a per-replicate bioproject multiplicity vector; 200 replicates for about 36,000 species fits in the
  memory of `niche_uncertainty`.
* Figure `fig_niche_prevalence` (N-2 in `publication_figures.md`).

## Open questions

1. Bin width (5 °C here) and the minimum samples per bin.
2. Detection depends on sequencing depth: restrict to samples above a depth or read count?
3. Hot samples are predicted about 8 °C too cool (real 78 °C, predicted 70 °C for the labelled samples at 60 °C and above): calibrate the hot tail, or define the bins on the
   predicted scale and say so?
4. Land: annual and diurnal ranges from ERA5-Land are available for 38,106 samples (53 %); use them as a second axis, not as a replacement.
