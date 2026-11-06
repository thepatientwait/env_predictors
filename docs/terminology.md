# Terminology

DRAFT (2026-10-30): proposed by the agent, to be edited by the project owner. Code and docs should use these terms; where the code
still uses an older name it is listed under "old name". Add new terms here when you introduce them.

## Data units

| term | meaning | old name |
| --- | --- | --- |
| sample | one metagenome (run accession, `acc`) | |
| bioproject | the study a sample belongs to; the unit of resampling and of leave-one-group-out | study, project |
| species | a SingleM/Sandpiper species string (GlobDB taxonomy); the unit of the niche analysis | |
| genome | one GlobDB genome; several can belong to one species | |
| measured label | a sample value taken from the source data | `real` |
| predicted value | a sample value predicted by a sample model | `pred` |
| mixed layer depth (MLD) | depth (m) where potential density has increased by 0.125 kg m-3 relative to 10 m; WOA18 1 degree climatology, monthly; a point is *in the mixed layer* when depth <= MLD (`data_wrangling/scripts/mixed_layer.py`) | |

## Models

| term | meaning | old name |
| --- | --- | --- |
| sample model | model predicting an environmental variable (temp, ph, oxy) of a sample from sample-wise features | |
| best model | the top sample model of a target after `select_models` (score = combined R2, degenerate-share rules) | `best` |
| model group | `taxonomy` (feature type `rank_relabund`: taxonomic abundance only) or `genome` (every other feature type); `scoring.model_groups` | |
| taxonomy model | the top sample model of the taxonomy group (best `rank_relabund` rank by score) | `tax`, genus-abundance model |
| genome model | the top sample model of the genome group | |
| alternative model | the comparison model of the niche analysis: the top model of the model group the best model is NOT in (`alt` in code and in variant names `alt_*`; the columns `alt_q50` ... belong to the alternative VARIANT `alt_strict`) | `tax` |
| OGT model | species-level model predicting optimum growth temperature (and Tmin, Tmax) from genome features | |
| degenerate prediction | prediction shared by >= `degenerate_min_samples` samples, i.e. a model with identical inputs gave the same output; carries no sample-specific information | |
| degenerate share | share of a model's unlabelled samples with an empty or identical selected-feature row (`model_coverage`); models above `scoring.degenerate.max_share` are excluded from model selection | |

## Niche analysis

| term | meaning | old name |
| --- | --- | --- |
| realised niche | abundance-weighted distribution of a sample variable (temperature) over the samples a species occurs in | |
| fundamental niche | growth range predicted from the species' genomes (Tmin, Topt = OGT, Tmax) | genome-based niche |
| realised optimum / q50 | weighted median of the species' sample values | `realised_q50` |
| realised breadth | q95 - q05 of the realised niche | |
| fundamental breadth | Tmax - Tmin | |
| supported species | species with >= `min_samples` samples from >= `min_bioprojects` bioprojects | |
| sample filter | rule choosing which samples enter a niche: `none`, `artefact` (drop degenerate predictions), `strict` (also keep only measured labels and in-domain predictions) | variant filter |
| niche variant | `<model>_<filter>`, `<model>` = `best` or `alt`, e.g. `best_strict` | variant |
| headline variant / alternative variant | variants feeding the main columns (`realised_*`) and the second opinion (`alt_*`) | |
| offset | expected difference realised optimum - fundamental optimum for a species of that kind (estimated on species with a measured optimum) | |
| spread (tau) | biological spread of the difference around the offset, after removing measurement noise | tau |
| niche SE | standard error of one niche statistic of one species from the `niche_uncertainty` bootstrap (study sampling + sample prediction error) | SE, `*_boot_se` |
| niche z-score | (realised optimum - fundamental optimum - offset) / sqrt(spread^2 + niche SE^2 + OGT model error^2) | z |
| deviation flag | species whose niche z-score is significant (BH, `fdr`) and confirmed by the alternative variant and study-balanced mean; direction colder / warmer | call, disagreement |
| legacy rule | the original flag: single offset, no sampling error, |z| > 2 on three estimates | `disagrees_legacy` |

## Uncertainty

| term | meaning |
| --- | --- |
| sample prediction error | error of one predicted sample value; estimated from leave-one-bioproject-out (LOBO) residuals |
| OGT model error (`rmse_OGT`) | family-grouped CV RMSE of the OGT model; applies when a species' optimum is predicted |
| prediction interval / half-width | conformal interval around a prediction; a MODEL DIAGNOSTIC (applicability domain), not used to select or weight samples in the niche analysis |
| applicability domain | region of feature space where a model is expected to predict well (domain classes confident / borderline / low / out_of_domain) |
| cluster bootstrap | resampling of whole bioprojects with replacement |
| regression dilution | attenuation of a fitted relationship when the predictor is noisy; here: offset fitted on measured optima, applied to predicted ones |
