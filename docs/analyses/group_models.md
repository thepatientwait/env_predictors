# Group-specific versus general models

`group_models`; figure `group_models`; `results/group_models/`. Uses the shared evaluation harness (`docs/analyses/ensembles.md`).

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).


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
