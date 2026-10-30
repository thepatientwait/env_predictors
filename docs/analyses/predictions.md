# Predictions for unlabelled samples
Model predictions for every unlabelled sample (`predict_unlabelled`), maps, latitude and temporal trends (`results/predictions/`).

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).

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
