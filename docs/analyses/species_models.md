# Species-level models (OGT) with KEGG / eggNOG features

Growth temperature models of species (the fundamental niche) with annotation features.

Terms: `docs/terminology.md`. Overview of all analyses: `docs/analyses/overview.md`. Moved from `docs/analysis_steps.md` on 2026-10-30; numbers are from the test subset on the old features (provisional).


The GlobDB annotation files are long (`feature, acc, count`, ~10 GB each). `ogt_annotation_table` streams them once,
keeps the 5,790 temperature-labelled genomes, drops features present in fewer than 1 % of them
(`ogt.min_prevalence`) and pivots to a wide table (`model_training/data/ogt/annotations/{eggnog,kegg}.csv`:
12,878 eggNOG OGs, 14,467 KOs). The sets `eggnog`, `kegg` and `genome_spot_nucleotide_eggnog` are evaluated with the
same schemes (random, family-grouped, genomeSPOT test) as the genome-feature sets and appear in the OGT figures.
They cannot predict all 306k genomes yet because their tables only cover labelled genomes (`OGT_PREDICT_SETS`).
