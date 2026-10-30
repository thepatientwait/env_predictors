"""Why are some predictions degenerate? Compare degenerate and other predicted samples on community richness and feature coverage.

A degenerate prediction (`degenerate_<model>` in samples.csv: the model gives the same value to >= `degenerate_min_samples` samples) means the
model sees identical inputs. The hypothesis is poor feature coverage: the sample's community is sparse / low-diversity, or contains none of the
taxa the model selected. Per slot (best, alt) and metric the output compares degenerate with other PREDICTED samples (measured labels excluded):
  n_species          species with relative abundance >= min_relabund in the sample (community richness)
  shannon            Shannon index of the species relative abundances (renormalised within the sample)
  total_relabund     summed relative abundance of the profiled species (how much of the community was classified)
  selected_present   number of the model's selected features that are present (non-zero); rank_relabund models only
  selected_abundance summed abundance of the model's selected features; rank_relabund models only
For every metric: n and median of both groups, AUC = P(metric of a degenerate sample < metric of another sample) (0.5 = no difference, 1 = degenerate
samples always lower) and the two-sided Mann-Whitney U p-value. Only the usual caveat: p-values of ~70,000 samples are tiny for any difference; read the AUC.
"""
import os

import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
SPECS = {r["slot"]: r for r in pl.read_csv(snakemake.input["models"]).iter_rows(named=True)}     # slot -> feature_type, sub_type, target, model, group
FEATURE_PATTERN = snakemake.params["feature_pattern"]      # sample-wise feature table of a model
TRAIN_PATTERN = snakemake.params["train_pattern"]          # its selected-feature (train) table
NON_FEATURES = {"acc", "target"}


def community_metrics(path, min_relabund):
    rel = (pl.scan_csv(path).filter(pl.col("relabund") >= min_relabund)
           .with_columns((pl.col("relabund") / pl.col("relabund").sum().over("sample")).alias("p"))
           .group_by("sample").agg(pl.len().alias("n_species"), pl.col("relabund").sum().alias("total_relabund"),
                                   (-(pl.col("p") * pl.col("p").log()).sum()).alias("shannon")).collect())
    return rel


def compare(df, metric, flag):
    d, o = df.filter(pl.col(flag))[metric].drop_nulls().to_numpy(), df.filter(~pl.col(flag))[metric].drop_nulls().to_numpy()
    if len(d) < 5 or len(o) < 5:
        return dict(metric=metric, n_degenerate=len(d), n_other=len(o), median_degenerate=np.nan, median_other=np.nan, auc=np.nan, p_mannwhitney=np.nan)
    u, p = mannwhitneyu(d, o, alternative="two-sided")
    return dict(metric=metric, n_degenerate=len(d), n_other=len(o), median_degenerate=float(np.median(d)), median_other=float(np.median(o)),
                auc=float(1.0 - u / (len(d) * len(o))), p_mannwhitney=float(p))        # u counts pairs with degenerate > other


def main():
    samples = pl.read_csv(snakemake.input["samples"], infer_schema_length=10000)
    comm = community_metrics(snakemake.input["relabund"], float(CFG["min_relabund"]))
    rows = []
    for slot, spec in SPECS.items():
        flag = f"degenerate_{slot}"
        df = samples.filter(~pl.col("real") & pl.col(f"value_{slot}").is_not_null()).select("sample", flag).join(comm, on="sample", how="left").with_columns(
            pl.col("n_species").fill_null(0), pl.col("total_relabund").fill_null(0.0))
        metrics = ["n_species", "shannon", "total_relabund"]
        if spec["group"] == "taxonomy":
            selected = [c for c in pl.read_csv(TRAIN_PATTERN.format(**spec), n_rows=0).columns if c not in NON_FEATURES]
            x = pl.scan_csv(FEATURE_PATTERN.format(**spec), infer_schema_length=2000).select(["acc"] + selected).collect().with_columns(pl.col(selected).fill_null(0.0))
            vals = x.select(selected).to_numpy().astype(float)
            sel = pl.DataFrame({"sample": x["acc"], "selected_present": (vals > 0).sum(axis=1), "selected_abundance": vals.sum(axis=1)})
            df = df.join(sel, on="sample", how="left")
            metrics += ["selected_present", "selected_abundance"]
        for m in metrics:
            rows.append({"slot": slot, "feature_type": spec["feature_type"], "sub_type": spec["sub_type"], **compare(df, m, flag)})
        logger.info(f"{slot} ({spec['feature_type']}/{spec['sub_type']}): {int(df[flag].sum())} degenerate of {df.height} predicted samples")
    out = pl.DataFrame(rows)
    os.makedirs(os.path.dirname(snakemake.output["diagnostic"]), exist_ok=True)
    out.write_csv(snakemake.output["diagnostic"])
    logger.info("\n" + str(out))


main()
