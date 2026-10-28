"""Sample-level inputs of the realised-niche analysis: one row per sample with the values of both sample models and their quality flags.

Two sample models describe each sample:
  best  the strongest model of the target (select_models); the applicability analysis of this model supplies `domain_class`
        and the distance-based prediction half-width of every sample.
  tax   the genus-abundance forest, which uses no genome features. Comparing niches built from the two models tests whether
        the (possible) circularity between genome-feature predictions and genome-based niches matters.
Quality flags (see common/niche.py):
  degenerate_<model>  the prediction is shared by >= degenerate_min_samples samples (identical model inputs: no information)
  domain_class        confident / borderline / low / out_of_domain (best model's applicability analysis; measured labels are kept)
  w_soft              confidence multiplier for the 'soft' variants
  supported           false for predictions outside the support filter of the target (e.g. oxygen -> organism)

Outputs: samples.csv (sample table) and sample_funnel.csv (samples left after each filter, per model).
"""
import os

import numpy as np
import polars as pl

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
MIN_SAMPLES = int(CFG["degenerate_min_samples"])
STRICT = list(CFG["strict_classes"])


def load_predictions(path, name):
    df = pl.read_csv(path)
    if "supported" not in df.columns:
        df = df.with_columns(pl.lit(True).alias("supported"))
    df = df.with_columns((pl.col("real_or_pred") == "real").alias("real"))
    deg = N.degenerate_mask(df["value"].to_numpy(), df["real"].to_numpy(), MIN_SAMPLES)
    logger.info(f"{name}: {df.height} samples ({int(df['real'].sum())} measured); {int(deg.sum())} degenerate predictions"
                + (f", largest shared value {pl.Series(np.round(df['value'].to_numpy()[deg], 6)).mode()[0]:.3f}" if deg.any() else ""))
    return df.with_columns(pl.Series("degenerate", deg)).select(
        pl.col("acc").alias("sample"), pl.col("value").alias(f"value_{name}"), pl.col("degenerate").alias(f"degenerate_{name}"),
        "real", "supported")


def main():
    best = load_predictions(snakemake.input["pred_best"], "best")
    tax = load_predictions(snakemake.input["pred_tax"], "tax").select("sample", "value_tax", "degenerate_tax")
    ad = pl.read_csv(snakemake.input["applicability"]).select(
        pl.col("acc").alias("sample"), "domain_class", pl.col("halfwidth_dist").alias("halfwidth"))
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        pl.col("acc").alias("sample"), "bioproject", "organism", "domain", "biome", "latitude", "longitude").with_columns(
        pl.col("bioproject").fill_null("NA"))
    s = (best.join(tax, on="sample", how="left").join(ad, on="sample", how="left").join(meta, on="sample", how="left")
         .with_columns(pl.col("degenerate_tax").fill_null(False), pl.col("domain_class").fill_null("unknown"),
                       pl.col("bioproject").fill_null("NA")))
    s = s.with_columns(pl.Series("w_soft", N.soft_weights(s["halfwidth"].fill_null(float("nan")).to_numpy(),
                                                          s["domain_class"].to_numpy(), s["real"].to_numpy())))
    logger.info("domain classes (predictions): " + str(s.filter(~pl.col("real"))["domain_class"].value_counts().sort("count", descending=True).to_dicts()))

    rows = []
    for model in N.MODELS:
        for filt in N.FILTERS:
            v = N.variant_frame(s, model, filt, STRICT)
            rows.append({"model": model, "filter": filt, "n_samples": v.height, "n_measured": int(v["real"].sum()),
                         "n_predicted": int((~v["real"]).sum()), "n_bioprojects": v["bioproject"].n_unique(),
                         "effective_n": float(v["wmult"].sum())})
            logger.info(f"{model}_{filt}: {rows[-1]}")
    os.makedirs(os.path.dirname(snakemake.output["samples"]), exist_ok=True)
    s.write_csv(snakemake.output["samples"])
    pl.DataFrame(rows).write_csv(snakemake.output["funnel"])


main()
