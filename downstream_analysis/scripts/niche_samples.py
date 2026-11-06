"""Sample-level inputs of the realised-niche analysis: one row per sample with the values of both sample models and their quality flags.

Two sample models describe each sample (resolved by the workflow from select_models; models.csv records which):
  best  the strongest model of the target; its applicability analysis supplies `domain_class` of every sample.
  alt   the comparison model: the top model of the model group `best` is not in (best taxonomy model when best uses genome features,
        otherwise the best genome model). Comparing niches built from the two tests whether the (possible) circularity between
        genome-feature predictions and genome-based niches matters.
Quality flags (see common/niche.py):
  degenerate_<model>  the prediction is shared by >= degenerate_min_samples samples (identical model inputs: no information)
  domain_class        confident / borderline / low / out_of_domain (best model's applicability analysis; measured labels are kept)
  supported           false for predictions outside the support filter of the target (e.g. oxygen -> organism)
Prediction half-widths are model diagnostics (applicability analysis) and are NOT used here.

Outputs: samples.csv (sample table), sample_funnel.csv (samples left after each filter, per model), models.csv (the two models).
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
    missing = {"acc", "value", "real_or_pred"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path} is not a predictions table (no column {sorted(missing)}; it has {df.columns[:6]}...). When this is a model-selection table the job was "
                         "submitted from a DAG built before select_models finished: the snakefile changed during the run, or the run started from an older "
                         "snakefile. Rerun from the current snakefile (`serpent --keep-going`) without editing it while jobs are queued.")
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
    alt = load_predictions(snakemake.input["pred_alt"], "alt").select("sample", "value_alt", "degenerate_alt")
    ad = pl.read_csv(snakemake.input["applicability"]).select(pl.col("acc").alias("sample"), "domain_class")
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        pl.col("acc").alias("sample"), "bioproject", "organism", "domain", "biome", "latitude", "longitude").with_columns(
        pl.col("bioproject").fill_null("NA"))
    s = (best.join(alt, on="sample", how="left").join(ad, on="sample", how="left").join(meta, on="sample", how="left")
         .with_columns(pl.col("degenerate_alt").fill_null(False), pl.col("domain_class").fill_null("unknown"),
                       pl.col("bioproject").fill_null("NA")))
    logger.info("domain classes (predictions): " + str(s.filter(~pl.col("real"))["domain_class"].value_counts().sort("count", descending=True).to_dicts()))

    rows = []
    for model in N.MODELS:
        for filt in N.FILTERS:
            v = N.variant_frame(s, model, filt, STRICT)
            rows.append({"model": model, "filter": filt, "n_samples": v.height, "n_measured": int(v["real"].sum()),
                         "n_predicted": int((~v["real"]).sum()), "n_bioprojects": v["bioproject"].n_unique()})
            logger.info(f"{model}_{filt}: {rows[-1]}")
    os.makedirs(os.path.dirname(snakemake.output["samples"]), exist_ok=True)
    s.write_csv(snakemake.output["samples"])
    pl.DataFrame(rows).write_csv(snakemake.output["funnel"])
    pl.DataFrame([{"slot": slot, **spec} for slot, spec in snakemake.params["specs"].items()]).write_csv(snakemake.output["models"])


main()
