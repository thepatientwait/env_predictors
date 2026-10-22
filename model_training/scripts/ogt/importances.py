"""Impurity importances of the final species-level temperature forest (fit on all labelled genomes)."""
import os

import polars as pl

from common import load_features, make_forest
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["ogt_target"]
labels = pl.read_csv(snakemake.input["labels"]).filter(pl.col(TARGET).is_not_null())
accs, names, X = load_features(list(snakemake.input["features"]), labels["acc"].to_list())
labels = labels.filter(pl.col("acc").is_in(accs)).sort("acc")
forest = make_forest(snakemake.params["cfg"], snakemake.threads).fit(X, labels[TARGET].to_numpy())
out = pl.DataFrame({"feature": names, "importance": forest.feature_importances_}).sort("importance", descending=True)
os.makedirs(os.path.dirname(snakemake.output["importances"]), exist_ok=True)
out.write_csv(snakemake.output["importances"])
logger.info(f"{TARGET}: {out.height} features; top: {out['feature'][:3].to_list()}")
