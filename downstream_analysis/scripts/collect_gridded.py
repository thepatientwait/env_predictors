"""Collect the per-model gridded-label experiment metrics into one table."""
import os

import polars as pl

from common.loaders import combo_frame
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

combos = list(snakemake.params["combos"])
rows = []
for combo, path in zip(combos, snakemake.input["metrics"]):
    rows.append(pl.read_csv(path).with_columns(*[pl.lit(combo[k]).alias(k) for k in ("feature_type", "sub_type", "target", "model")]))
table = pl.concat(rows)
ids = combo_frame(combos, list(snakemake.params["taxonomic"]))
table = table.join(ids, on=["feature_type", "sub_type", "target", "model"], how="left")
os.makedirs(os.path.dirname(snakemake.output["experiments"]), exist_ok=True)
table.write_csv(snakemake.output["experiments"])
