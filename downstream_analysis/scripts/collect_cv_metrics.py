"""Metrics of the 10-fold cross-validated predictions on the training partition.

Plain random k-fold (not grouped) and the hyper-parameters were tuned on the same data,
so this is an optimistic reference next to the held-out test and LOGO results.
"""
import os

from common.metrics import prediction_metrics_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUT = snakemake.output["metrics"]
table = prediction_metrics_table(
    list(snakemake.params["combos"]), list(snakemake.input["cv_results"]),
    list(snakemake.params["taxonomic"]), snakemake.params["stats"])
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
table.write_csv(OUTPUT)
logger.info(f"wrote {OUTPUT} ({table.height} rows)")
