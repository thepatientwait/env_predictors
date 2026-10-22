"""Table: Correlation of absolute latitude with measured and predicted labels."""
import polars as pl

from common.loaders import load_top_predictions
from common.pred_stats import latitude_rows, with_source
from common.tables import write_table
import os
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGETS = list(snakemake.params["targets"])
df = with_source(load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                                      snakemake.input["metadata"]))
write_table(pl.DataFrame(latitude_rows(df, TARGETS)), snakemake.params["stem"], "Correlation of absolute latitude with measured and predicted labels.", "tab:latitude_stats", digits=3)
