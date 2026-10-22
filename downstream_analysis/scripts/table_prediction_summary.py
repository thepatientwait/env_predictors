"""Table: Measured and predicted label summaries for the selected model of each target."""
import polars as pl

from common.loaders import load_top_predictions
from common.pred_stats import summary_rows, with_source
from common.tables import write_table
import os
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGETS = list(snakemake.params["targets"])
df = with_source(load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                                      snakemake.input["metadata"]))
write_table(pl.DataFrame(summary_rows(df, TARGETS)), snakemake.params["stem"], "Measured and predicted label summaries for the selected model of each target.", "tab:prediction_summary", digits=2)
