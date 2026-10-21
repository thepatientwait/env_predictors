"""Table: Measured and predicted label summaries for the selected model of each target."""
import polars as pl

from common.loaders import load_top_predictions
from common.pred_stats import summary_rows, with_source
from common.tables import write_table

TARGETS = list(snakemake.params["targets"])
df = with_source(load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                                      snakemake.input["metadata"]))
write_table(pl.DataFrame(summary_rows(df, TARGETS)), snakemake.params["stem"], "Measured and predicted label summaries for the selected model of each target.", "tab:prediction_summary", digits=2)
