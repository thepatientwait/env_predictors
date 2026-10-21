"""Table: Correlation of absolute latitude with measured and predicted labels."""
import polars as pl

from common.loaders import load_top_predictions
from common.pred_stats import latitude_rows, with_source
from common.tables import write_table

TARGETS = list(snakemake.params["targets"])
df = with_source(load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]),
                                      snakemake.input["metadata"]))
write_table(pl.DataFrame(latitude_rows(df, TARGETS)), snakemake.params["stem"], "Correlation of absolute latitude with measured and predicted labels.", "tab:latitude_stats", digits=3)
