"""Table: how the expected lab-optimum -> realised-niche offset was calibrated, and how the calls changed against the original baseline."""
import os

import polars as pl

from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

models = pl.read_csv(snakemake.input["models"])
comp = pl.read_csv(snakemake.input["comparison"])
fit = pl.read_csv(snakemake.input["fit"])
names = {"global": "Single offset", "phylum": "Offset by phylum (shrunk)", "linear": "Linear in optimum", "linear_phylum": "Linear + phylum"}
t1 = models.select(
    pl.col("model").replace(names).alias("Offset model"), pl.col("n").alias("Calibration species"),
    pl.col("cv_mae").alias("CV MAE (C)"), pl.col("cv_rmse").alias("CV RMSE (C)"), pl.col("cv_robust_sd").alias("CV robust SD (C)"),
    (pl.col("mae_gain_vs_global") * 100).alias("MAE gain vs single offset (%)"),
    pl.when(pl.col("selected")).then(pl.lit("yes")).otherwise(pl.lit("")).alias("Selected"))
write_table(t1, snakemake.params["stem"],
            "Models of the expected offset between a species' measured optimum and the median temperature of the samples it is found in, compared by "
            "family-grouped cross-validation on species with measured optima (5 repeats). MAE = mean absolute error of the held-out offset.",
            "tab:niche_calibration", digits=2)
t2 = comp.select(pl.col("subset").alias("Subset"), pl.col("n_species").alias("Species"), pl.col("legacy").alias("Original rule"),
                 pl.col("new").alias("Calibrated rule"), pl.col("both").alias("Both"), pl.col("legacy_only").alias("Original only"),
                 pl.col("new_only").alias("Calibrated only"))
write_table(t2, snakemake.params["stem"] + "_calls",
            "Species called as disagreeing with their genome-based niche by the original rule (single offset, no sampling error) and by the calibrated rule "
            "(shrunk offset, bootstrap standard errors, FDR control).", "tab:niche_calibration_calls", digits=0)
logger.info("tables written; selected model: " + str(fit["model"][0]))
