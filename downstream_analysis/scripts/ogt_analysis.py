"""Species-level temperature models: performance tables and conformal intervals.

Conformal intervals use the across-tree spread (tree_sd) of the random forest to scale the interval
(locally weighted): |y - yhat| / (tree_sd + eps) on the calibration set gives a quantile q, and the interval is
yhat +- q * (tree_sd + eps). Calibration residuals come from family-grouped CV (the situation for a genome from a
novel lineage); the strict genomeSPOT test genomes (families removed from training) check the coverage.
"""
import os

import numpy as np
import polars as pl

from common.conformal import conformal_quantile, coverage
from common.tables import write_table
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LEVELS = [float(x) for x in snakemake.params["levels"]]
EPS = 0.25   # degC floor on tree spread so that near-unanimous forests do not get zero-width intervals
SETS = list(snakemake.params["sets"])
TARGETS = list(snakemake.params["targets"])
pred_files = dict(zip([(s, t) for s in SETS for t in TARGETS], snakemake.input["predictions"]))
met_files = dict(zip([(s, t) for s in SETS for t in TARGETS], snakemake.input["metrics"]))

perf = pl.concat([pl.read_csv(p) for p in met_files.values()])
perf_out = perf.select(pl.col("features").alias("Feature set"), pl.col("target").alias("Target"), pl.col("scheme").alias("Validation"),
                       pl.col("n_features").alias("Features"), "n", pl.col("r2").alias("R2"), pl.col("mae").alias("MAE"),
                       pl.col("rmse").alias("RMSE"), pl.col("pcc").alias("Pearson r"))
write_table(perf_out, snakemake.params["perf_stem"],
            "Growth-temperature models: performance under random, phylum-grouped, family-grouped CV and on the genomeSPOT test genomes.",
            "tab:ogt_performance", digits=2)

rows = []
for (s, t), path in pred_files.items():
    d = pl.read_csv(path)
    fam = d.filter(pl.col("scheme") == "family")
    rnd = d.filter(pl.col("scheme") == "random")
    test = d.filter(pl.col("scheme") == "test")
    if test.height == 0:
        continue
    r = lambda x: (x["real"] - x["pred"]).abs().to_numpy()
    sd = lambda x: x["tree_sd"].to_numpy() + EPS
    for level in LEVELS:
        a = 1 - level
        for cal_name, cal in (("random_cv", rnd), ("family_cv", fam)):
            q = conformal_quantile(r(cal), a)
            rows.append({"features": s, "target": t, "calibration": cal_name, "scaled": False, "level": level,
                         "coverage": coverage(r(test), q), "width": 2 * q})
            qn = conformal_quantile(r(cal) / sd(cal), a)
            rows.append({"features": s, "target": t, "calibration": cal_name, "scaled": True, "level": level,
                         "coverage": float(np.mean(r(test) <= qn * sd(test))), "width": float(np.mean(2 * qn * sd(test)))})
cov = pl.DataFrame(rows)
os.makedirs(os.path.dirname(snakemake.output["coverage"]), exist_ok=True)
cov.write_csv(snakemake.output["coverage"])
