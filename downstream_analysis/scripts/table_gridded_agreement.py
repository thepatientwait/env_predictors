"""How good are the gridded labels? (a) against measured values where both exist; (b) against the
predictions of the selected models on samples that have only a gridded label (independent check)."""
import numpy as np
import polars as pl

from common.loaders import load_top_predictions
from common.naming import TARGET_LABELS
from common.tables import write_table
import os
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGETS = list(snakemake.params["targets"])
meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000)


def stats(truth, est):
    truth, est = np.asarray(truth, float), np.asarray(est, float)
    if len(truth) < 5:
        return {"n": len(truth), "pearson r": None, "R2 (estimate vs truth)": None, "bias": None, "MAE": None}
    resid = est - truth
    ss = float(np.sum((truth - truth.mean()) ** 2))
    return {"n": len(truth), "pearson r": float(np.corrcoef(truth, est)[0, 1]),
            "R2 (estimate vs truth)": 1 - float(np.sum(resid ** 2)) / ss if ss > 0 else None,
            "bias": float(resid.mean()), "MAE": float(np.abs(resid).mean())}


rows = []
for t in TARGETS:
    grid, product = f"labelgrid~{t}", f"labelgrid~{t}_product"
    if grid not in meta.columns:
        continue
    both = meta.filter(pl.col(f"label~{t}").is_not_null() & pl.col(grid).is_not_null())
    for prod in ["all"] + sorted(both[product].drop_nulls().unique().to_list()):
        sub = both if prod == "all" else both.filter(pl.col(product) == prod)
        rows.append({"Target": TARGET_LABELS.get(t, t), "Comparison": "gridded vs measured", "Product": prod,
                     **stats(sub[f"label~{t}"], sub[grid])})

preds = load_top_predictions(snakemake.input["top_models"], list(snakemake.input["predictions"]), snakemake.input["metadata"])
only = (meta.filter(pl.col("label~ph_source") == "gridded").select("acc") if False else None)
for t in TARGETS:
    grid, product = f"labelgrid~{t}", f"labelgrid~{t}_product"
    if grid not in meta.columns:
        continue
    p = (preds.filter((pl.col("target") == t) & (pl.col("real_or_pred") == "pred"))
              .join(meta.select("acc", grid, product), on="acc", how="inner").drop_nulls(grid))
    for prod in ["all"] + sorted(p[product].drop_nulls().unique().to_list()):
        sub = p if prod == "all" else p.filter(pl.col(product) == prod)
        rows.append({"Target": TARGET_LABELS.get(t, t), "Comparison": "model prediction vs gridded", "Product": prod,
                     **stats(sub[grid], sub["value"])})

write_table(pl.DataFrame(rows, infer_schema_length=None), snakemake.params["stem"],
            "Agreement of gridded labels with measured values, and of model predictions with gridded labels "
            "(estimate = gridded or predicted value; truth = measured or gridded value as stated).",
            "tab:gridded_agreement", digits=2)
