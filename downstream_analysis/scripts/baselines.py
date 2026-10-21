"""Metadata-only baselines: how much of the label can be predicted without the metagenome?

Evaluated like the real models: fitted on the training partition, scored on the held-out test partition
(bioproject-grouped), and with GroupKFold-by-bioproject CV over all labelled samples (comparable to LOGO-bioproject).

  global_mean     the training mean
  domain_mean     mean per domain (marine / terrestrial / both)
  organism_mean   mean per organism (sample type), global mean if unseen
  geography_rf    random forest on latitude, longitude, |latitude|, depth, domain  (no sequencing data)
"""
import os

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGETS = list(snakemake.params["targets"])
SEED = int(snakemake.params["seed"])
meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000)
meta = meta.with_columns(
    pl.when(pl.col("latitude").abs() > 90).then(None).otherwise(pl.col("latitude")).alias("latitude"),
    pl.when(pl.col("longitude").abs() > 180).then(None).otherwise(pl.col("longitude")).alias("longitude"),
    pl.col("domain").replace_strict({"marine": 0, "terrestrial": 1, "both": 2}, default=-1).alias("domain_code"))

GEO = ["latitude", "longitude", "abs_lat", "depth_m", "domain_code"]


def geo_matrix(df):
    d = df.with_columns(pl.col("latitude").abs().alias("abs_lat"))
    # depth is mostly missing for soil / unreported samples: -1 marks 'unknown'
    return d.select(GEO).with_columns(pl.col("depth_m").fill_null(-1.0), pl.exclude("depth_m").fill_null(-999.0)).to_numpy()


def fit_predict(kind, train, test):
    y = train["y"].to_numpy()
    if kind == "global_mean":
        return np.full(test.height, y.mean())
    if kind in ("domain_mean", "organism_mean"):
        col = "domain" if kind == "domain_mean" else "organism"
        means = train.group_by(col).agg(pl.col("y").mean().alias("m"))
        return test.join(means, on=col, how="left")["m"].fill_null(float(y.mean())).to_numpy()
    rf = RandomForestRegressor(n_estimators=300, max_features=0.6, min_samples_leaf=3, n_jobs=int(snakemake.threads), random_state=SEED)
    return rf.fit(geo_matrix(train), y).predict(geo_matrix(test))


def score(y, p):
    resid = y - p
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"n": len(y), "r2": 1 - float(np.sum(resid ** 2)) / ss, "mae": float(np.mean(np.abs(resid))),
            "rmse": float(np.sqrt(np.mean(resid ** 2)))}


rows = []
for t in TARGETS:
    d = meta.filter(pl.col(f"label~{t}").is_not_null()).with_columns(pl.col(f"label~{t}").alias("y"), pl.col("bioproject").fill_null("NA"))
    train, test = d.filter(pl.col(f"label~{t}_partition") == "train"), d.filter(pl.col(f"label~{t}_partition") == "test")
    for kind in ("global_mean", "domain_mean", "organism_mean", "geography_rf"):
        rows.append({"target": t, "baseline": kind, "validation": "test", **score(test["y"].to_numpy(), fit_predict(kind, train, test))})
        # grouped CV by bioproject over all labelled samples
        preds = np.empty(d.height)
        groups = d["bioproject"].to_numpy()
        for tr, te in GroupKFold(10).split(np.zeros(d.height), groups=groups):
            preds[te] = fit_predict(kind, d[tr.tolist()], d[te.tolist()])
        rows.append({"target": t, "baseline": kind, "validation": "bioproject_cv", **score(d["y"].to_numpy(), preds)})
    logger.info(f"{t}: done")

os.makedirs(os.path.dirname(snakemake.output["baselines"]), exist_ok=True)
out = pl.DataFrame(rows)
out.write_csv(snakemake.output["baselines"])
logger.info("\n" + str(out.filter(pl.col("validation") == "test").select("target", "baseline", "r2", "mae")))
