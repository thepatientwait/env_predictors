"""Taxonomy-only baselines for the species-level temperature models.

predictor: the mean label of the nearest taxonomic rank that has training members (genus -> family -> order -> class
-> phylum -> global). Under family-grouped CV the genus/family/order/... ranks of a held-out genome are empty by
construction, so the baseline degrades to phylum / global means - exactly the information a genome model must beat.
"""
import os

import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold, KFold
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

RANKS = ["genus", "family", "order", "class", "phylum"]
labels = pl.read_csv(snakemake.input["labels"])
folds, seed = int(snakemake.params["cv_folds"]), int(snakemake.params["seed"])


def predict(train, test, target):
    y = float(train[target].mean())
    pred = np.full(test.height, y)
    for rank in reversed(RANKS):                         # coarse first, finer ranks overwrite
        m = train.group_by(rank).agg(pl.col(target).mean().alias("_m"))
        j = test.select("acc", rank).join(m, on=rank, how="left")["_m"].to_numpy()
        pred = np.where(np.isfinite(j), j, pred)
    return pred


def metrics(y, p):
    r = y - p
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"n": len(y), "r2": 1 - float(np.sum(r ** 2)) / ss, "mae": float(np.mean(np.abs(r))), "rmse": float(np.sqrt(np.mean(r ** 2)))}


rows = []
for target in snakemake.params["targets"]:
    d = labels.filter(pl.col(target).is_not_null()).with_columns(*[pl.col(r).fill_null("NA") for r in RANKS])
    y = d[target].to_numpy()
    for scheme, splitter in (("random", KFold(folds, shuffle=True, random_state=seed).split(d)),
                             ("family", GroupKFold(folds).split(d, groups=d["family"].to_numpy()))):
        p = np.empty(d.height)
        g = np.empty(d.height)
        for tr, te in splitter:
            p[te] = predict(d[tr.tolist()], d[te.tolist()], target)
            g[te] = d[target][tr.tolist()].mean()
        rows.append({"target": target, "scheme": scheme, "baseline": "taxonomy_mean", **metrics(y, p)})
        rows.append({"target": target, "scheme": scheme, "baseline": "global_mean", **metrics(y, g)})
os.makedirs(os.path.dirname(snakemake.output["baselines"]), exist_ok=True)
pl.DataFrame(rows).write_csv(snakemake.output["baselines"])
