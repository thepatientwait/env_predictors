"""Does training on gridded (climatology / model) labels help predict *measured* values?

For one (feature set, target, model) the same model (type and hyper-parameters from the grid search) is
trained on four label pools and evaluated on the same MEASURED held-out test samples:

  measured_only          measured training partition (the standard model)
  measured_plus_gridded  measured training partition + gridded-labelled samples
  gridded_only           gridded-labelled samples only (transfer to measured data)

Leakage control: gridded samples from any bioproject that contains a measured test sample are removed,
and samples that have a measured label are never used with their gridded value. Large gridded pools are
subsampled (`max_gridded_train`, seeded). Only the selected features of the standard model are used.
"""
import os

import numpy as np
import polars as pl
import yaml

from microbiome_ml.train import model_zoo
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TRAIN, TEST = snakemake.input["train"], snakemake.input["test"]
FEATURES_CSV, METADATA, HYPER = snakemake.input["features"], snakemake.input["metadata"], snakemake.input["hyperparams"]
CFG = snakemake.params["cfg"]
TARGET = snakemake.wildcards["target"]
MODEL = snakemake.wildcards["model"]
THREADS = snakemake.threads
OUT_METRICS, OUT_PRED = snakemake.output["metrics"], snakemake.output["predictions"]


def metrics(y, p):
    resid = y - p
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"r2": 1 - float(np.sum(resid ** 2)) / ss_tot, "mae": float(np.mean(np.abs(resid))),
            "rmse": float(np.sqrt(np.mean(resid ** 2))), "pcc": float(np.corrcoef(y, p)[0, 1])}


def stream_rows(path, wanted, columns):
    """DataFrame (acc + `columns` as Float32; empty / NaN -> 0) for the lines of `path` whose first field is in `wanted`."""
    with open(path) as handle:
        header = handle.readline().rstrip("\n").split(",")
        pos = {name: i for i, name in enumerate(header)}
        idx = [pos[c] for c in columns]
        accs, rows = [], []
        for line in handle:
            acc = line[:line.index(",")]
            if acc not in wanted:
                continue
            fields = line.rstrip("\n").split(",")
            rows.append([float(fields[i]) if fields[i] not in ("", "NaN", "nan") else 0.0 for i in idx])
            accs.append(acc)
    return pl.DataFrame(np.array(rows, dtype=np.float32), schema=columns).with_columns(pl.Series("acc", accs)).select(["acc"] + columns)


def make_model(params):
    """A fresh model of the wildcard's type with the tuned hyper-parameters (seed and threads where the type has them)."""
    est = model_zoo.build(MODEL, **params)
    extra = {k: v for k, v in (("random_state", int(CFG["seed"])), ("n_jobs", int(THREADS))) if k in est.get_params()}
    return est.set_params(**extra)


def main():
    params = yaml.safe_load(open(HYPER))
    train, test = pl.read_csv(TRAIN), pl.read_csv(TEST)
    features = [c for c in train.columns if c not in ("acc", "target")]
    meta = pl.read_csv(METADATA, infer_schema_length=10000).select(
        "acc", "bioproject", f"label~{TARGET}", f"label~{TARGET}_source", f"labelgrid~{TARGET}")

    test_bioprojects = set(meta.filter(pl.col("acc").is_in(test["acc"]))["bioproject"].drop_nulls())
    pool = meta.filter((pl.col(f"label~{TARGET}_source") == "gridded")
                       & pl.col(f"labelgrid~{TARGET}").is_not_null()
                       & ~pl.col("bioproject").is_in(list(test_bioprojects)))
    logger.info(f"gridded pool: {pool.height} samples after removing {len(test_bioprojects)} test bioprojects")
    if pool.height > int(CFG["max_gridded_train"]):
        pool = pool.sample(int(CFG["max_gridded_train"]), seed=int(CFG["seed"]))
        logger.info(f"subsampled to {pool.height}")

    # Stream the (multi-GB, thousands of columns) sample feature table line by line: only rows of pooled samples
    # are split into fields, so memory stays small even for the largest feature sets (KEGG: ~9 GB of text).
    feats = stream_rows(FEATURES_CSV, set(pool["acc"].to_list()), features)
    grid = pool.join(feats, on="acc", how="inner")
    logger.info(f"gridded samples with features: {grid.height}")

    X_meas, y_meas = train.select(features).fill_null(0.0).to_numpy(), train["target"].to_numpy()
    X_grid, y_grid = grid.select(features).to_numpy(), grid[f"labelgrid~{TARGET}"].to_numpy()
    X_test, y_test = test.select(features).fill_null(0.0).to_numpy(), test["target"].to_numpy()

    experiments = {
        "measured_only": (X_meas, y_meas),
        "measured_plus_gridded": (np.vstack([X_meas, X_grid]), np.concatenate([y_meas, y_grid])),
        "gridded_only": (X_grid, y_grid),
    }
    rows, preds = [], []
    for name, (X, y) in experiments.items():
        model = make_model(params).fit(X, y)
        p = model.predict(X_test)
        rows.append({"experiment": name, "n_train": len(y), "n_measured_train": len(y_meas) if "measured" in name else 0,
                     "n_gridded_train": grid.height if "gridded" in name else 0, "n_test": len(y_test),
                     **metrics(y_test, p)})
        preds.append(pl.DataFrame({"acc": test["acc"], "experiment": name, "real": y_test, "pred": p}))
        logger.info(f"{name}: n_train={len(y)} r2={rows[-1]['r2']:.3f} mae={rows[-1]['mae']:.3f}")
    for path in (OUT_METRICS, OUT_PRED):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    pl.DataFrame(rows).write_csv(OUT_METRICS)
    pl.concat(preds).write_csv(OUT_PRED)


if __name__ == "__main__":
    main()
