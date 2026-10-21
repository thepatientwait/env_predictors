"""Shared helpers for the species-level temperature models."""
import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestRegressor


def load_features(files, accs=None):
    """Join species feature tables on acc, optionally keeping only `accs`; nulls/NaN become 0.

    Returns (acc list, feature names, float32 matrix).
    """
    frames = []
    for path in files:
        lazy = pl.scan_csv(path, infer_schema_length=10000)
        if accs is not None:
            lazy = lazy.filter(pl.col("acc").is_in(accs))
        frames.append(lazy.with_columns(pl.exclude("acc").cast(pl.Float32, strict=False)).collect())
    df = frames[0]
    for other in frames[1:]:
        clash = (set(df.columns) & set(other.columns)) - {"acc"}
        df = df.join(other.drop(list(clash)), on="acc", how="inner")
    df = df.sort("acc").with_columns(pl.exclude("acc").fill_null(0.0).fill_nan(0.0))
    names = [c for c in df.columns if c != "acc"]
    return df["acc"].to_list(), names, df.select(names).to_numpy()


def make_forest(cfg, threads):
    return RandomForestRegressor(n_estimators=int(cfg["n_estimators"]), n_jobs=int(threads),
                                 random_state=int(cfg["seed"]), max_features=cfg.get("max_features", 1.0))


def predict_with_spread(forest, X):
    """Mean prediction and across-tree standard deviation."""
    per_tree = np.vstack([tree.predict(X) for tree in forest.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)


def metrics(y, p):
    resid = y - p
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "r2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan,
            "mae": float(np.mean(np.abs(resid))), "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "pcc": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else np.nan}
