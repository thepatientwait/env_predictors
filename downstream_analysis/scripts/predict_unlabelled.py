"""Predict a target for every unlabelled sample with a final model.

The hyper-parameters of the pickled (train-only) best estimator are reused, but the
model is refitted on ALL labelled samples (train + test) before predicting. Only the
selected feature columns are read from the (multi-GB) sample feature table.

Output columns: acc, value, real_or_pred, supported  ('real' = measured label, 'pred' = prediction).
`supported` (predictions only; measured labels are always true): for targets with a support filter (applicability.support_filter,
e.g. oxygen -> organism) an unlabelled sample is supported when its value in that metadata column also occurs among the LABELLED
samples of the target (a left join on the training metadata); a missing value is unsupported. Downstream figures drop unsupported
predictions (common.loaders.load_top_predictions); the applicability analysis keeps them as a negative control.
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl
from sklearn.base import clone

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

MODEL_PICKLE = snakemake.input["model"]
TRAIN = snakemake.input["train"]
TEST = snakemake.input["test"]
FEATURES_CSV = snakemake.input["features"]
METADATA = snakemake.input["metadata"]
OUTPUT = snakemake.output["predictions"]
THREADS = int(snakemake.threads)
TARGET = snakemake.wildcards["target"]
SUPPORT_COLUMN = snakemake.params["support_column"]      # metadata column that must match a labelled sample, or None


def load_labelled():
    frames = [pl.read_csv(p) for p in (TRAIN, TEST)]
    if frames[0].columns != frames[1].columns:
        raise ValueError("train and test selected-feature tables have different columns")
    df = pl.concat(frames).unique("acc", keep="first")
    features = [c for c in df.columns if c not in ("acc", "target")]
    return df, features


def load_feature_table(features, accs):
    """Selected columns only, cast and NaN-filled exactly as in feature_selection."""
    lazy = (
        pl.scan_csv(FEATURES_CSV, infer_schema=False)
        .select(["acc"] + features)
        .filter(pl.col("acc").is_in(accs))
        .with_columns(pl.exclude("acc").cast(pl.Float32, strict=False))
        .with_columns(pl.exclude("acc").fill_null(0.0).fill_nan(0.0))
    )
    return lazy.collect(engine="streaming")


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = pickle.load(open(MODEL_PICKLE, "rb"))

    labelled, features = load_labelled()
    if hasattr(fitted, "feature_names_in_") and list(fitted.feature_names_in_) != features:
        raise ValueError("pickled model features differ from the selected-feature table")
    logger.info(f"{len(features)} features, {labelled.height} labelled samples")

    meta_cols = ["acc", f"label~{TARGET}"] + ([SUPPORT_COLUMN] if SUPPORT_COLUMN else [])
    meta = pl.read_csv(METADATA, infer_schema_length=10000).select(meta_cols)
    unlabelled_accs = meta.filter(pl.col(f"label~{TARGET}").is_null())["acc"].to_list()
    if SUPPORT_COLUMN:
        known = set(meta.filter(pl.col(f"label~{TARGET}").is_not_null())[SUPPORT_COLUMN].drop_nulls().to_list())
        support = dict(zip(meta["acc"], [v in known if v is not None else False for v in meta[SUPPORT_COLUMN]]))
        logger.info(f"support filter on '{SUPPORT_COLUMN}': {len(known)} labelled levels; "
                    f"{sum(support[a] for a in unlabelled_accs)} of {len(unlabelled_accs)} unlabelled samples supported")

    table = load_feature_table(features, unlabelled_accs)
    logger.info(f"{table.height} unlabelled samples with features")

    X_lab = labelled.select(features).fill_null(0.0).to_numpy()
    y_lab = labelled["target"].to_numpy()
    X_new = table.select(features).to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = clone(fitted)
        if "n_jobs" in final.get_params():
            final.set_params(n_jobs=THREADS)
        if "random_state" in final.get_params() and final.get_params()["random_state"] is None:
            final.set_params(random_state=42)
        final.fit(X_lab, y_lab)
        pred = final.predict(X_new)
        # agreement with the train-only model: a sanity check, not an output
        fitted.set_params(**({"n_jobs": THREADS} if "n_jobs" in fitted.get_params() else {}))
        pred_train_only = fitted.predict(X_new)

    r = np.corrcoef(pred, pred_train_only)[0, 1]
    logger.info(f"predictions: mean={pred.mean():.3f} sd={pred.std():.3f}; "
                f"corr with train-only model = {r:.3f}")
    if r < 0.5:
        logger.warning("refitted and train-only predictions disagree strongly (r < 0.5)")

    pred_supported = [support.get(a, False) for a in table["acc"]] if SUPPORT_COLUMN else [True] * table.height
    out = pl.concat([
        pl.DataFrame({"acc": labelled["acc"], "value": y_lab, "real_or_pred": "real", "supported": True}),
        pl.DataFrame({"acc": table["acc"], "value": pred, "real_or_pred": "pred", "supported": pred_supported}),
    ])
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    out.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT}: {labelled.height} real, {table.height} predicted")


if __name__ == "__main__":
    main()
