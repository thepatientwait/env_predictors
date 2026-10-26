"""Loaders returning tidy polars frames."""
import polars as pl

from common.naming import feature_label, split_sub_type, strategy_label


def combo_frame(combos, taxonomic_types):
    """Identity columns shared by every collected table, one row per combo."""
    rows = []
    for c in combos:
        aggregate, weight = split_sub_type(c["feature_type"], c["sub_type"], taxonomic_types)
        rows.append({**c, "aggregate": aggregate, "weight": weight})
    return pl.DataFrame(
        rows,
        schema_overrides={"aggregate": pl.Utf8, "weight": pl.Utf8},
        infer_schema_length=None,
    )


def read_predictions(path):
    df = pl.read_csv(path)
    missing = {"acc", "real", "pred"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return df.drop_nulls(["real", "pred"])


ID_COLS = ["feature_type", "sub_type", "aggregate", "weight", "target", "model"]


def add_labels(df, taxonomic_types=("rank_relabund",)):
    """Add display columns `feature_label` and `strategy`."""
    return df.with_columns(
        pl.struct(["feature_type", "sub_type"]).map_elements(
            lambda s: feature_label(s["feature_type"], s["sub_type"], taxonomic_types),
            return_dtype=pl.Utf8,
        ).alias("feature_label"),
        pl.struct(["aggregate", "weight"]).map_elements(
            lambda s: strategy_label(s["aggregate"], s["weight"]), return_dtype=pl.Utf8,
        ).alias("strategy"),
    )


def load_top_predictions(top_models_csv, prediction_files, metadata_csv, include_unsupported=False):
    """Predictions of each target's top model joined to sample metadata.

    `prediction_files` must be in the row order of `top_models_csv` (the snakefile
    builds it that way). Columns: target, feature_type, sub_type, model, acc, value,
    real_or_pred, domain (display names), latitude, longitude, depth_m, year.
    Predictions flagged `supported == false` (applicability.support_filter) are dropped unless `include_unsupported`.
    """
    from common.naming import DOMAIN_NAMES

    top = pl.read_csv(top_models_csv)
    if top.height != len(prediction_files):
        raise ValueError(f"{top.height} top models but {len(prediction_files)} prediction files")
    meta = pl.read_csv(metadata_csv, infer_schema_length=10000).select(
        "acc", "domain", "latitude", "longitude", "depth_m", "year"
    ).with_columns(pl.col("domain").replace_strict(DOMAIN_NAMES, default="Ambiguous"))
    # a few samples carry impossible coordinates (e.g. latitude -620): treat as missing
    bad = meta.filter((pl.col("latitude").abs() > 90) | (pl.col("longitude").abs() > 180)).height
    if bad:
        import logging
        logging.getLogger("loaders").warning(f"{bad} samples with out-of-range coordinates set to null")
    meta = meta.with_columns(
        pl.when(pl.col("latitude").abs() > 90).then(None).otherwise(pl.col("latitude")).alias("latitude"),
        pl.when(pl.col("longitude").abs() > 180).then(None).otherwise(pl.col("longitude")).alias("longitude"))
    frames = []
    for row, path in zip(top.iter_rows(named=True), prediction_files):
        preds = pl.read_csv(path)
        missing = {"acc", "value", "real_or_pred"} - set(preds.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if "supported" in preds.columns and not include_unsupported:
            dropped = preds.filter(~pl.col("supported")).height
            if dropped:
                import logging
                logging.getLogger("loaders").info(f"{row['target']}: {dropped} unsupported predictions dropped")
            preds = preds.filter(pl.col("supported"))
        frames.append(preds.drop("supported", strict=False).with_columns(
            pl.lit(row["target"]).alias("target"), pl.lit(row["feature_type"]).alias("feature_type"),
            pl.lit(row["sub_type"]).alias("sub_type"), pl.lit(row["model"]).alias("model")))
    return pl.concat(frames).join(meta, on="acc", how="left")
