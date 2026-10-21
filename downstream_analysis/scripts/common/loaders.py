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
