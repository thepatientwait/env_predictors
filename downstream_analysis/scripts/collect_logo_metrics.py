"""Collect leave-one-group-out (LOGO) metrics for every model and group factor."""
import os

import polars as pl

from common.naming import split_sub_type
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LOGO_FILES = list(snakemake.input["logo_metrics"])
OUTPUT = snakemake.output["metrics"]
COMBOS = list(snakemake.params["combos"])
TAXONOMIC = list(snakemake.params["taxonomic"])

KEEP = ["r2", "mse", "pcc", "pval", "n_samples", "comment"]


def main():
    frames = []
    for combo, path in zip(COMBOS, LOGO_FILES):
        df = pl.read_csv(path, schema_overrides={"comment": pl.Utf8})
        factors = set(df["factor"].to_list())
        if factors != {combo["group_factor"]}:
            raise ValueError(f"{path}: expected factor {combo['group_factor']}, found {sorted(factors)}")
        aggregate, weight = split_sub_type(combo["feature_type"], combo["sub_type"], TAXONOMIC)
        frames.append(
            df.select([c for c in KEEP if c in df.columns])
            .with_columns(
                pl.lit(combo["feature_type"]).alias("feature_type"),
                pl.lit(combo["sub_type"]).alias("sub_type"),
                pl.lit(combo["target"]).alias("target"),
                pl.lit(combo["model"]).alias("model"),
                pl.lit(aggregate, dtype=pl.Utf8).alias("aggregate"),
                pl.lit(weight, dtype=pl.Utf8).alias("weight"),
                pl.lit(combo["group_factor"]).alias("factor"),
            )
        )
    table = pl.concat(frames, how="diagonal_relaxed")

    keys = ["feature_type", "sub_type", "target", "model"]
    table = table.select(
        keys + ["aggregate", "weight", "factor"] + [c for c in KEEP if c in table.columns]
    ).sort(keys + ["factor"])

    n_null = table["r2"].null_count()
    if n_null:
        logger.warning(f"{n_null} LOGO rows have no r2 (e.g. too few groups); they are ignored in scores")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    table.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT} ({table.height} rows)")


if __name__ == "__main__":
    main()
