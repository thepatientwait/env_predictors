"""Select the best (aggregate, weight) per feature type and the top model per target."""
import os

import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

SCORES = snakemake.input["scores"]
BEST_STRATEGY = snakemake.output["best_strategy"]
TOP_MODELS = snakemake.output["top_models"]
EXCLUDE = list(snakemake.params["exclude_feature_types"])

# deterministic ordering: score, then test r2, then names (nulls last)
ORDER = ["score", "test_r2", "feature_type", "sub_type", "model"]
DESCENDING = [True, True, False, False, False]


def pick_first(df, group_cols):
    return (df.sort(group_cols + ORDER, descending=[False] * len(group_cols) + DESCENDING, nulls_last=True)
              .group_by(group_cols, maintain_order=True).first())


def main():
    scores = pl.read_csv(SCORES).drop_nulls("score")

    best = pick_first(scores, ["feature_type", "target", "model"]).sort(["target", "score"], descending=[False, True])
    top = pick_first(best.filter(~pl.col("feature_type").is_in(EXCLUDE)), ["target"]).sort("target")

    for path, df in ((BEST_STRATEGY, best), (TOP_MODELS, top)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.write_csv(path)
        logger.info(f"wrote {path} ({df.height} rows)")
    for row in top.iter_rows(named=True):
        logger.info(f"top model for {row['target']}: {row['feature_type']}/{row['sub_type']} "
                    f"({row['model']}) score={row['score']:.3f}")


if __name__ == "__main__":
    main()
