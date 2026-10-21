"""Final species-level temperature models: fit on all labelled genomes, predict every GlobDB species.

Output per genome: <t>_pred, <t>_sd (across-tree spread) and <t>_measured for t in the configured
targets, plus `labelled` (True when any measured value exists; their predictions are in-sample).
"""
import os

import polars as pl

from common import load_features, make_forest, predict_with_spread
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LABELS = snakemake.input["labels"]
FILES = list(snakemake.input["features"])
CFG = snakemake.params["cfg"]
TARGETS = list(snakemake.params["targets"])
THREADS = snakemake.threads
OUTPUT = snakemake.output["predictions"]


def main():
    labels = pl.read_csv(LABELS)
    accs, names, X = load_features(FILES)
    logger.info(f"{len(accs)} genomes x {len(names)} features")
    index = {a: i for i, a in enumerate(accs)}
    out = pl.DataFrame({"acc": accs})
    for target in TARGETS:
        lab = labels.filter(pl.col(target).is_not_null() & pl.col("acc").is_in(accs))
        rows = [index[a] for a in lab["acc"].to_list()]
        forest = make_forest(CFG, THREADS).fit(X[rows], lab[target].to_numpy())
        mean, sd = predict_with_spread(forest, X)
        measured = out.select("acc").join(lab.select("acc", pl.col(target).alias(f"{target}_measured")), on="acc", how="left")
        out = out.with_columns(pl.Series(f"{target}_pred", mean), pl.Series(f"{target}_sd", sd)).join(
            measured, on="acc", how="left")
        logger.info(f"{target}: trained on {lab.height} genomes")
    out = out.with_columns(pl.any_horizontal([pl.col(f"{t}_measured").is_not_null() for t in TARGETS]).alias("labelled"))
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    out.write_csv(OUTPUT)


if __name__ == "__main__":
    main()
