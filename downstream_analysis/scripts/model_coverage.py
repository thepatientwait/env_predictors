"""Input coverage of one model's selected features: how many unlabelled samples give the model (almost) no information?

A random forest maps identical inputs to identical outputs. Samples in which none of the model's selected features is present (e.g. none of
the selected genera occurs) all receive the same prediction: a *degenerate prediction* (see docs/terminology.md). This script finds them
WITHOUT the fitted model, from the feature table restricted to the model's selected features, so every candidate model of the model selection
can be checked cheaply (one pass over the feature table per feature set and target; models of different algorithms share the inputs).

Per sample of the selected-feature table (restricted to unlabelled samples; measured labels are never degenerate):
  empty        all selected features are zero or missing (no usable input)
  shared_row   the selected-feature row is identical to the rows of >= `min_samples` other unlabelled samples (the same criterion as
               `common.niche.degenerate_mask`, applied to inputs instead of outputs)
The input check is a lower bound of the share of identical PREDICTIONS (different rows can still fall into the same leaves).
Output (one row): n_features, n_unlabelled, n_empty, empty_share, n_degenerate, degenerate_share, largest_group, median_nonzero_features.
`degenerate_share` is what model selection compares with its threshold.
"""
import os

import numpy as np
import polars as pl

from common.wide_csv import read_wide_csv
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

FEATURES = snakemake.input["features"]
TRAIN = snakemake.input["train"]
TEST = snakemake.input["test"]
OUTPUT = snakemake.output["coverage"]
KEY = dict(snakemake.params["key"])                 # feature_type, sub_type, target
MIN_SAMPLES = int(snakemake.params["min_samples"])
NON_FEATURES = {"acc", "target"}


def main():
    header = pl.read_csv(TRAIN, n_rows=0).columns
    selected = [c for c in header if c not in NON_FEATURES]
    labelled = set()
    for path in (TRAIN, TEST):
        labelled |= set(pl.read_csv(path, columns=["acc"])["acc"].to_list())
    labelled_list = sorted(labelled)
    logger.info(f"{KEY}: {len(selected)} selected features, {len(labelled)} labelled samples")

    # selected columns of the unlabelled samples, read row by row (see common/wide_csv.py for why); empty cells are NaN, which counts as
    # absent below, exactly as the 0.0 the old null fill gave
    x = read_wide_csv(FEATURES, selected, labelled, keep_samples=False)
    logger.info(f"read {len(selected)} selected features; {x.height} unlabelled samples")
    n = x.height
    vals = x.select(selected).to_numpy()
    present = np.isfinite(vals) & (vals != 0)      # NaN counts as absent
    nonzero = present.sum(axis=1)
    empty = nonzero == 0
    # identical rows <-> identical projections onto a fixed random vector (exactly equal for equal rows; collisions of different rows are negligible)
    codes = np.nan_to_num(vals, nan=0.0) @ np.random.default_rng(0).normal(size=vals.shape[1]) if n else np.array([])
    _, inv, cnt = np.unique(codes, return_inverse=True, return_counts=True)
    shared = cnt[inv] >= MIN_SAMPLES
    row = {**KEY, "n_features": len(selected), "n_unlabelled": n, "n_empty": int(empty.sum()),
           "empty_share": float(empty.mean()) if n else float("nan"),
           "n_degenerate": int(shared.sum()), "degenerate_share": float(shared.mean()) if n else float("nan"),
           "largest_group": int(cnt.max()) if n else 0, "median_nonzero_features": float(np.median(nonzero)) if n else float("nan")}
    logger.info(str(row))
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    pl.DataFrame([row]).write_csv(OUTPUT)


main()
