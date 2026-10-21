"""Evaluate species-level temperature models under increasingly strict validation.

schemes
  random   10-fold CV over genomes
  phylum   GroupKFold(10) by GlobDB phylum
  family   GroupKFold(10) by GlobDB family (the realistic case for novel lineages)
  test     genomeSPOT test genomes; training excludes every family that has a test genome
Per-fold forests also give an across-tree spread for each held-out prediction (used for conformal
intervals downstream).
"""
import os

import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold, KFold

from common import load_features, make_forest, metrics, predict_with_spread
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

LABELS = snakemake.input["labels"]
FILES = list(snakemake.input["features"])
CFG = snakemake.params["cfg"]
TARGET = snakemake.wildcards["ogt_target"]
THREADS = snakemake.threads
OUT_PRED, OUT_METRICS = snakemake.output["predictions"], snakemake.output["metrics"]


def run_folds(splits, X, y, accs, scheme):
    rows = []
    for fold, (tr, te) in enumerate(splits):
        forest = make_forest(CFG, THREADS).fit(X[tr], y[tr])
        pred, sd = predict_with_spread(forest, X[te])
        rows.append(pl.DataFrame({"acc": [accs[i] for i in te], "scheme": scheme, "fold": fold,
                                  "real": y[te], "pred": pred, "tree_sd": sd}))
    return pl.concat(rows)


def main():
    labels = pl.read_csv(LABELS).filter(pl.col(TARGET).is_not_null())
    accs_all, names, X_all = load_features(FILES, labels["acc"].to_list())
    labels = labels.filter(pl.col("acc").is_in(accs_all)).sort("acc")
    assert labels["acc"].to_list() == accs_all, "labels and features disagree on accessions"
    X, y = X_all, labels[TARGET].to_numpy()
    accs = accs_all
    logger.info(f"{TARGET}: {len(accs)} genomes, {len(names)} features")

    out = []
    seed = int(CFG["seed"])
    folds = int(CFG["cv_folds"])
    out.append(run_folds(KFold(folds, shuffle=True, random_state=seed).split(X), X, y, accs, "random"))
    for rank in ("phylum", "family"):
        groups = labels[rank].fill_null("NA").to_numpy()
        n = min(folds, len(set(groups)))
        out.append(run_folds(GroupKFold(n).split(X, y, groups), X, y, accs, rank))

    test_mask = (labels["partition"] == "test").fill_null(False).to_numpy()
    test_families = set(labels.filter(pl.col("partition") == "test")["family"].to_list())
    if test_mask.sum() > 0:
        train_mask = ~np.isin(labels["family"].fill_null("NA").to_numpy(), list(test_families))
        logger.info(f"strict test: {int(test_mask.sum())} test genomes; training {int(train_mask.sum())} genomes "
                    f"after removing {len(test_families)} test families")
        out.append(run_folds([(np.where(train_mask)[0], np.where(test_mask)[0])], X, y, accs, "test"))

    pred = pl.concat(out)
    summary = pl.DataFrame([{"scheme": s, **metrics(g["real"].to_numpy(), g["pred"].to_numpy())}
                            for (s,), g in pred.group_by("scheme", maintain_order=True)]).with_columns(
        pl.lit(TARGET).alias("target"), pl.lit(snakemake.wildcards["ogt_features"]).alias("features"),
        pl.lit(len(names)).alias("n_features"))
    for path in (OUT_PRED, OUT_METRICS):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    pred.write_csv(OUT_PRED)
    summary.write_csv(OUT_METRICS)
    logger.info("\n" + str(summary.select("scheme", "n", "r2", "mae", "pcc")))


if __name__ == "__main__":
    main()
