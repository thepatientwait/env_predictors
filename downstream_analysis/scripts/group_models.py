"""Group-specific versus general models for the top model of one target.

For every group factor (domain, biome, organism, ...) and every group g that is large enough, each bioproject b of g is held out and
predicted by

  general      the existing leave-one-bioproject-out prediction (model trained on all other bioprojects)
  specific     a model of the same type/hyper-parameters trained on the OTHER bioprojects of g only
  indicator    the general training set (all other bioprojects) plus one-hot indicators of the group
  feedforward  a group model that gets the general model's out-of-bioproject prediction as an extra feature
  residual     a group model fitted to (y - general prediction), added back to the general prediction
  shrink       w * specific + (1 - w) * general with w = n_g / (n_g + shrink_k)

All variants use the top model's selected features. The "general prediction" of a TRAINING sample is its own leave-one-bioproject-out
prediction (made by a model that did not see its bioproject); for strictness it should also not have seen b, which would need a
model per pair of bioprojects. That small leak (b's labels reached the general predictions of other bioprojects) favours
feedforward/residual slightly and is noted in the docs.

Metrics overall and per label stratum; paired differences against `general` with a cluster bootstrap over bioprojects, per group and
pooled over the groups of each factor.
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl
from sklearn.base import clone

from common.harness import metrics_table, paired_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["target"]
CFG = snakemake.params["cfg"]
THREADS = int(snakemake.threads)
EDGES = [float(e) for e in (CFG["strata"].get(TARGET) or [])]
FACTORS = list(CFG["group_factors"])
MIN_N, MIN_BP = int(CFG["min_group_samples"]), int(CFG["min_group_bioprojects"])
SHRINK_K = float(CFG["shrink_k"])
MAX_TREES = int(CFG["max_trees"])
SEED = int(CFG["seed"])
VARIANTS = ["general", "specific", "indicator", "feedforward", "residual", "shrink"]


def make_model(base):
    m = clone(base)
    params = m.get_params()
    if "n_jobs" in params:
        m.set_params(n_jobs=THREADS)
    if "n_estimators" in params and int(params["n_estimators"]) > MAX_TREES:
        m.set_params(n_estimators=MAX_TREES)
    if "random_state" in params:
        m.set_params(random_state=SEED)
    return m


def fit_predict(base, X_tr, y_tr, X_te):
    m = make_model(base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X_tr, y_tr)
        return m.predict(X_te)


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = pickle.load(open(snakemake.input["model"], "rb"))
    train = pl.read_csv(snakemake.input["train"])
    features = [c for c in train.columns if c not in ("acc", "target")]
    lobo = pl.read_csv(snakemake.input["lobo"]).drop_nulls(["real", "pred"]).select("acc", pl.col("pred").alias("general"))
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        "acc", pl.col("bioproject").fill_null("NA"), *[pl.col(f) for f in FACTORS])
    df = train.join(lobo, on="acc", how="inner").join(meta, on="acc", how="left")
    X = df.select(features).fill_null(0.0).to_numpy().astype(np.float32)
    y, gen, bp = df["target"].to_numpy(), df["general"].to_numpy(), df["bioproject"].to_numpy()
    logger.info(f"{TARGET}: {df.height} samples, {len(features)} features, {len(np.unique(bp))} bioprojects")

    rows = []                       # one row per (factor, group, held-out sample)
    for factor in FACTORS:
        lev = df[factor].to_numpy()
        valid = np.array([v is not None for v in lev])
        stats = (pl.DataFrame({"g": lev[valid], "bp": bp[valid]}).group_by("g")
                 .agg(pl.len().alias("n"), pl.col("bp").n_unique().alias("nbp")))
        groups = stats.filter((pl.col("n") >= MIN_N) & (pl.col("nbp") >= MIN_BP))["g"].to_list()
        logger.info(f"{factor}: {len(groups)} eligible groups of {stats.height}: {groups}")
        if not groups:
            continue
        # one-hot indicators of the eligible groups (others: all zeros)
        ind = np.column_stack([(lev == g).astype(np.float32) for g in groups])
        for g in groups:
            in_g = lev == g
            n_g = int(in_g.sum())
            for b in np.unique(bp[in_g]):
                te = in_g & (bp == b)
                tr_g = in_g & (bp != b)
                if len(np.unique(bp[tr_g])) < 2 or tr_g.sum() < 20:
                    continue
                tr_all = bp != b
                spec = fit_predict(base, X[tr_g], y[tr_g], X[te])
                ff = fit_predict(base, np.column_stack([X[tr_g], gen[tr_g]]), y[tr_g], np.column_stack([X[te], gen[te]]))
                res = gen[te] + fit_predict(base, X[tr_g], y[tr_g] - gen[tr_g], X[te])
                ind_p = fit_predict(base, np.column_stack([X[tr_all], ind[tr_all]]), y[tr_all], np.column_stack([X[te], ind[te]]))
                w = n_g / (n_g + SHRINK_K)
                rows.append(pl.DataFrame({
                    "factor": factor, "group": str(g), "n_group": n_g, "bioproject": b, "acc": df["acc"].to_numpy()[te], "y": y[te],
                    "general": gen[te], "specific": spec, "indicator": ind_p, "feedforward": ff, "residual": res,
                    "shrink": w * spec + (1 - w) * gen[te]}))
            logger.info(f"  {factor}={g}: done ({n_g} samples)")

    if not rows:
        raise SystemExit("no eligible groups")
    pred = pl.concat(rows)
    out = snakemake.output
    os.makedirs(os.path.dirname(out["predictions"]), exist_ok=True)
    pred.write_csv(out["predictions"])

    mrows, drows = [], []
    n_boot = int(CFG["n_bootstrap"])
    for (factor, group), sub in list(pred.group_by("factor", "group")) + [((f, "ALL"), pred.filter(pl.col("factor") == f)) for f in pred["factor"].unique()]:
        yy = sub["y"].to_numpy()
        preds = {v: sub[v].to_numpy() for v in VARIANTS}
        for v, p in preds.items():
            mrows += metrics_table(yy, p, EDGES, target=TARGET, factor=factor, group=group, variant=v, n_group=int(sub["n_group"][0]) if group != "ALL" else sub.height)
        drows += paired_table(yy, preds, "general", sub["bioproject"].to_numpy(), EDGES, n_boot, SEED, target=TARGET, factor=factor, group=group)
    pl.DataFrame(mrows).write_csv(out["metrics"])
    pl.DataFrame(drows).write_csv(out["deltas"])
    d = pl.DataFrame(drows).filter((pl.col("stratum") == "all") & (pl.col("group") == "ALL"))
    logger.info("pooled paired RMSE differences vs general (negative = better):\n" +
                str(d.select("factor", "strategy", "d_rmse", "d_rmse_lo", "d_rmse_hi", "n_groups").with_columns(pl.col(["d_rmse", "d_rmse_lo", "d_rmse_hi"]).round(3))))


if __name__ == "__main__":
    main()
