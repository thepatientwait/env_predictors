"""Feature-level ensembles: top-k features of every feature set, concatenated, one model.

Members are the best model of each feature type (best_strategy.csv). For a value k, the k most important features of each set (impurity
importance of a model fitted on that set alone) are concatenated (columns prefixed by the feature type) and one model of the top
model's type/hyper-parameters is fitted. `all` concatenates every selected feature of every set.

Evaluation (training partition and test partition of the project, same samples for all variants):
  cv    5-fold CV grouped by bioproject over the training partition. Importances are recomputed INSIDE each fold from that fold's training
        part, so the held-out bioprojects play no role in choosing features (the Boruta pre-selection is shared by all variants)
  test  fit on the whole training partition, predict the test partition (importances from the whole training partition)
Single-set models are fitted in the same way (their own selected features) and serve as references; the best single set by cv RMSE is the
paired reference (cluster bootstrap over bioprojects).
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from microbiome_ml.train import model_zoo
from common.harness import metrics_table, paired_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["target"]
CFG = snakemake.params["cfg"]
THREADS = int(snakemake.threads)
EDGES = [float(e) for e in (CFG["strata"].get(TARGET) or [])]
KS = [int(k) for k in CFG["feature_ks"]]
SEED = int(CFG["seed"])
MAX_TREES = int(CFG["max_trees"])
MAX_ALL = int(CFG["max_all_features"])
FOLDS = int(CFG["cv_folds"])


def make(base):
    m = clone(base)
    params = m.get_params()
    m.set_params(**{k: v for k, v in (("n_jobs", THREADS), ("random_state", SEED)) if k in params})
    if "n_estimators" in params and int(params["n_estimators"]) > MAX_TREES:
        m.set_params(n_estimators=MAX_TREES)
    return m


def fit(base, X, y):
    m = make(base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.fit(X, y)


def run_round(base, sets, tr, te, y):
    """Fit all variants on rows `tr` and predict rows `te`. sets: name -> (matrix, columns). Returns name -> predictions."""
    out, tops = {}, {}
    for name, (M, cols) in sets.items():
        m = fit(base, M[tr], y[tr])
        out[f"single:{name}"] = m.predict(M[te])
        tops[name] = np.argsort(-model_zoo.feature_importance(m))
    for k in KS:
        parts_tr, parts_te = [], []
        for name, (M, cols) in sets.items():
            idx = tops[name][:k]
            parts_tr.append(M[tr][:, idx]); parts_te.append(M[te][:, idx])
        out[f"top{k}"] = fit(base, np.hstack(parts_tr), y[tr]).predict(np.hstack(parts_te))
    if sum(M.shape[1] for M, _ in sets.values()) <= MAX_ALL:
        Xa = np.hstack([M for M, _ in sets.values()])
        out["all"] = fit(base, Xa[tr], y[tr]).predict(Xa[te])
    return out


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = pickle.load(open(snakemake.input["model"], "rb"))
    best = pl.read_csv(snakemake.input["best_strategy"]).filter(pl.col("target") == TARGET)
    names = best["feature_type"].to_list()
    trains = [pl.read_csv(p) for p in snakemake.input["trains"]]
    tests = [pl.read_csv(p) for p in snakemake.input["tests"]]
    common_tr = sorted(set.intersection(*(set(t["acc"]) for t in trains)))
    common_te = sorted(set.intersection(*(set(t["acc"]) for t in tests)))
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select("acc", pl.col("bioproject").fill_null("NA"))
    bpm = dict(zip(meta["acc"], meta["bioproject"]))

    def build(frames, accs):
        sets, y = {}, None
        for n, f in zip(names, frames):
            f = f.filter(pl.col("acc").is_in(accs)).unique("acc").sort("acc")
            cols = [c for c in f.columns if c not in ("acc", "target")]
            sets[n] = (f.select(cols).fill_null(0.0).to_numpy().astype(np.float32), cols)
            y = f["target"].to_numpy() if y is None else y
        return sets, y

    sets_tr, y_tr = build(trains, common_tr)
    sets_te, y_te = build(tests, common_te)
    bp_tr = np.array([bpm.get(a, "NA") for a in common_tr])
    bp_te = np.array([bpm.get(a, "NA") for a in common_te])
    logger.info(f"{TARGET}: sets {names}; {len(common_tr)} train / {len(common_te)} test samples; "
                f"columns {[M.shape[1] for M, _ in sets_tr.values()]}")

    # ---- grouped CV on the training partition -----------------------------------------------------------------
    cv_pred = {}
    for i, (a, b) in enumerate(GroupKFold(FOLDS).split(y_tr, y_tr, bp_tr)):
        res = run_round(base, sets_tr, a, b, y_tr)
        for k, v in res.items():
            cv_pred.setdefault(k, np.full(len(y_tr), np.nan))[b] = v
        logger.info(f"  cv fold {i + 1}/{FOLDS} done")
    # ---- train -> test --------------------------------------------------------------------------------------------
    # stack train and test rows into one index space per set so run_round can be reused
    sets_all = {n: (np.vstack([sets_tr[n][0], sets_te[n][0]]), sets_tr[n][1]) for n in names}
    y_all = np.r_[y_tr, y_te]
    tr_idx, te_idx = np.arange(len(y_tr)), np.arange(len(y_tr), len(y_all))
    test_pred = run_round(base, sets_all, tr_idx, te_idx, y_all)
    logger.info("  test round done")

    rows, deltas = [], []
    ref = None
    for scheme, y, preds, groups in (("cv", y_tr, cv_pred, bp_tr), ("test", y_te, test_pred, bp_te)):
        ok = np.all([np.isfinite(p) for p in preds.values()], axis=0)
        preds = {k: v[ok] for k, v in preds.items()}
        if ref is None:                       # reference chosen on cv only
            singles = {k: float(np.sqrt(np.mean((v - y[ok]) ** 2))) for k, v in preds.items() if k.startswith("single:")}
            ref = min(singles, key=singles.get)
            logger.info(f"reference (best single by cv RMSE): {ref}")
        for name, p in preds.items():
            rows += metrics_table(y[ok], p, EDGES, target=TARGET, scheme=scheme, variant=name)
        deltas += paired_table(y[ok], preds, ref, groups[ok], EDGES, int(CFG["n_bootstrap"]), SEED, target=TARGET, scheme=scheme)

    out = snakemake.output
    os.makedirs(os.path.dirname(out["metrics"]), exist_ok=True)
    pl.DataFrame(rows).write_csv(out["metrics"])
    pl.DataFrame(deltas).write_csv(out["deltas"])
    m = pl.DataFrame(rows).filter(pl.col("stratum") == "all").select("scheme", "variant", "n", "r2", "rmse", "mae")
    logger.info("overall metrics:\n" + str(m.with_columns(pl.col(["r2", "rmse", "mae"]).round(3))))


if __name__ == "__main__":
    main()
