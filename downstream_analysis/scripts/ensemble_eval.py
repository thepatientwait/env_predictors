"""Prediction-level ensembles of the best model of each feature type (and model type) for one target.

Members: the rows of best_strategy.csv for this target (best aggregate/weighting per feature type and model). All strategies combine
the members' predictions for the SAME samples (the intersection of the members' sample sets).

Strategies (reference = the best single member by leave-one-bioproject-out RMSE):
  mean / median         unweighted
  invmse                weights proportional to 1 / LOBO MSE
  greedy                Caruana forward selection with replacement on the LOBO predictions (`greedy_rounds` steps)
  stack                 non-negative linear stacking (intercept free) on the LOBO predictions
  stack_domain          one non-negative stack per environment domain (global stack where a domain has < `min_domain_n` samples)

Honest evaluation. The members' LOBO predictions are out-of-bioproject, so combination weights are fitted on them:
  test          weights fitted on all LOBO samples, evaluated on the test partition (members' test predictions come from models
                trained on the training partition only)
  lobo (nested) for a held-out bioproject g the weights are fitted on the LOBO predictions of the OTHER bioprojects and applied to g's
                LOBO predictions. (A member's LOBO prediction for another bioproject came from a model that saw g in training; this
                small leak is shared by all strategies, including the single members, and is noted in the docs.)
Metrics overall and per label stratum, paired differences against the reference with a cluster bootstrap over bioprojects.
"""
import itertools
import os

import numpy as np
import polars as pl
from scipy.optimize import nnls

from common.harness import metrics_table, paired_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["target"]
CFG = snakemake.params["cfg"]
EDGES = [float(e) for e in (CFG["strata"].get(TARGET) or [])]
SEED = int(CFG["seed"])


def load_members():
    best = pl.read_csv(snakemake.input["best_strategy"]).filter(pl.col("target") == TARGET)
    tests, lobos, names = [], [], []
    for row, tpath, lpath in zip(best.iter_rows(named=True), snakemake.input["test_results"], snakemake.input["lobo_predictions"]):
        names.append(f"{row['feature_type']}:{row['model']}")
        tests.append(pl.read_csv(tpath).drop_nulls(["real", "pred"]).select("acc", "real", "pred"))
        lobos.append(pl.read_csv(lpath).drop_nulls(["real", "pred"]).select("acc", "real", "pred"))
    return names, tests, lobos


def align(frames, names):
    """Wide arrays over the samples shared by all members: accs, y, P (n x members)."""
    common = set.intersection(*(set(f["acc"]) for f in frames))
    accs = sorted(common)
    y, cols = None, []
    for f in frames:
        f = f.filter(pl.col("acc").is_in(accs)).unique("acc").sort("acc")
        cols.append(f["pred"].to_numpy())
        y = f["real"].to_numpy() if y is None else y
    return accs, y, np.column_stack(cols)


def fit_weights(P, y, strategy, rounds):
    """Return a function mapping a member-prediction matrix to ensemble predictions."""
    k = P.shape[1]
    if strategy == "mean":
        return lambda Q: Q.mean(axis=1)
    if strategy == "median":
        return lambda Q: np.median(Q, axis=1)
    if strategy == "invmse":
        w = 1 / np.maximum(np.mean((P - y[:, None]) ** 2, axis=0), 1e-12)
        w = w / w.sum()
        return lambda Q: Q @ w
    if strategy == "greedy":
        counts = np.zeros(k)
        cur = np.zeros(len(y))
        for step in range(1, rounds + 1):
            best, best_err = None, np.inf
            for j in range(k):
                err = np.mean(((cur * (step - 1) + P[:, j]) / step - y) ** 2)
                if err < best_err:
                    best, best_err = j, err
            counts[best] += 1
            cur = (cur * (step - 1) + P[:, best]) / step
        w = counts / counts.sum()
        return lambda Q: Q @ w
    if strategy == "stack":
        mp, my = P.mean(axis=0), y.mean()
        coef, _ = nnls(P - mp, y - my)          # non-negative weights on centred data, free intercept
        icpt = my - mp @ coef
        return lambda Q: Q @ coef + icpt
    raise ValueError(strategy)


def predict_all(P_fit, y_fit, dom_fit, P_new, dom_new, strategies, rounds, min_domain_n):
    out = {}
    for s in strategies:
        if s == "stack_domain":
            glob = fit_weights(P_fit, y_fit, "stack", rounds)
            pred = glob(P_new).copy()
            for d in np.unique(dom_new):
                m_fit = dom_fit == d
                if m_fit.sum() >= min_domain_n:
                    pred[dom_new == d] = fit_weights(P_fit[m_fit], y_fit[m_fit], "stack", rounds)(P_new[dom_new == d])
            out[s] = pred
        else:
            out[s] = fit_weights(P_fit, y_fit, s, rounds)(P_new)
    return out


def main():
    names, tests, lobos = load_members()
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        "acc", pl.col("bioproject").fill_null("NA"), pl.col("domain").fill_null("NA"))
    bp, dm = dict(zip(meta["acc"], meta["bioproject"])), dict(zip(meta["acc"], meta["domain"]))
    strategies = list(CFG["strategies"])
    rounds, min_dn, n_boot = int(CFG["greedy_rounds"]), int(CFG["min_domain_n"]), int(CFG["n_bootstrap"])

    l_acc, l_y, l_P = align(lobos, names)
    t_acc, t_y, t_P = align(tests, names)
    l_bp, l_dom = np.array([bp.get(a, "NA") for a in l_acc]), np.array([dm.get(a, "NA") for a in l_acc])
    t_bp, t_dom = np.array([bp.get(a, "NA") for a in t_acc]), np.array([dm.get(a, "NA") for a in t_acc])
    logger.info(f"{TARGET}: {len(names)} members {names}; {len(l_acc)} LOBO samples ({len(set(l_bp))} bioprojects), {len(t_acc)} test samples")

    # reference: best single member by LOBO RMSE
    rmse = np.sqrt(np.mean((l_P - l_y[:, None]) ** 2, axis=0))
    ref_idx = int(np.argmin(rmse))
    ref = f"single:{names[ref_idx]}"
    logger.info("LOBO RMSE per member: " + ", ".join(f"{n} {r:.3g}" for n, r in zip(names, rmse)) + f"; reference = {ref}")

    # ---- test partition: fit on all LOBO samples ---------------------------------------------------------------
    test_pred = {f"single:{n}": t_P[:, j] for j, n in enumerate(names)}
    test_pred.update(predict_all(l_P, l_y, l_dom, t_P, t_dom, strategies, rounds, min_dn))
    # ---- nested leave-one-bioproject-out -------------------------------------------------------------------------
    lobo_pred = {f"single:{n}": l_P[:, j] for j, n in enumerate(names)}
    nested = {s: np.full(len(l_y), np.nan) for s in strategies}
    for g in np.unique(l_bp):
        te = l_bp == g
        if (~te).sum() < 30:
            continue
        res = predict_all(l_P[~te], l_y[~te], l_dom[~te], l_P[te], l_dom[te], strategies, rounds, min_dn)
        for s in strategies:
            nested[s][te] = res[s]
    lobo_pred.update(nested)

    rows, deltas = [], []
    for scheme, y, preds, groups in (("test", t_y, test_pred, t_bp), ("lobo", l_y, lobo_pred, l_bp)):
        ok = np.all([np.isfinite(p) for p in preds.values()], axis=0)
        preds = {k: v[ok] for k, v in preds.items()}
        y_ok, g_ok = y[ok], groups[ok]
        for name, p in preds.items():
            rows += metrics_table(y_ok, p, EDGES, target=TARGET, scheme=scheme, strategy=name)
        deltas += paired_table(y_ok, preds, ref, g_ok, EDGES, n_boot, SEED, target=TARGET, scheme=scheme)

    out = snakemake.output
    os.makedirs(os.path.dirname(out["metrics"]), exist_ok=True)
    pl.DataFrame(rows).write_csv(out["metrics"])
    pl.DataFrame(deltas).write_csv(out["deltas"])
    # the ensemble predictions (test partition) for downstream use
    pl.DataFrame({"acc": t_acc, "real": t_y, **{k.replace(":", "_"): v for k, v in test_pred.items()}}).write_csv(out["test_predictions"])
    summary = pl.DataFrame(rows).filter((pl.col("stratum") == "all")).select("scheme", "strategy", "n", "r2", "rmse", "mae")
    logger.info("overall metrics:\n" + str(summary.with_columns(pl.col(["r2", "rmse", "mae"]).round(3))))


if __name__ == "__main__":
    main()
