"""Evaluation harness shared by the ensemble and group-model analyses.

Everything is judged the same way: predictions for the SAME samples, summarised overall and within label strata, and compared with a
reference by paired differences whose uncertainty comes from a cluster bootstrap over bioprojects (the unit of shift in these data).
"""
import numpy as np
import polars as pl


def strata_labels(y, edges):
    """Stratum name per value given increasing `edges` (e.g. [25, 100] -> '<25', '25-100', '>=100')."""
    y = np.asarray(y, dtype=float)
    if not edges:
        return np.full(len(y), "all", dtype=object)
    names = [f"<{edges[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])] + [f">={edges[-1]:g}"]
    return np.array(names, dtype=object)[np.searchsorted(np.asarray(edges, dtype=float), y, side="right")]


def metric_row(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "bias": np.nan}
    r = p - y
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "r2": 1 - float(np.sum(r ** 2)) / ss if ss > 0 else np.nan,
            "rmse": float(np.sqrt(np.mean(r ** 2))), "mae": float(np.mean(np.abs(r))), "bias": float(np.mean(r))}


def metrics_table(y, p, edges, **keys):
    """Rows for 'all' and every label stratum."""
    y = np.asarray(y, dtype=float)
    lab = strata_labels(y, edges)
    rows = [{**keys, "stratum": "all", **metric_row(y, p)}]
    if edges:
        for s in dict.fromkeys(lab.tolist()):
            m = lab == s
            rows.append({**keys, "stratum": s, **metric_row(y[m], np.asarray(p)[m])})
    return rows


def cluster_bootstrap_delta(y, p_new, p_ref, groups, n_boot=1000, seed=0):
    """Paired difference new - ref in MAE and RMSE (negative = new is better), CI by resampling whole groups (bioprojects)."""
    y, p_new, p_ref = (np.asarray(a, dtype=float) for a in (y, p_new, p_ref))
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    k = len(ug)
    ae_new, ae_ref = np.abs(p_new - y), np.abs(p_ref - y)
    se_new, se_ref = (p_new - y) ** 2, (p_ref - y) ** 2
    cnt = np.bincount(inv, minlength=k).astype(float)
    sums = {n: np.bincount(inv, weights=v, minlength=k) for n, v in
            (("ae_new", ae_new), ("ae_ref", ae_ref), ("se_new", se_new), ("se_ref", se_ref))}
    rng = np.random.default_rng(seed)
    d_mae, d_rmse = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        n = cnt[idx].sum()
        if n == 0:
            continue
        d_mae.append((sums["ae_new"][idx].sum() - sums["ae_ref"][idx].sum()) / n)
        d_rmse.append(np.sqrt(sums["se_new"][idx].sum() / n) - np.sqrt(sums["se_ref"][idx].sum() / n))
    est_mae = float(ae_new.mean() - ae_ref.mean())
    est_rmse = float(np.sqrt(se_new.mean()) - np.sqrt(se_ref.mean()))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [np.nan, np.nan]
    return {"d_mae": est_mae, "d_mae_lo": q(d_mae)[0], "d_mae_hi": q(d_mae)[1],
            "d_rmse": est_rmse, "d_rmse_lo": q(d_rmse)[0], "d_rmse_hi": q(d_rmse)[1], "n_groups": int(k)}


def paired_table(y, preds, ref_name, groups, edges, n_boot, seed, **keys):
    """Paired deltas of every prediction vector in `preds` (name -> array) against preds[ref_name], overall and per stratum."""
    y = np.asarray(y, dtype=float)
    lab = strata_labels(y, edges)
    rows = []
    for name, p in preds.items():
        if name == ref_name:
            continue
        for s in (["all"] + list(dict.fromkeys(lab.tolist())) if edges else ["all"]):
            m = np.ones(len(y), bool) if s == "all" else lab == s
            if m.sum() < 5:
                continue
            rows.append({**keys, "strategy": name, "reference": ref_name, "stratum": s,
                         **cluster_bootstrap_delta(y[m], np.asarray(p)[m], np.asarray(preds[ref_name])[m], np.asarray(groups)[m], n_boot, seed)})
    return rows
