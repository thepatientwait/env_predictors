"""Regression metrics and bootstrap confidence intervals."""
import numpy as np


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 2 else np.nan
    return {
        "n": int(len(y_true)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "pcc": float(r),
    }


def _batch_metrics(y, p):
    """Metrics for each row of 2D arrays y, p (bootstrap replicates)."""
    resid = y - p
    ss_res = np.sum(resid ** 2, axis=1)
    yc = y - y.mean(axis=1, keepdims=True)
    pc = p - p.mean(axis=1, keepdims=True)
    ss_tot = np.sum(yc ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - ss_res / ss_tot
        pcc = np.sum(yc * pc, axis=1) / np.sqrt(ss_tot * np.sum(pc ** 2, axis=1))
    return {
        "r2": r2,
        "mae": np.mean(np.abs(resid), axis=1),
        "rmse": np.sqrt(np.mean(resid ** 2, axis=1)),
        "pcc": pcc,
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, level=0.95, seed=42):
    """Percentile bootstrap CI (resampling samples) for r2, mae, rmse and pcc."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    boot = _batch_metrics(y_true[idx], y_pred[idx])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    out = {}
    for name, values in boot.items():
        lower, upper = np.nanpercentile(values, [lo, hi])
        out[f"{name}_ci_low"] = float(lower)
        out[f"{name}_ci_high"] = float(upper)
    return out
