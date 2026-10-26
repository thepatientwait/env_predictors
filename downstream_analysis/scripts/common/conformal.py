"""Split conformal prediction with absolute-residual scores (no model access needed).

Given calibration residuals |y - yhat| the interval yhat +- q has guaranteed marginal coverage
1 - alpha on new samples *exchangeable with the calibration set*, where q is the
ceil((n + 1)(1 - alpha))-th smallest residual. Exchangeability is the catch for environmental
data: residuals from random cross-validation are exchangeable with other random samples but not
with samples from new studies, regions or biomes. The functions here let us measure how much
coverage is lost, and recalibrate with group-aware residuals (leave-one-group-out) to repair it.
"""
import math

import numpy as np


def conformal_quantile(scores, alpha):
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n == 0:
        return np.nan
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(scores[k - 1])


def coverage(residuals, q):
    residuals = np.asarray(residuals, dtype=float)
    return float(np.mean(residuals <= q)) if len(residuals) else np.nan


def mondrian_quantiles(scores, categories, alpha, min_n=20):
    """Per-category quantiles; categories with fewer than `min_n` calibration scores fall back to the pooled one."""
    scores = np.asarray(scores, dtype=float)
    categories = np.asarray(categories, dtype=object)
    pooled = conformal_quantile(scores, alpha)
    out = {}
    for cat in set(categories):
        s = scores[categories == cat]
        out[cat] = conformal_quantile(s, alpha) if len(s) >= min_n else pooled
    return out, pooled


# ---- binned (Mondrian) conformal prediction -----------------------------------------------------------------------------
# Calibration errors are split into bins of a covariate (the predicted value, or the distance to the training data) and every
# bin gets its own quantile, so the interval width follows where the model is more or less reliable. A bin with fewer than
# `min_n` calibration errors falls back to the pooled quantile.

def quantile_bin_edges(values, n_bins):
    """Edges of `n_bins` equal-count bins; the outer edges are +-inf so every new value falls in some bin."""
    values = np.asarray(values, dtype=float)
    inner = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def bin_index(values, edges):
    return np.clip(np.searchsorted(edges, np.asarray(values, dtype=float), side="right") - 1, 0, len(edges) - 2)


def binned_quantiles(scores, bins, n_bins, alpha, min_n=20):
    """(per-bin quantiles with the pooled fallback, pooled quantile); `bins` are the bin indices of `scores`."""
    scores = np.asarray(scores, dtype=float)
    bins = np.asarray(bins)
    pooled = conformal_quantile(scores, alpha)
    q = np.array([conformal_quantile(scores[bins == b], alpha) if (bins == b).sum() >= min_n else pooled
                  for b in range(n_bins)])
    return q, pooled
