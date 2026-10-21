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
