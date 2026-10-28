"""Shared numerics for the realised-niche analyses (any sample-level variable: temperature, oxygen, pH, ...).

A species' realised niche is the abundance-weighted distribution of the (predicted or measured) value of the samples it
occurs in. This module holds the pieces every niche script needs:

  * weighted quantiles (single group and batched over bootstrap replicates),
  * the sample filters / variants (degenerate predictions, applicability-domain classes, confidence weights),
  * residual grids from leave-one-bioproject-out predictions (the sample-level prediction error) and the cluster bootstrap
    over bioprojects that propagates both the sampling of studies and the prediction error into the niche quantiles,
  * small statistics helpers (Benjamini-Hochberg, empirical-Bayes shrinkage, Huber regression, family-grouped folds).
"""
import numpy as np
import polars as pl

from common.conformal import bin_index, quantile_bin_edges

QS = (0.05, 0.25, 0.5, 0.75, 0.95)
FILTERS = ("none", "artefact", "strict", "soft")
MODELS = ("best", "tax")


def qname(q):
    return f"q{int(round(q * 100)):02d}"


# ---- weighted quantiles ----------------------------------------------------------------------------------------------------
def weighted_quantile(values, weights, qs=QS):
    """Smallest value whose cumulative weight reaches q x total weight (the definition used for every species niche)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="stable")
    cw = np.cumsum(weights[order])
    idx = np.minimum(np.searchsorted(cw, np.asarray(qs) * cw[-1], side="left"), len(values) - 1)
    return values[order][idx]


def weighted_quantiles_batch(values, weights, qs=QS):
    """`weighted_quantile` for every row of the (B, n) arrays; returns (B, len(qs))."""
    order = np.argsort(values, axis=1)
    v = np.take_along_axis(values, order, 1)
    cw = np.cumsum(np.take_along_axis(weights, order, 1), axis=1)
    tot = cw[:, -1:]
    rows = np.arange(values.shape[0])
    out = np.empty((values.shape[0], len(qs)))
    for j, q in enumerate(qs):
        idx = np.minimum((cw < q * tot).sum(axis=1), values.shape[1] - 1)
        out[:, j] = v[rows, idx]
    return out


# ---- sample filters ----------------------------------------------------------------------------------------------------------
def degenerate_mask(values, is_real, min_samples, decimals=6):
    """True for model predictions shared (to `decimals`) by >= `min_samples` different samples.

    Identical predictions for many samples mean identical model inputs: e.g. the taxonomic forest predicts one constant for
    every sample in which none of its selected genera occurs. Such predictions carry no sample-specific information and,
    pooled over thousands of samples, put a spike into the niche of every species that occurs there. Measured labels are
    never flagged.
    """
    v = np.round(np.asarray(values, dtype=float), decimals)
    pred = ~np.asarray(is_real, dtype=bool) & np.isfinite(v)
    mask = np.zeros(len(v), dtype=bool)
    if pred.any():
        _, inv, cnt = np.unique(v[pred], return_inverse=True, return_counts=True)
        mask[np.flatnonzero(pred)] = cnt[inv] >= int(min_samples)
    return mask


def soft_weights(halfwidth, domain_class, real, reference_classes=("confident",)):
    """Confidence multiplier in (0, 1]: min(1, (hw_ref / hw)^2), hw_ref = median half-width of the confident predictions.

    Inverse-variance style down-weighting of samples whose prediction interval is wider than a confident sample's, so no
    sample is discarded but unreliable ones count less. Measured labels get weight 1.
    """
    hw = np.asarray(halfwidth, dtype=float)
    ref_mask = np.isin(np.asarray(domain_class, dtype=object), list(reference_classes)) & ~np.asarray(real, dtype=bool) & np.isfinite(hw)
    ref = float(np.median(hw[ref_mask])) if ref_mask.any() else float(np.nanmedian(hw))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.minimum(1.0, (ref / hw) ** 2)
    w = np.where(np.isfinite(w) & (w > 0), w, np.nan)
    floor = np.nanmin(w) if np.isfinite(w).any() else 1.0
    w = np.where(np.isnan(w), floor, w)                  # unknown half-width: as unreliable as the worst sample
    return np.where(np.asarray(real, dtype=bool), 1.0, w)


def variant_frame(samples, model, filt, strict_classes=("confident", "borderline")):
    """Rows (sample, bioproject, temp, wmult, real) of one niche variant.

    model: 'best' | 'tax' | 'measured' (measured labels only, whatever the model).
    filt : 'none' (supported samples only) | 'artefact' (+ drop degenerate predictions) | 'strict' (+ keep only measured labels and
           predictions of the `strict_classes` applicability classes) | 'soft' (+ down-weight by prediction half-width).
    """
    if filt not in FILTERS:
        raise ValueError(f"unknown filter {filt!r}")
    if model == "measured":
        s = samples.filter(pl.col("real") & pl.col("value_best").is_not_null())
        return s.select("sample", "bioproject", pl.col("value_best").alias("temp"), pl.lit(1.0).alias("wmult"), "real")
    value, deg = f"value_{model}", f"degenerate_{model}"
    s = samples.filter(pl.col(value).is_not_null() & pl.col("supported"))
    if filt != "none":
        s = s.filter(~pl.col(deg))
    if filt == "strict":
        s = s.filter(pl.col("real") | pl.col("domain_class").is_in(list(strict_classes)))
    wmult = pl.col("w_soft") if filt == "soft" else pl.lit(1.0)
    return s.select("sample", "bioproject", pl.col(value).alias("temp"), wmult.alias("wmult"), "real")


def parse_variant(name):
    """'best_strict' -> ('best', 'strict'); 'measured' -> ('measured', 'none')."""
    if name == "measured":
        return "measured", "none"
    model, filt = name.split("_", 1)
    if model not in MODELS or filt not in FILTERS:
        raise ValueError(f"bad niche variant {name!r}: expected <{'|'.join(MODELS)}>_<{'|'.join(FILTERS)}> or 'measured'")
    return model, filt


# ---- per-species summary -------------------------------------------------------------------------------------------------------
def species_summary(long, prefix, extra=True):
    """Abundance-weighted niche summary per taxonomy of `long` (taxonomy, w, temp, bioproject).

    Columns (prefixed): n_samples, n_bioprojects, mean, q05..q95, bp_balanced_mean (each bioproject counts once: guards against
    one dominant study) and, with `extra`, sd_unweighted and max_sample_share.
    """
    long = long.sort("taxonomy", "temp").with_columns(
        pl.col("w").cum_sum().over("taxonomy").alias("_cw"), pl.col("w").sum().over("taxonomy").alias("_tot"))
    aggs = [pl.len().alias("n_samples"), pl.col("bioproject").n_unique().alias("n_bioprojects"),
            ((pl.col("w") * pl.col("temp")).sum() / pl.col("w").sum()).alias("mean")]
    if extra:
        aggs += [pl.col("temp").std().alias("sd_unweighted"), (pl.col("w").max() / pl.col("w").sum()).alias("max_sample_share")]
    out = long.group_by("taxonomy").agg(aggs)
    for q in QS:
        qdf = long.filter(pl.col("_cw") >= q * pl.col("_tot")).group_by("taxonomy").agg(pl.col("temp").first().alias(qname(q)))
        out = out.join(qdf, on="taxonomy", how="left")
    bp = (long.group_by("taxonomy", "bioproject")
          .agg(((pl.col("w") * pl.col("temp")).sum() / pl.col("w").sum()).alias("m"))
          .group_by("taxonomy").agg(pl.col("m").mean().alias("bp_balanced_mean")))
    out = out.join(bp, on="taxonomy", how="left")
    if not prefix:
        return out
    return out.rename({c: f"{prefix}_{c}" for c in out.columns if c != "taxonomy"})


# ---- sample prediction error and the cluster bootstrap --------------------------------------------------------------------------------
def residual_grid(pred, real, n_bins=6, n_grid=201, min_n=30):
    """(edges, grid): per predicted-value bin, the quantile function (n_grid points) of the out-of-study residual real - pred.

    `pred`/`real` are leave-one-bioproject-out predictions, so the residuals are honest errors for a sample from a new study.
    Bins with fewer than `min_n` residuals use the pooled distribution. Draw a residual by indexing the grid with a uniform
    random column.
    """
    pred = np.asarray(pred, dtype=float)
    res = np.asarray(real, dtype=float) - pred
    edges = quantile_bin_edges(pred, n_bins)
    b = bin_index(pred, edges)
    probs = np.linspace(0.0, 1.0, n_grid)
    pooled = np.quantile(res, probs)
    grid = np.vstack([np.quantile(res[b == k], probs) if (b == k).sum() >= min_n else pooled for k in range(len(edges) - 1)])
    return edges, grid


def bootstrap_species(temp, w, bp, noise_bin, grid, n_boot, rng, qs=QS, max_cells=4_000_000):
    """Cluster bootstrap of one species' niche.

    temp, w     : sample values and abundance weights (n,)
    bp          : integer bioproject codes (n,), 0..k-1; bioprojects are resampled with replacement (k draws)
    noise_bin   : residual-grid row of each sample (n,), -1 = measured label (no prediction error)
    grid        : (n_bins, n_grid) residual quantile functions, or None for a study-bootstrap only
    Returns (n_boot, len(qs) + 1): the quantiles and the study-balanced mean of every replicate.
    """
    n = len(temp)
    order = np.argsort(bp, kind="stable")
    temp, w, bp, noise_bin = temp[order], w[order], bp[order], noise_bin[order]
    k = int(bp.max()) + 1
    starts = np.flatnonzero(np.r_[True, bp[1:] != bp[:-1]])
    den = np.add.reduceat(w, starts)
    out = np.empty((n_boot, len(qs) + 1))
    noisy = noise_bin >= 0 if grid is not None else np.zeros(n, dtype=bool)
    chunk = max(1, int(max_cells // max(n, 1)))
    for lo in range(0, n_boot, chunk):
        b = min(chunk, n_boot - lo)
        counts = rng.multinomial(k, np.full(k, 1.0 / k), size=b)           # bioproject multiplicities (b, k)
        T = np.broadcast_to(temp, (b, n)).copy()
        if noisy.any():
            cols = rng.integers(0, grid.shape[1], size=(b, int(noisy.sum())))
            T[:, noisy] += grid[noise_bin[noisy][None, :], cols]
        W = w[None, :] * counts[:, bp]
        out[lo:lo + b, :len(qs)] = weighted_quantiles_batch(T, W, qs)
        m = np.add.reduceat(w[None, :] * T, starts, axis=1) / den[None, :]   # per-bioproject weighted mean (b, k)
        out[lo:lo + b, len(qs)] = (counts * m).sum(axis=1) / k
    return out


# ---- statistics ------------------------------------------------------------------------------------------------------------------------
def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (NaN stay NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    adj = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    res = np.empty(len(pv))
    res[order] = adj
    out[ok] = res
    return out


def eb_shrink(means, n, within_var):
    """Empirical-Bayes (normal-normal) shrinkage of group means towards the precision-weighted grand mean.

    Returns (shrunk, grand_mean, tau2). tau2 is the between-group variance by the DerSimonian-Laird moment estimator.
    """
    means, n = np.asarray(means, dtype=float), np.asarray(n, dtype=float)
    w = n / within_var
    grand = float(np.sum(w * means) / np.sum(w))
    q = float(np.sum(w * (means - grand) ** 2))
    denom = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (len(means) - 1)) / denom) if denom > 0 else 0.0
    gain = tau2 / (tau2 + within_var / n)
    return grand + gain * (means - grand), grand, tau2


def huber_fit(X, y, c=1.345, iters=60):
    """Huber M-estimate of the linear model y ~ X (X includes the intercept column); scale from the MAD."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-9)
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
        sw = np.sqrt(w)
        new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(new, beta, atol=1e-8):
            beta = new
            break
        beta = new
    return beta


def grouped_folds(groups, n_folds, seed):
    """Fold index per row such that a group never spans two folds (groups shuffled, dealt round-robin by size)."""
    groups = np.asarray(groups, dtype=object)
    uniq, inv, cnt = np.unique(groups.astype(str), return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-cnt[order], kind="stable")]
    load = np.zeros(n_folds)
    fold_of = np.empty(len(uniq), dtype=int)
    for g in order:
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += cnt[g]
    return fold_of[inv]


def robust_sd(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan
