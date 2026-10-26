"""Do samples that cluster closely with the labelled data get narrower prediction intervals?

Uses the distance score of the applicability analysis (relative kNN distance to labelled samples of OTHER bioprojects) and the
leave-one-bioproject-out (LOBO) errors of the top model. Every number below is evaluated out-of-bioproject: for a held-out
bioproject g, bin edges, quantiles and the sigma model come from the other bioprojects only.

Methods (all at the same nominal level, `conformal.headline_level`):
  pooled      one quantile for everything
  distbin     one quantile per equal-count bin of the distance score (applicability.bins bins)
  normalised  interval  pred +- q * sigma(distance, pred)  with sigma = a shallow boosted-tree model of |error| and q the
              conformal quantile of |error| / sigma (a continuous, locally weighted version of the binned intervals)

Outputs
  bins     per distance bin (bins of the whole calibration set): n, quantile, coverage and width of distbin vs pooled, overall
           and within each domain
  curve    cut-off analysis: keep only labelled samples with distance <= t, recalibrate within them; coverage and width of the
           interval, the width of the pooled interval for the same samples, and the share of unlabelled samples that qualify
  methods  overall and per-domain coverage / width of pooled, distbin and normalised
"""
import os

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingRegressor

from common.conformal import bin_index, binned_quantiles, conformal_quantile, quantile_bin_edges
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["target"]
CFG = snakemake.params["cfg"]
LEVEL = float(snakemake.params["level"])
ALPHA = 1 - LEVEL
N_BINS = int(CFG["bins"])
PROBS = [float(p) for p in CFG["distance_cutoffs"]]
MIN_GROUPS, MIN_N = 3, 50
DOMAINS = ["all", "marine", "terrestrial", "both"]


def load():
    scores = pl.read_csv(snakemake.input["scores"])
    pts = pl.read_csv(snakemake.input["points"]).select("acc", "knn_rel", "err")
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        "acc", pl.col("bioproject").fill_null("NA"), pl.col("domain").fill_null("NA"))
    cal = (pts.join(scores.filter(pl.col("labelled")).select("acc", "pred"), on="acc", how="inner")
              .join(meta, on="acc", how="left").drop_nulls(["knn_rel", "err", "pred"]))
    unl = scores.filter(~pl.col("labelled"))["knn_rel"].to_numpy()
    return cal, unl


def lobo(score, err, pred, groups, fn):
    """Apply fn(train_idx, test_idx) -> (q or per-sample half-width array) per held-out group; return per-sample half-width."""
    half = np.full(len(err), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if tr.sum() < 20:
            continue
        half[te] = fn(np.where(tr)[0], np.where(te)[0])
    return half


def main():
    cal, unl = load()
    score, err, pred = (cal[c].to_numpy() for c in ("knn_rel", "err", "pred"))
    groups, dom = cal["bioproject"].to_numpy(), cal["domain"].to_numpy()
    n = len(err)
    logger.info(f"{TARGET}: {n} labelled samples with LOBO errors, {len(np.unique(groups))} bioprojects, {len(unl)} unlabelled")

    # ---- pooled and distance-binned half-widths, out-of-bioproject --------------------------------------------------
    def pooled_fn(tr, te):
        return np.full(len(te), conformal_quantile(err[tr], ALPHA))

    def distbin_fn(tr, te):
        edges = quantile_bin_edges(score[tr], N_BINS)
        q, _ = binned_quantiles(err[tr], bin_index(score[tr], edges), len(edges) - 1, ALPHA)
        return q[bin_index(score[te], edges)]

    def norm_fn(tr, te):
        model = GradientBoostingRegressor(n_estimators=80, max_depth=2, min_samples_leaf=30, learning_rate=0.1, random_state=0)
        X = np.column_stack([score, pred])
        model.fit(X[tr], err[tr])
        floor = 0.05 * float(np.mean(err[tr]))
        sig_tr = np.maximum(model.predict(X[tr]), floor)
        q = conformal_quantile(err[tr] / sig_tr, ALPHA)
        return q * np.maximum(model.predict(X[te]), floor)

    half = {"pooled": lobo(score, err, pred, groups, pooled_fn),
            "distbin": lobo(score, err, pred, groups, distbin_fn),
            "normalised": lobo(score, err, pred, groups, norm_fn)}
    ok = np.all([np.isfinite(h) for h in half.values()], axis=0)

    # ---- methods table (overall and per domain) -----------------------------------------------------------------------
    rows = []
    for d in DOMAINS:
        m = ok & (np.ones(n, bool) if d == "all" else dom == d)
        if m.sum() < 10:
            continue
        for name, h in half.items():
            rows.append({"target": TARGET, "domain": d, "method": name, "n": int(m.sum()),
                         "coverage": float(np.mean(err[m] <= h[m])), "width": float(np.mean(2 * h[m]))})
    pl.DataFrame(rows).write_csv(snakemake.output["methods"])

    # ---- per distance bin (bins of the whole calibration set) -------------------------------------------------------
    edges_full = quantile_bin_edges(score, N_BINS)
    fb = bin_index(score, edges_full)
    brow = []
    for d in DOMAINS:
        for b in range(len(edges_full) - 1):
            m = ok & (fb == b) & (np.ones(n, bool) if d == "all" else dom == d)
            if m.sum() < 10:
                continue
            brow.append({"target": TARGET, "domain": d, "bin": b, "dist_lo": float(score[fb == b].min()), "dist_hi": float(score[fb == b].max()),
                         "n": int(m.sum()),
                         "coverage_distbin": float(np.mean(err[m] <= half["distbin"][m])), "width_distbin": float(np.mean(2 * half["distbin"][m])),
                         "coverage_pooled": float(np.mean(err[m] <= half["pooled"][m])), "width_pooled": float(np.mean(2 * half["pooled"][m])),
                         "coverage_normalised": float(np.mean(err[m] <= half["normalised"][m])),
                         "width_normalised": float(np.mean(2 * half["normalised"][m]))})
    pl.DataFrame(brow).write_csv(snakemake.output["bins"])

    # ---- cut-off curve: keep only samples near the labelled data and recalibrate within them -------------------------
    crow = []
    for p in PROBS:
        t = float(np.quantile(score, p))
        keep = score <= t
        if keep.sum() < MIN_N or len(np.unique(groups[keep])) < MIN_GROUPS:
            continue
        sub_half = np.full(n, np.nan)
        for g in np.unique(groups[keep]):
            te = keep & (groups == g)
            tr = keep & (groups != g)
            if tr.sum() < 20:
                continue
            sub_half[te] = conformal_quantile(err[tr], ALPHA)
        m = keep & np.isfinite(sub_half) & ok
        crow.append({"target": TARGET, "cutoff_prob": p, "cutoff": t, "n": int(m.sum()),
                     "labelled_share": float(keep.mean()), "unlabelled_share": float(np.mean(unl <= t)),
                     "coverage": float(np.mean(err[m] <= sub_half[m])), "width": float(np.mean(2 * sub_half[m])),
                     "coverage_pooled_all": float(np.mean(err[m] <= half["pooled"][m])), "width_pooled_all": float(np.mean(2 * half["pooled"][m]))})
    pl.DataFrame(crow).write_csv(snakemake.output["curve"])
    c = pl.DataFrame(crow)
    logger.info("cut-off curve:\n" + str(c.select("cutoff_prob", "cutoff", "n", "unlabelled_share", "coverage", "width", "width_pooled_all")))


if __name__ == "__main__":
    main()
