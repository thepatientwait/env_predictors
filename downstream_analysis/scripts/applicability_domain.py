"""Applicability domain of a sample-level model: which unlabelled samples can be predicted well?

For ONE target (the top model of that target) three complementary scores are computed for every labelled and
unlabelled sample, all in the full-dimensional (95 % variance) standardised feature space rather than 2 PCA axes:

  knn_rel   mean distance to the k nearest labelled samples, divided by the median of the same quantity over
            labelled samples. For LABELLED samples neighbours from their own bioproject are excluded, so the score
            mimics 'a sample from a study the model has never seen' (the situation of an unlabelled sample).
  adv_prob  out-of-fold probability that a sample is 'unlabelled' (random forest trained to tell labelled from
            unlabelled samples, bioproject-grouped folds): a density-ratio style covariate-shift detector.
  rf_support  mean over trees of log(1 + training samples in the leaf the sample falls in), from the fitted model
            (diagnostic; only meaningful for samples the model did not train on).

Calibration uses the leave-one-bioproject-out (LOGO) predictions of the same model: the absolute error of every
labelled sample is related to its knn_rel score by
  * isotonic regression  ->  P(error <= tolerance | score)   ('p_good')  and expected |error|
  * score-bin (Mondrian) conformal quantiles -> a 90 % interval half-width that GROWS with the score (`halfwidth_dist`)
  * `supported`: for targets with applicability.support_filter (oxygen), false for unlabelled samples whose organism does not occur among the
    labelled samples (see predict_unlabelled.py). domain_class itself ignores it, so the "all samples" summary is the negative control.
  * bins of the PREDICTED value (Mondrian, pooled fallback for thin bins) -> `halfwidth_pred`, the half-width of the interval
    `pred_lower`..`pred_upper` reported for every sample
Each unlabelled sample is then classed confident / borderline / low confidence / out of domain.
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from microbiome_ml.train import model_zoo
from common.conformal import bin_index, binned_quantiles, conformal_quantile, quantile_bin_edges
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
TARGET = snakemake.wildcards["target"]
THREADS = int(snakemake.threads)
SEED = int(CFG["seed"])
K = int(CFG["k"])
TOL = float(CFG["tolerance"][TARGET])
LEVEL = float(CFG["level"])


def load_unlabelled(features, accs):
    lazy = (pl.scan_csv(snakemake.input["features"], infer_schema=False).select(["acc"] + features)
            .filter(pl.col("acc").is_in(accs))
            .with_columns(pl.exclude("acc").cast(pl.Float32, strict=False))
            .with_columns(pl.exclude("acc").fill_null(0.0).fill_nan(0.0)))
    return lazy.collect(engine="streaming")


def knn_scores(nn, Z_query, groups_query, groups_ref, k):
    """Mean distance to the k nearest reference samples that are not from the query's own group."""
    n_pool = min(len(groups_ref), 400 if groups_query is not None else k)
    dist, idx = nn.kneighbors(Z_query, n_neighbors=n_pool)
    if groups_query is None:
        return dist[:, :k].mean(axis=1)
    out = np.empty(len(Z_query))
    for i in range(len(Z_query)):
        keep = groups_ref[idx[i]] != groups_query[i]
        d = dist[i][keep]
        out[i] = d[:k].mean() if len(d) >= k else (d.mean() if len(d) else np.nan)
    return out


def main():
    train, test = pl.read_csv(snakemake.input["train"]), pl.read_csv(snakemake.input["test"])
    features = [c for c in train.columns if c not in ("acc", "target")]
    lab = pl.concat([train.with_columns(pl.lit("train").alias("split")), test.with_columns(pl.lit("test").alias("split"))])
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        "acc", "bioproject", "domain", "latitude", "longitude", f"label~{TARGET}")
    meta = meta.with_columns(pl.col("bioproject").fill_null("NA"))
    lab = lab.join(meta.select("acc", "bioproject"), on="acc", how="left")
    unl_accs = meta.filter(pl.col(f"label~{TARGET}").is_null())["acc"].to_list()
    unl = load_unlabelled(features, unl_accs)
    logger.info(f"{len(features)} features; {lab.height} labelled, {unl.height} unlabelled samples")

    XL = lab.select(features).fill_null(0.0).to_numpy().astype(np.float32)
    XU = unl.select(features).to_numpy().astype(np.float32)
    scaler = StandardScaler().fit(XL)
    clip = lambda M: np.clip(scaler.transform(M), -10, 10)
    pca = PCA(n_components=float(CFG["pca_variance"]), svd_solver="full", random_state=SEED).fit(clip(XL))
    if pca.n_components_ > int(CFG["max_components"]):
        pca = PCA(n_components=int(CFG["max_components"]), random_state=SEED).fit(clip(XL))
    ZL, ZU = pca.transform(clip(XL)), pca.transform(clip(XU))
    logger.info(f"PCA: {pca.n_components_} components retain {pca.explained_variance_ratio_.sum():.1%} of the variance")

    # ---- kNN distance ---------------------------------------------------------------------------------
    groups_L = lab["bioproject"].to_numpy()
    nn = NearestNeighbors().fit(ZL)
    knn_L = knn_scores(nn, ZL, groups_L, groups_L, K)
    knn_U = knn_scores(nn, ZU, None, groups_L, K)
    ref = float(np.nanmedian(knn_L))
    knn_L, knn_U = knn_L / ref, knn_U / ref

    # ---- adversarial labelled-vs-unlabelled classifier --------------------------------------------------
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(ZU), size=min(len(ZU), int(CFG["adv_max_unlabelled"])), replace=False)
    Zadv = np.vstack([ZL, ZU[sub]])
    yadv = np.r_[np.zeros(len(ZL)), np.ones(len(sub))]
    gadv = np.r_[groups_L, np.array([f"U{i % 25}" for i in range(len(sub))])]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=THREADS, random_state=SEED, class_weight="balanced")
    oof = cross_val_predict(rf, Zadv, yadv, groups=gadv, cv=GroupKFold(5), method="predict_proba")[:, 1]
    adv_L = oof[:len(ZL)]
    rf.fit(Zadv, yadv)
    adv_U = rf.predict_proba(ZU)[:, 1]
    adv_U[sub] = oof[len(ZL):]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(yadv, oof)
    logger.info(f"labelled-vs-unlabelled classifier AUC (grouped CV) = {auc:.3f}")

    # ---- RF leaf support (diagnostic) -----------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pickle.load(open(snakemake.input["model"], "rb"))
    Xtr = train.select(features).fill_null(0.0).to_numpy().astype(np.float32)
    forest = model_zoo.has_trees(model)         # leaf support exists for forests only; other model types get NaN (diagnostic column)
    if forest:
        leaves_tr = model.apply(Xtr)
    def support(M):
        if not forest:
            return np.full(len(M), np.nan)
        lv = model.apply(M)
        out = np.zeros(len(M))
        for t, est in enumerate(model.estimators_):
            counts = np.bincount(leaves_tr[:, t], minlength=est.tree_.node_count)
            out += np.log1p(counts[lv[:, t]])
        return out / len(model.estimators_)
    rfs_L, rfs_U = support(lab.select(features).fill_null(0.0).to_numpy().astype(np.float32)), support(XU)

    # ---- calibration against leave-one-bioproject-out errors ------------------------------------------
    logo = pl.read_csv(snakemake.input["logo"]).drop_nulls(["real", "pred"]).select(
        "acc", (pl.col("real") - pl.col("pred")).abs().alias("err"), pl.col("pred").alias("logo_pred"))
    cal = (pl.DataFrame({"acc": lab["acc"], "knn_rel": knn_L, "adv_prob": adv_L})
           .join(logo, on="acc", how="inner").drop_nulls())
    s, err, logo_pred = cal["knn_rel"].to_numpy(), cal["err"].to_numpy(), cal["logo_pred"].to_numpy()
    iso_good = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(s, (err <= TOL).astype(float))
    iso_err = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(s, err)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, int(CFG["bins"]) + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    def bin_of(x):
        return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    q_bin = np.array([conformal_quantile(err[bin_of(s) == b], 1 - LEVEL) for b in range(len(edges) - 1)])
    q_bin = np.maximum.accumulate(q_bin)          # intervals must not shrink as the score grows
    # second, complementary lookup: binned (Mondrian) conformal on the PREDICTED value. A bin with < 20 calibration errors falls
    # back to the pooled quantile; predictions outside the calibrated range use the outermost bin.
    pred_edges = quantile_bin_edges(logo_pred, int(CFG["pred_bins"]))
    q_pred, q_pooled = binned_quantiles(err, bin_index(logo_pred, pred_edges), len(pred_edges) - 1, 1 - LEVEL)
    rho = spearmanr(s, err)[0]
    rho_adv = spearmanr(cal["adv_prob"], err)[0]
    test_mask = (lab["split"] == "test").to_numpy()
    te = lab.filter(pl.col("split") == "test").select("acc").join(
        pl.read_csv(snakemake.input["test_pred"]).select("acc", (pl.col("real") - pl.col("pred")).abs().alias("err")), on="acc", how="left")
    rho_rf = spearmanr(rfs_L[test_mask], te["err"].to_numpy(), nan_policy="omit")[0] if test_mask.sum() > 10 else np.nan
    logger.info(f"Spearman(score, LOGO |error|): knn {rho:.3f}, adversarial {rho_adv:.3f}; RF support vs test |error|: {rho_rf:.3f}")

    ood_thr = float(np.quantile(s, float(CFG["ood_quantile"])))
    def classify(score, p):
        cls = np.where(p >= float(CFG["p_confident"]), "confident",
              np.where(p >= float(CFG["p_low"]), "borderline", "low"))
        return np.where(score > ood_thr, "out_of_domain", cls)

    def table(accs, knn, adv, rfs, Z, labelled):
        p = iso_good.predict(knn)
        return pl.DataFrame({
            "acc": accs, "labelled": labelled, "knn_rel": knn, "adv_prob": adv, "rf_support": rfs,
            "p_good": p, "expected_abs_error": iso_err.predict(knn), "halfwidth_dist": q_bin[bin_of(knn)],
            "domain_class": classify(knn, p), "pc1": Z[:, 0], "pc2": Z[:, 1]})
    out = pl.concat([table(lab["acc"], knn_L, adv_L, rfs_L, ZL, True), table(unl["acc"], knn_U, adv_U, rfs_U, ZU, False)])
    # prediction and interval: unlabelled samples use the refitted model's prediction, labelled ones their leave-one-bioproject-out
    # prediction. halfwidth_pred (bin of the predicted value, pooled fallback) is the interval used; halfwidth_dist is reported too.
    raw = pl.read_csv(snakemake.input["predictions"]).filter(pl.col("real_or_pred") == "pred")
    if "supported" not in raw.columns:
        raw = raw.with_columns(pl.lit(True).alias("supported"))
    preds = pl.concat([
        raw.select("acc", pl.col("value").alias("pred"), "supported"),
        logo.select("acc", pl.col("logo_pred").alias("pred"), pl.lit(True).alias("supported")),
    ]).unique("acc", keep="first")
    out = out.join(preds, on="acc", how="left").with_columns(pl.col("supported").fill_null(True)).with_columns(
        pl.col("pred").map_batches(lambda c: pl.Series(q_pred[bin_index(c.fill_null(np.nanmedian(logo_pred)).to_numpy(), pred_edges)]),
                                   return_dtype=pl.Float64).alias("halfwidth_pred"))
    # intervals are cut at the physical limits of the quantity (e.g. oxygen cannot be negative); a null limit = unbounded
    lo_b, hi_b = (CFG["physical_bounds"].get(TARGET) or [None, None])
    out = out.with_columns((pl.col("pred") - pl.col("halfwidth_pred")).clip(lower_bound=lo_b).alias("pred_lower"),
                           (pl.col("pred") + pl.col("halfwidth_pred")).clip(upper_bound=hi_b).alias("pred_upper"))
    out = out.join(meta.select("acc", "domain", "latitude", "longitude"), on="acc", how="left")
    out = out.join(lab.select("acc", pl.col("target").alias("label")), on="acc", how="left")
    os.makedirs(os.path.dirname(snakemake.output["scores"]), exist_ok=True)
    out.write_csv(snakemake.output["scores"])

    bins = pl.DataFrame({"bin": list(range(len(q_bin))), "lower": edges[:-1], "upper": edges[1:], "q_abs_error": q_bin,
                         "n": [int((bin_of(s) == b).sum()) for b in range(len(q_bin))],
                         "median_abs_error": [float(np.median(err[bin_of(s) == b])) for b in range(len(q_bin))],
                         "frac_within_tolerance": [float((err[bin_of(s) == b] <= TOL).mean()) for b in range(len(q_bin))]})
    bins = bins.with_columns(pl.lit(TARGET).alias("target"), pl.lit(TOL).alias("tolerance"), pl.lit(ood_thr).alias("ood_threshold"),
                             pl.lit(rho).alias("spearman_knn"), pl.lit(rho_adv).alias("spearman_adv"),
                             pl.lit(float(rho_rf)).alias("spearman_rf_test"), pl.lit(auc).alias("adv_auc"),
                             pl.lit(int(pca.n_components_)).alias("n_components"), pl.lit(float(q_pooled)).alias("q_pooled"))
    bins.write_csv(snakemake.output["calibration"])
    cal.write_csv(snakemake.output["calibration"].replace(".csv", "_points.csv"))
    summ = out.filter(~pl.col("labelled")).group_by("domain_class").len().sort("len", descending=True)
    logger.info("unlabelled samples by class:\n" + str(summ))


if __name__ == "__main__":
    main()
