"""Tail-aware training: can the rare, badly predicted label values be predicted better?

For targets whose label distribution has a tail that matters (oxygen: many low-O2 samples that the model over-predicts), variants
of the top model are compared by a LEAVE-ONE-BIOPROJECT-OUT evaluation on the training partition, judged overall and within label
strata with paired cluster-bootstrap differences against the plain refit (`base`). All variants use the top model's selected
features and hyper-parameters (trees capped for speed).

Variants
  base          the top model refitted without weights (same fits as the others, so differences are only the variant)
  inv_g<gamma>  sample weights (1 / density)^gamma of the label (Gaussian KDE of the training fold), normalised to mean 1; the
                weight of a sample is capped at `max_weight` x the median weight
  lds           label-distribution smoothing: histogram of the label, Gaussian-smoothed, weights 1/sqrt(smoothed count)
  two_stage     classifier P(label < tail_threshold) plus separate regressors for the tail and the rest, prediction =
                p * tail regressor + (1 - p) * rest regressor
  hgb_base      histogram gradient boosting, squared error
  hgb_inv       the same with inverse-density weights (gamma = 1)
  base_calib    base, then a monotone (isotonic) correction of the prediction fitted on the fold's out-of-fold predictions
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from microbiome_ml.train import model_zoo
from common.harness import metrics_table, paired_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGET = snakemake.wildcards["target"]
CFG = snakemake.params["cfg"]
THREADS = int(snakemake.threads)
EDGES = [float(e) for e in (CFG["strata"].get(TARGET) or [])]
TAIL = float(CFG["tail_threshold"][TARGET])
GAMMAS = [float(g) for g in CFG["gammas"]]
MAXW = float(CFG["max_weight"])
SEED = int(CFG["seed"])
MAX_TREES = int(CFG["max_trees"])


def norm_weights(w):
    w = np.minimum(w, MAXW * np.median(w))
    return w / w.mean()


def inv_density_weights(y, gamma):
    dens = gaussian_kde(y)(y)
    return norm_weights((1.0 / np.maximum(dens, 1e-12)) ** gamma)


def lds_weights(y, bins=30, sigma=2.0):
    hist, edges = np.histogram(y, bins=bins)
    smooth = gaussian_filter1d(hist.astype(float), sigma=sigma, mode="constant")
    idx = np.clip(np.digitize(y, edges[1:-1]), 0, bins - 1)
    return norm_weights(1.0 / np.sqrt(np.maximum(smooth[idx], 1e-6)))


def make_rf(base):
    m = clone(base)
    params = m.get_params()
    m.set_params(**{k: v for k, v in (("n_jobs", THREADS), ("random_state", SEED)) if k in params})
    if "n_estimators" in params and int(params["n_estimators"]) > MAX_TREES:
        m.set_params(n_estimators=MAX_TREES)
    return m


def fit_rf(base, X, y, w=None):
    m = make_rf(base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_zoo.fit_weighted(m, X, y, w)
    return m


def variants_predict(base, X_tr, y_tr, X_te):
    out = {}
    m = fit_rf(base, X_tr, y_tr)
    out["base"] = m.predict(X_te)
    for g in GAMMAS:
        out[f"inv_g{g:g}"] = fit_rf(base, X_tr, y_tr, inv_density_weights(y_tr, g)).predict(X_te)
    out["lds"] = fit_rf(base, X_tr, y_tr, lds_weights(y_tr)).predict(X_te)
    # two-stage: tail classifier + two regressors
    tail = y_tr < TAIL
    if 10 <= tail.sum() <= len(y_tr) - 10:
        clf = RandomForestClassifier(n_estimators=min(MAX_TREES, 150), n_jobs=THREADS, random_state=SEED, class_weight="balanced_subsample",
                                     min_samples_leaf=2).fit(X_tr, tail)
        p = clf.predict_proba(X_te)[:, 1]
        r_tail, r_rest = fit_rf(base, X_tr[tail], y_tr[tail]), fit_rf(base, X_tr[~tail], y_tr[~tail])
        out["two_stage"] = p * r_tail.predict(X_te) + (1 - p) * r_rest.predict(X_te)
    else:
        out["two_stage"] = out["base"]
    h = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=SEED)
    out["hgb_base"] = h.fit(X_tr, y_tr).predict(X_te)
    out["hgb_inv"] = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=SEED).fit(
        X_tr, y_tr, sample_weight=inv_density_weights(y_tr, 1.0)).predict(X_te)
    # monotone correction fitted on inner out-of-fold predictions of the base model (grouping unavailable inside: random folds)
    return out, m


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = pickle.load(open(snakemake.input["model"], "rb"))
    train = pl.read_csv(snakemake.input["train"])
    features = [c for c in train.columns if c not in ("acc", "target")]
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select("acc", pl.col("bioproject").fill_null("NA"))
    df = train.join(meta, on="acc", how="left")
    X = df.select(features).fill_null(0.0).to_numpy().astype(np.float32)
    y, bp, accs = df["target"].to_numpy(), df["bioproject"].to_numpy(), df["acc"].to_numpy()
    logger.info(f"{TARGET}: {len(y)} samples, {len(features)} features, {len(np.unique(bp))} bioprojects; tail threshold {TAIL:g} "
                f"({float((y < TAIL).mean()):.1%} of samples)")

    preds = {}
    for k, g in enumerate(np.unique(bp)):
        te = bp == g
        if (~te).sum() < 50:
            continue
        res, m_base = variants_predict(base, X[~te], y[~te], X[te])
        # calibration of the base model: isotonic map from inner OOF predictions (grouped folds of the training part)
        inner = np.full((~te).sum(), np.nan)
        Xt, yt, gt = X[~te], y[~te], bp[~te]
        for a, b in GroupKFold(min(4, len(np.unique(gt)))).split(Xt, yt, gt):
            inner[b] = fit_rf(base, Xt[a], yt[a]).predict(Xt[b])
        iso = IsotonicRegression(out_of_bounds="clip").fit(inner, yt)
        res["base_calib"] = iso.predict(res["base"])
        for name, p in res.items():
            preds.setdefault(name, np.full(len(y), np.nan))[te] = p
        logger.info(f"  held out {g} ({int(te.sum())} samples) [{k + 1}/{len(np.unique(bp))}]")

    ok = np.all([np.isfinite(p) for p in preds.values()], axis=0)
    preds = {k: v[ok] for k, v in preds.items()}
    yo, bo = y[ok], bp[ok]
    rows, deltas = [], paired_table(yo, preds, "base", bo, EDGES, int(CFG["n_bootstrap"]), SEED, target=TARGET)
    for name, p in preds.items():
        rows += metrics_table(yo, p, EDGES, target=TARGET, variant=name)
    out = snakemake.output
    os.makedirs(os.path.dirname(out["metrics"]), exist_ok=True)
    pl.DataFrame(rows).write_csv(out["metrics"])
    pl.DataFrame(deltas).write_csv(out["deltas"])
    pl.DataFrame({"acc": accs[ok], "bioproject": bo, "y": yo, **preds}).write_csv(out["predictions"])
    allm = pl.DataFrame(rows).filter(pl.col("stratum").is_in(["all", EDGES and f"<{EDGES[0]:g}" or "all"]))
    logger.info("metrics (all, tail stratum):\n" + str(allm.select("variant", "stratum", "n", "r2", "rmse", "mae", "bias").with_columns(pl.col(["r2", "rmse", "mae", "bias"]).round(2))))


if __name__ == "__main__":
    main()
