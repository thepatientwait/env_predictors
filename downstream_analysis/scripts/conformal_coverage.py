"""Empirical coverage and width of conformal intervals under increasingly strict shift.

Calibration sets (absolute residuals):
  cv              10-fold CV on the training partition (random folds: optimistic)
  cv_domain       the same, with one quantile per domain (Mondrian)
  logo:<factor>   leave-one-group-out residuals pooled over all groups of that factor
  logo_loo:<f>    leave-one-group-out: the quantile for a held-out group uses only the OTHER groups
  logo_predbin:<f>  as logo_loo, but with one quantile per bin of the PREDICTED value (binned / Mondrian conformal); the bin
                    edges and quantiles of a held-out group come from the other groups only. Evaluated on the held-out
                    group (logo:<f>) and, calibrated on all groups, on the test partition
Evaluation sets:
  test            the held-out test partition (a bioproject-grouped split)
  logo:<factor>   LOGO residuals of the group(s) being evaluated
"""
import os

import numpy as np
import polars as pl

from common.conformal import bin_index, binned_quantiles, conformal_quantile, coverage, mondrian_quantiles, quantile_bin_edges
from common.loaders import read_predictions
from common.naming import split_sub_type
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

COMBOS = list(snakemake.params["combos"])
LOGO_COMBOS = list(snakemake.params["logo_combos"])
LEVELS = [float(x) for x in snakemake.params["levels"]]
KEYS = lambda c: (c["feature_type"], c["sub_type"], c["target"], c["model"])
CV = dict(zip(map(KEYS, COMBOS), snakemake.input["cv_results"]))
TEST = dict(zip(map(KEYS, COMBOS), snakemake.input["test_results"]))
LOGO = {KEYS(c) + (c["group_factor"],): p for c, p in zip(LOGO_COMBOS, snakemake.input["logo_predictions"])}
FACTORS = list(snakemake.params["group_factors"])
TAXONOMIC = list(snakemake.params["taxonomic"])
OUTPUT = snakemake.output["coverage"]
BINS_OUTPUT = snakemake.output["bins"]
N_BINS = int(snakemake.params["bins"])

meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select("acc", "domain")
DOMAIN = dict(zip(meta["acc"], meta["domain"].fill_null("NA")))


def resid(df):
    return (df["real"] - df["pred"]).abs().to_numpy()


def row(combo, calibration, evaluation, level, n_cal, n_eval, q, cov, width):
    aggregate, weight = split_sub_type(combo["feature_type"], combo["sub_type"], TAXONOMIC)
    return {**combo, "aggregate": aggregate, "weight": weight, "calibration": calibration, "evaluation": evaluation, "level": level,
            "n_cal": n_cal, "n_eval": n_eval, "q": q, "coverage": cov, "width": width}


def main():
    rows, bin_rows = [], []
    for combo in COMBOS:
        key = KEYS(combo)
        cv, test = read_predictions(CV[key]), read_predictions(TEST[key])
        cv_r, test_r = resid(cv), resid(test)
        cv_dom = [DOMAIN.get(a, "NA") for a in cv["acc"]]
        test_dom = np.array([DOMAIN.get(a, "NA") for a in test["acc"]], dtype=object)
        logos = {}
        for f in FACTORS:
            path = LOGO.get(key + (f,))
            if path:
                df = pl.read_csv(path).drop_nulls(["real", "pred", "group"])
                if df.height:
                    logos[f] = (resid(df), df["group"].cast(pl.Utf8).to_numpy(), [DOMAIN.get(a, "NA") for a in df["acc"]], df["pred"].to_numpy())

        for level in LEVELS:
            alpha = 1 - level
            q_cv = conformal_quantile(cv_r, alpha)
            rows.append(row(combo, "cv", "test", level, len(cv_r), len(test_r), q_cv, coverage(test_r, q_cv), 2 * q_cv))
            qs, pooled = mondrian_quantiles(cv_r, cv_dom, alpha)
            tq = np.array([qs.get(d, pooled) for d in test_dom])
            rows.append(row(combo, "cv_domain", "test", level, len(cv_r), len(test_r), float(np.mean(tq)),
                            float(np.mean(test_r <= tq)), float(np.mean(2 * tq))))
            for f, (lr, groups, doms, lpred) in logos.items():
                ev = f"logo:{f}"
                rows.append(row(combo, "cv", ev, level, len(cv_r), len(lr), q_cv, coverage(lr, q_cv), 2 * q_cv))
                q_logo = conformal_quantile(lr, alpha)
                rows.append(row(combo, f"logo:{f}", "test", level, len(lr), len(test_r), q_logo,
                                coverage(test_r, q_logo), 2 * q_logo))
                # leave-one-group-out calibration: quantile for group g from all other groups
                covered, widths, n_total = 0, [], 0
                for g in np.unique(groups):
                    mask = groups == g
                    if (~mask).sum() < 20:
                        continue
                    q_g = conformal_quantile(lr[~mask], alpha)
                    covered += int(np.sum(lr[mask] <= q_g))
                    n_total += int(mask.sum())
                    widths.append(2 * q_g * mask.sum())
                if n_total:
                    rows.append(row(combo, f"logo_loo:{f}", ev, level, len(lr), n_total, np.nan,
                                    covered / n_total, float(np.sum(widths) / n_total)))

                # binned by predicted value. Held-out group g: edges and per-bin quantiles from the other groups only.
                cov_b, wid_b, n_b = 0, 0.0, 0
                full_edges = quantile_bin_edges(lpred, N_BINS)       # display bins of the whole calibration set
                nb = len(full_edges) - 1
                cov_p, cnt_p, cov_pool = np.zeros(nb), np.zeros(nb), np.zeros(nb)
                for g in np.unique(groups):
                    mask = groups == g
                    if (~mask).sum() < 20:
                        continue
                    edges = quantile_bin_edges(lpred[~mask], N_BINS)
                    qb, pooled = binned_quantiles(lr[~mask], bin_index(lpred[~mask], edges), len(edges) - 1, alpha)
                    qi = qb[bin_index(lpred[mask], edges)]
                    cov_b += int(np.sum(lr[mask] <= qi)); wid_b += float(np.sum(2 * qi)); n_b += int(mask.sum())
                    # per-bin bookkeeping on the display bins, for the figure
                    fb = bin_index(lpred[mask], full_edges)
                    for b in range(nb):
                        sel = fb == b
                        cnt_p[b] += sel.sum()
                        cov_p[b] += np.sum(lr[mask][sel] <= qi[sel])
                        cov_pool[b] += np.sum(lr[mask][sel] <= pooled)
                if n_b:
                    rows.append(row(combo, f"logo_predbin:{f}", ev, level, len(lr), n_b, np.nan, cov_b / n_b, wid_b / n_b))
                    fidx = bin_index(lpred, full_edges)
                    qfull, qpool = binned_quantiles(lr, fidx, len(full_edges) - 1, alpha)
                    for b in range(nb):
                        bin_rows.append({**combo, "factor": f, "level": level, "bin": b,
                                         "pred_lo": float(lpred[fidx == b].min()), "pred_hi": float(lpred[fidx == b].max()),
                                         "n": int((fidx == b).sum()), "q_bin": float(qfull[b]), "q_pooled": float(qpool),
                                         "coverage_binned": float(cov_p[b] / cnt_p[b]) if cnt_p[b] else np.nan,
                                         "coverage_pooled": float(cov_pool[b] / cnt_p[b]) if cnt_p[b] else np.nan})
                    # calibrated on all groups, evaluated on the test partition
                    tb = bin_index(test["pred"].to_numpy(), full_edges)
                    rows.append(row(combo, f"logo_predbin:{f}", "test", level, len(lr), len(test_r), float(np.mean(qfull[tb])),
                                    float(np.mean(test_r <= qfull[tb])), float(np.mean(2 * qfull[tb]))))
    out = pl.DataFrame(rows, infer_schema_length=None, schema_overrides={"aggregate": pl.Utf8, "weight": pl.Utf8})
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    out.write_csv(OUTPUT)
    bins = pl.DataFrame(bin_rows, infer_schema_length=None, schema_overrides={"aggregate": pl.Utf8, "weight": pl.Utf8}) if bin_rows else pl.DataFrame()
    bins.write_csv(BINS_OUTPUT)
    logger.info(f"wrote {OUTPUT} ({out.height} rows) and {BINS_OUTPUT} ({bins.height} rows)")
    summary = (out.filter(pl.col("level") == 0.9).group_by("calibration", "evaluation")
                  .agg(pl.col("coverage").mean().alias("mean_cov"), pl.col("width").mean().alias("mean_width"))
                  .sort("evaluation", "calibration"))
    logger.info("mean coverage at 90%:\n" + str(summary))


if __name__ == "__main__":
    main()
