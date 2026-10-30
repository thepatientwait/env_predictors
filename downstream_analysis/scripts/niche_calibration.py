"""Calibrated comparison of the realised niche with the genome-based fundamental niche (temperature).

Where a species is found is not where its laboratory optimum lies: species are usually found colder than their optimum. A species
only "disagrees" with its genome when its offset (realised median - optimum) leaves what is expected for such a species. The expected
offset is estimated from the calibration species (supported species whose optimum was MEASURED) with one of four models, compared by
family-grouped cross-validation (a family never appears in training and validation):

  global         one offset (median), the original baseline
  phylum         global offset + empirical-Bayes shrunk phylum offsets
  linear         offset = a + b * optimum (Huber regression: psychrophiles and thermophiles are offset differently)
  linear_phylum  linear + shrunk phylum offsets

The expected offset mu_i and its spread give z_i = (realised_i - optimum_i - mu_i) / sd_i with
  sd_i^2 = tau^2 (biological spread of the offset: the value that gives the cross-validated calibration residuals unit robust SD)
         + se_i^2 (bootstrap standard error of the realised estimate, niche_uncertainty.py)
         + rmse_ogt^2 (only if the optimum is predicted, not measured).
This is done for three estimates of the realised niche (headline median, median of the alternative sample model, study-balanced mean).
A species is called a disagreement when the headline z is significant after Benjamini-Hochberg correction and the other two estimates
agree in sign and exceed the z threshold. The original rule (global offset, no sampling error, |z| > threshold for all three) is kept as
`disagrees_legacy` for comparison.

Outputs: calls.csv (supported species), calibration_models.csv (CV comparison), calibration_fit.csv (selected model, coefficients, tau),
offsets_phylum.csv, calibration_points.csv (calibration species with cross-validated offsets), call_comparison.csv (legacy vs new),
call_sensitivity.csv (how many species are flagged when one ingredient of the rule is changed or removed: shows which part makes the rule strict).
"""
import os

import numpy as np
import polars as pl
from scipy import stats

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
CAL = CFG["calibration"]
HEADLINE, ALT = CFG["headline"], CFG["alternative"]
THR, FDR = float(CFG["z_threshold"]), float(CFG["fdr"])
MIN_PH = int(CAL["min_phylum_species"])
KINDS = ["global", "phylum", "linear", "linear_phylum"]
ESTIMATES = {"": ("realised_q50", HEADLINE, "q50"), "_alt": ("alt_q50", ALT, "q50"), "_bp": ("realised_bp_balanced_mean", HEADLINE, "bpmean")}


# ---- offset models --------------------------------------------------------------------------------------------------------------------
def fit_offset(kind, ogt, phylum, d):
    """Fit an offset model on (ogt, phylum, d); returns (predict(ogt, phylum) -> mu, info)."""
    info = {"kind": kind}
    if kind.startswith("linear"):
        beta = N.huber_fit(np.c_[np.ones(len(ogt)), ogt], d)
        base = lambda o: beta[0] + beta[1] * np.asarray(o, dtype=float)      # noqa: E731
        info.update(intercept=float(beta[0]), slope=float(beta[1]))
    else:
        med = float(np.median(d))
        base = lambda o: np.full(len(np.atleast_1d(o)), med)                  # noqa: E731
        info.update(intercept=med, slope=0.0)
    offsets, grand = {}, 0.0
    if kind.endswith("phylum"):
        r = d - base(ogt)
        sd = N.robust_sd(r)
        r = np.clip(r, -3 * sd, 3 * sd) if sd > 0 else r                      # winsorised: the tails are what we want to call
        ph = np.asarray(phylum, dtype=str)
        names, inv, cnt = np.unique(ph, return_inverse=True, return_counts=True)
        keep = cnt >= MIN_PH
        if keep.sum() >= 2:
            means = np.array([r[inv == i].mean() for i in range(len(names))])
            within = np.concatenate([r[inv == i] - means[i] for i in range(len(names)) if keep[i]])
            s2 = max(float(within.var(ddof=1)) if len(within) > 1 else 1.0, 1e-6)
            shr, grand, tau2 = N.eb_shrink(means[keep], cnt[keep], s2)
            offsets = dict(zip(names[keep], shr))
            info.update(phylum_tau2=tau2, phylum_within_var=s2)
    info["grand_phylum_offset"] = grand

    def predict(o, p):
        o = np.atleast_1d(np.asarray(o, dtype=float))
        add = np.array([offsets.get(str(x), grand) for x in p])
        return base(o) + add

    info["phylum_offsets"] = offsets
    return predict, info


def cross_validate(kind, ogt, phylum, family, d):
    """Family-grouped repeated K-fold: returns the mean over repeats of the held-out prediction."""
    preds = np.zeros((int(CAL["cv_repeats"]), len(d)))
    for rep in range(int(CAL["cv_repeats"])):
        fold = N.grouped_folds(family, int(CAL["cv_folds"]), int(CAL["seed"]) + rep)
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            fn, _ = fit_offset(kind, ogt[tr], phylum[tr], d[tr])
            preds[rep, te] = fn(ogt[te], phylum[te])
    return preds


def solve_tau(e, se):
    """Biological spread tau such that the cross-validated residuals standardised by sqrt(tau^2 + se^2) have robust SD 1.

    (Subtracting the mean sampling variance from the residual variance is unstable: a few species with huge standard errors dominate it.)
    """
    ok = np.isfinite(e) & np.isfinite(se)
    e, se = e[ok], se[ok]
    f = lambda tau: N.robust_sd(e / np.sqrt(tau ** 2 + se ** 2)) - 1.0      # noqa: E731
    if f(0.0) <= 0:
        return 0.0
    lo, hi = 0.0, max(50.0, 2 * float(np.abs(e).max()))
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def two_sided_p(z):
    return 2 * stats.norm.sf(np.abs(z))


def main():
    niche = pl.read_csv(snakemake.input["niche"], infer_schema_length=10000).filter(pl.col("supported"))
    iv = pl.read_csv(snakemake.input["intervals"])
    keep = ["q05", "q25", "q50", "q75", "q95", "bpmean", "breadth"]

    def wide(variant, tag):
        d = iv.filter(pl.col("variant") == variant)
        cols = [pl.col(f"{s}_boot_{k}").alias(f"{tag}_{s}_{k}") for s in keep for k in ("se", "lo", "hi")]
        return d.select("taxonomy", *cols)

    df = niche.join(wide(HEADLINE, "h"), on="taxonomy", how="left")
    df = df.join(wide(ALT, "a"), on="taxonomy", how="left") if ALT != HEADLINE else df.join(
        wide(HEADLINE, "a"), on="taxonomy", how="left")
    df = df.with_columns(pl.col("family").fill_null("NA"), pl.col("phylum").fill_null("NA"),
                         pl.col("ogt_measured").is_not_null().alias("ogt_is_measured"))
    rmse_ogt = float(df["ogt_family_rmse"][0])
    # a missing standard error (species not in the interval table) is replaced by the median one; optional inflation (see z_check.csv)
    inflation = float(CFG["uncertainty"].get("se_inflation", 1.0))
    for tag in ("h", "a"):
        for s in keep:
            col = f"{tag}_{s}_se"
            df = df.with_columns((pl.col(col).fill_null(float(df[col].median())) * inflation).alias(col))
    logger.info(f"bootstrap standard errors multiplied by {inflation}")

    ogt, phylum, family = df["ogt"].to_numpy(), df["phylum"].to_numpy(), df["family"].to_numpy()
    is_meas = df["ogt_is_measured"].to_numpy()
    cal_mask = is_meas & np.isfinite(df["realised_q50"].to_numpy())
    logger.info(f"{df.height} supported species; {int(cal_mask.sum())} calibration species with a measured optimum; ogt RMSE {rmse_ogt:.2f}")

    # ---- compare offset models on the headline estimate ------------------------------------------------------------------------
    est_col, _, stat = ESTIMATES[""]
    d_cal = (df[est_col].to_numpy() - ogt)[cal_mask]
    rows, cvpred = [], {}
    for kind in KINDS:
        p = cross_validate(kind, ogt[cal_mask], phylum[cal_mask], family[cal_mask], d_cal)
        cvpred[kind] = p.mean(axis=0)
        e = d_cal[None, :] - p
        rows.append({"model": kind, "n": int(cal_mask.sum()), "cv_mae": float(np.abs(e).mean()), "cv_rmse": float(np.sqrt((e ** 2).mean())),
                     "cv_median_abs_error": float(np.median(np.abs(e))), "cv_robust_sd": float(np.mean([N.robust_sd(x) for x in e])),
                     "cv_bias": float(e.mean())})
        logger.info(f"CV {kind}: MAE {rows[-1]['cv_mae']:.3f}, RMSE {rows[-1]['cv_rmse']:.3f}, robust SD {rows[-1]['cv_robust_sd']:.3f}")
    models = pl.DataFrame(rows)
    selected = str(CAL["offset_model"])
    if selected == "auto":
        selected = models.sort("cv_mae")["model"][0]
    models = models.with_columns((pl.col("model") == selected).alias("selected"),
                                 (1 - pl.col("cv_mae") / models.filter(pl.col("model") == "global")["cv_mae"][0]).alias("mae_gain_vs_global"))
    logger.info(f"selected offset model: {selected}")

    # ---- fit the selected model and score every supported species, for each of the three estimates -----------------------------------
    fit_rows, out_cols = [], []
    legacy_flags, parts = {}, {}
    for suffix, (col, variant, stat) in ESTIMATES.items():
        tag = "h" if suffix != "_alt" else "a"
        est = df[col].to_numpy()
        se = df[f"{tag}_{stat}_se"].to_numpy()
        d_all = est - ogt
        ok_cal = cal_mask & np.isfinite(est)
        fn, info = fit_offset(selected, ogt[ok_cal], phylum[ok_cal], d_all[ok_cal])
        cv = cross_validate(selected, ogt[ok_cal], phylum[ok_cal], family[ok_cal], d_all[ok_cal]).mean(axis=0)
        resid_cv = d_all[ok_cal] - cv
        var_res = N.robust_sd(resid_cv) ** 2
        tau2 = solve_tau(resid_cv, se[ok_cal]) ** 2
        mu = fn(ogt, phylum)
        sd = np.sqrt(tau2 + se ** 2 + np.where(is_meas, 0.0, rmse_ogt ** 2))
        z = (d_all - mu) / sd
        # legacy: one global offset and robust SD, no sampling error
        med0, mad0 = float(np.median(d_all[ok_cal])), N.robust_sd(d_all[ok_cal])
        sd0 = np.where(is_meas, mad0, np.sqrt(mad0 ** 2 + rmse_ogt ** 2))
        z0 = (d_all - med0) / sd0
        legacy_flags[suffix] = z0
        parts[suffix] = dict(d=d_all, mu=mu, se=se, tau2=tau2, med0=med0)
        df = df.with_columns(pl.Series(f"offset_expected{suffix}", mu), pl.Series(f"offset_sd{suffix}", sd), pl.Series(f"z_offset{suffix}", z),
                             pl.Series(f"z_legacy{suffix}", z0))
        fit_rows.append({"estimate": col, "model": selected, "n_cal": int(ok_cal.sum()), "intercept": info["intercept"], "slope": info["slope"],
                         "global_median_offset": med0, "global_robust_sd": mad0, "cv_robust_sd": float(np.sqrt(var_res)),
                         "tau_biological": float(np.sqrt(tau2)), "median_se": float(np.nanmedian(se[ok_cal])), "ogt_rmse": rmse_ogt,
                         "phylum_tau": float(np.sqrt(info.get("phylum_tau2", 0.0))), "n_phyla": len(info["phylum_offsets"])})
        logger.info(f"{col}: intercept {info['intercept']:.2f}, slope {info['slope']:.3f}, tau_bio {np.sqrt(tau2):.2f}, "
                    f"global median {med0:.2f} +- {mad0:.2f}")
        if suffix == "":
            headline_info, headline_fn = info, fn
            headline_cv, headline_mask = cv, ok_cal

    # ---- calls -------------------------------------------------------------------------------------------------------------------------
    z, za, zb = df["z_offset"].to_numpy(), df["z_offset_alt"].to_numpy(), df["z_offset_bp"].to_numpy()
    p = np.where(np.isfinite(z), two_sided_p(z), np.nan)
    q = N.bh_fdr(p)
    same = (np.sign(z) == np.sign(za)) & (np.sign(z) == np.sign(zb))
    new = (q < FDR) & (np.abs(za) > THR) & (np.abs(zb) > THR) & same
    z0, z0a, z0b = (np.asarray(legacy_flags[s], dtype=float) for s in ("", "_alt", "_bp"))
    legacy = (np.abs(z0) > THR) & (np.abs(z0a) > THR) & (np.abs(z0b) > THR) & (np.sign(z0) == np.sign(z0a)) & (np.sign(z0) == np.sign(z0b))
    outside = (df["frac_below_tmin"].fill_null(0).to_numpy() > 0.5) | (df["frac_above_tmax"].fill_null(0).to_numpy() > 0.5)
    df = df.with_columns(
        pl.Series("p_offset", p), pl.Series("q_offset", q), pl.Series("disagrees", new), pl.Series("disagrees_legacy", legacy),
        pl.Series("disagrees_primary_only", q < FDR), pl.Series("outside_range", outside),
        pl.Series("direction", np.where(new, np.where(z < 0, "colder", "warmer"), "")),
        (pl.col("realised_q50") - pl.col("ogt")).alias("delta_median_ogt"),
        (pl.col("realised_breadth") / pl.col("fund_breadth")).alias("breadth_ratio"),
        (pl.col("realised_breadth") - pl.col("fund_breadth")).alias("breadth_diff"))
    logger.info(f"disagreements: new {int(new.sum())} (colder {int((new & (z < 0)).sum())}, warmer {int((new & (z > 0)).sum())}); "
                f"legacy {int(legacy.sum())}; both {int((new & legacy).sum())}; headline-only FDR {int((q < FDR).sum())}")

    # legacy vs new, overall and by direction
    comp = []
    for label, m in (("all", np.ones(len(z), bool)), ("colder", z < 0), ("warmer", z > 0), ("measured optimum", is_meas), ("predicted optimum", ~is_meas)):
        comp.append({"subset": label, "n_species": int(m.sum()), "legacy": int((legacy & m).sum()), "new": int((new & m).sum()),
                     "both": int((legacy & new & m).sum()), "legacy_only": int((legacy & ~new & m).sum()), "new_only": int((~legacy & new & m).sum())})

    # ---- where does the strictness come from? flags under modified versions of the rule ---------------------------------------------------
    def zs(suffix, mu=None, tau2=None, se=True, rmse=True):
        c = parts[suffix]
        var = (c["tau2"] if tau2 is None else tau2) + (c["se"] ** 2 if se else 0.0) + (np.where(is_meas, 0.0, rmse_ogt ** 2) if rmse else 0.0)
        return (c["d"] - (c["mu"] if mu is None else mu)) / np.sqrt(var)

    def rule(zz, fdr=True, confirm=True):
        z1, z2, z3 = zz
        qq = N.bh_fdr(np.where(np.isfinite(z1), two_sided_p(z1), np.nan))
        first = (qq < FDR) if fdr else (np.abs(z1) > THR)
        agree = (np.abs(z2) > THR) & (np.abs(z3) > THR) & (np.sign(z1) == np.sign(z2)) & (np.sign(z1) == np.sign(z3)) if confirm else True
        return first & agree

    sfx = ("", "_alt", "_bp")
    glob_mu = {k: np.full(len(ogt), parts[k]["med0"]) for k in sfx}
    scen = {
        "current rule": rule([zs(k) for k in sfx]),
        "no confirmation by the alternative variant and study-balanced mean": rule([zs(k) for k in sfx], confirm=False),
        "no FDR control (|z| > threshold on headline)": rule([zs(k) for k in sfx], fdr=False),
        "no FDR control and no confirmation": rule([zs(k) for k in sfx], fdr=False, confirm=False),
        "single offset instead of the selected offset model": rule([zs(k, mu=glob_mu[k]) for k in sfx]),
        "without OGT model error in the denominator": rule([zs(k, rmse=False) for k in sfx]),
        "without niche SE in the denominator": rule([zs(k, se=False) for k in sfx]),
        "spread (tau) only in the denominator": rule([zs(k, se=False, rmse=False) for k in sfx]),
        "single offset, spread only": rule([zs(k, mu=glob_mu[k], se=False, rmse=False) for k in sfx]),
        "legacy rule": legacy,
    }
    z_cur = zs("")
    sens = []
    for name, flag in scen.items():
        sens.append({"scenario": name, "n_flagged": int(flag.sum()), "n_colder": int((flag & (z_cur < 0)).sum()), "n_warmer": int((flag & (z_cur > 0)).sum()),
                     "n_measured_optimum": int((flag & is_meas).sum()), "n_predicted_optimum": int((flag & ~is_meas).sum()),
                     "share_of_species": float(flag.mean())})
        logger.info(f"scenario {name}: {sens[-1]['n_flagged']} flagged")
    sens = pl.DataFrame(sens)

    # ---- outputs --------------------------------------------------------------------------------------------------------------------------
    d = os.path.dirname(snakemake.output["calls"])
    os.makedirs(d, exist_ok=True)
    cols = ["taxonomy", "species", "phylum", "class", "family", "n_genomes", "ogt", "ogt_measured", "ogt_is_measured", "ogt_pred", "ogt_sd", "tmin", "tmax",
            "fund_breadth", "realised_n_samples", "realised_n_bioprojects", "realised_mean", "realised_q05", "realised_q25", "realised_q50",
            "realised_q75", "realised_q95", "realised_bp_balanced_mean", "realised_breadth", "alt_q50", "alt_n_samples", "measured_q50", "measured_n_samples",
            "h_q05_lo", "h_q05_hi", "h_q50_lo", "h_q50_hi", "h_q95_lo", "h_q95_hi", "h_q50_se", "h_breadth_se", "h_breadth_lo", "h_breadth_hi", "a_q50_se",
            "frac_below_tmin", "frac_above_tmax", "dominant_organism", "dominant_organism_share", "dominant_domain", "dominant_biome",
            "offset_expected", "offset_sd", "z_offset", "z_offset_alt", "z_offset_bp", "z_legacy", "p_offset", "q_offset", "direction", "disagrees",
            "disagrees_legacy", "disagrees_primary_only", "outside_range", "delta_median_ogt", "breadth_ratio", "breadth_diff"]
    df.select([c for c in cols if c in df.columns]).write_csv(snakemake.output["calls"])
    models.write_csv(snakemake.output["models"])
    pl.DataFrame(fit_rows).write_csv(snakemake.output["fit"])
    pl.DataFrame(comp).write_csv(snakemake.output["comparison"])
    sens.write_csv(snakemake.output["sensitivity"])

    # phylum offsets of the selected model (headline estimate)
    cal = df.filter(pl.Series(headline_mask))        # same rows (and order) as the cross-validated predictions
    ph_rows = []
    offs = headline_info["phylum_offsets"]
    d_cal_h = (cal["realised_q50"] - cal["ogt"]).to_numpy()
    ref_ogt = float(np.median(cal["ogt"].to_numpy()))
    for ph in cal["phylum"].unique().to_list():
        m = (cal["phylum"] == ph).to_numpy()
        ph_rows.append({"phylum": ph, "n_cal": int(m.sum()), "n_supported": int((df["phylum"] == ph).sum()), "raw_median_offset": float(np.median(d_cal_h[m])),
                        "raw_mean_offset": float(d_cal_h[m].mean()),
                        "shrunk_offset": float(headline_fn([ref_ogt], [ph])[0]),      # expected offset at the median calibration optimum
                        "in_model": ph in offs})
    pl.DataFrame(ph_rows).sort("n_supported", descending=True).write_csv(snakemake.output["phylum_offsets"])
    pts = cal.select("taxonomy", "phylum", "ogt", "tmin", "tmax", "realised_q50", "h_q50_se").with_columns(
        pl.Series("offset", d_cal_h), pl.Series("offset_cv_pred", headline_cv), pl.Series("offset_global_cv_pred", cvpred["global"]))
    pts.write_csv(snakemake.output["points"])


main()
