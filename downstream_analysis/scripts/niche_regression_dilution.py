"""Regression dilution of the offset model: is an offset fitted on MEASURED optima valid for species whose optimum is PREDICTED?

The expected offset (realised median - optimum) is fitted on the calibration species, whose optimum was measured, as a function of the optimum
(`niche_calibration`, linear model). It is then applied to the ~35,000 species whose optimum is predicted by the OGT model. A predicted optimum is a
noisy, shrunk version of the true one, so E[offset | predicted optimum] is not E[offset | measured optimum].

Regression calibration (the simplest correction): fit the offset on the same kind of predictor it is applied to. For the calibration species the
OGT model's family-held-out (cross-validated) prediction exists (`scheme == family` in the OGT evaluation predictions: the species' family was not in
the training data, as for a new species). The offset is regressed on that prediction instead of on the measured optimum.

Outputs: regression_dilution_points.csv (calibration species: measured and cross-validated optimum, realised median; for the figure) and
regression_dilution.csv (one row per fit): predictor, n, intercept, slope, robust SD of the residuals, and for the species with a predicted
optimum the mean expected offset under the fit and the number of species whose expected offset differs by > 1 and > 2 degrees from the current model;
plus the reliability of the predictor on the calibration species (correlation and slope of measured on cross-validated optimum).
"""
import os

import numpy as np
import polars as pl

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

THR = float(snakemake.params["cfg"]["z_threshold"])


def main():
    calls = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000)
    smap = pl.read_csv(snakemake.input["species_map"])
    ev = pl.read_csv(snakemake.input["ogt_predictions"]).filter(pl.col("scheme") == "family")
    cv = (smap.join(ev.select("acc", pl.col("pred").alias("cv_pred")), on="acc", how="inner").group_by("taxonomy").agg(pl.col("cv_pred").mean().alias("ogt_cv")))
    df = calls.join(cv, on="taxonomy", how="left")
    cal = df.filter(pl.col("ogt_is_measured") & pl.col("ogt_cv").is_not_null() & pl.col("realised_q50").is_not_null())
    pred = df.filter(~pl.col("ogt_is_measured") & pl.col("realised_q50").is_not_null())
    logger.info(f"{cal.height} calibration species with a cross-validated optimum; {pred.height} species with a predicted optimum")

    r = cal["realised_q50"].to_numpy()
    xm, xc = cal["ogt_measured"].to_numpy(), cal["ogt_cv"].to_numpy()
    # the offset of a species is defined with ITS optimum (measured for the calibration species, predicted for the others): applied to the
    # predicted-optimum species, the response is realised - predicted optimum, so the cross-validated fit uses realised - cross-validated optimum
    fits = {"measured optimum (current)": (xm, r - xm), "cross-validated predicted optimum": (xc, r - xc)}
    xp = pred["ogt"].to_numpy()                                    # predicted optimum of the other species
    dp_real = (pred["realised_q50"] - pred["ogt"]).to_numpy()
    sd = pred["offset_sd"].to_numpy()
    rows, mus = [], {}
    for name, (x, d) in fits.items():
        b = N.huber_fit(np.c_[np.ones(len(x)), x], d)
        res = d - (b[0] + b[1] * x)
        mu = b[0] + b[1] * xp
        mus[name] = mu
        z = (dp_real - mu) / sd
        rows.append({"fit": name, "n_calibration": int(len(x)), "intercept": float(b[0]), "slope": float(b[1]), "residual_robust_sd": N.robust_sd(res),
                     "n_predicted_species": int(len(xp)), "mean_expected_offset_predicted_species": float(np.nanmean(mu)),
                     "n_flagged_abs_z_gt_threshold": int((np.abs(z) > THR).sum())})
    base, alt = mus["measured optimum (current)"], mus["cross-validated predicted optimum"]
    rows[1].update(n_expected_offset_differs_gt_1=int((np.abs(alt - base) > 1).sum()), n_expected_offset_differs_gt_2=int((np.abs(alt - base) > 2).sum()),
                   mean_abs_expected_offset_difference=float(np.nanmean(np.abs(alt - base))))
    slope_meas_on_cv = float(np.polyfit(xc, xm, 1)[0])
    rows[1].update(corr_measured_vs_cv_optimum=float(np.corrcoef(xm, xc)[0, 1]), slope_measured_on_cv_optimum=slope_meas_on_cv,
                   sd_measured_optimum=float(xm.std()), sd_cv_optimum=float(xc.std()))
    if snakemake.output.get("points"):             # optional: rule definitions from before 2026-10-30 have no such output
        cal.select("taxonomy", "ogt_measured", "ogt_cv", "realised_q50").write_csv(snakemake.output["points"])
    out = pl.DataFrame(rows, infer_schema_length=None)
    os.makedirs(os.path.dirname(snakemake.output["dilution"]), exist_ok=True)
    out.write_csv(snakemake.output["dilution"])
    logger.info("\n" + str(out.transpose(include_header=True, header_name="field")))


main()
