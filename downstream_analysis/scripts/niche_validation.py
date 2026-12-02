"""Is the realised niche reliable, and how much do the analysis choices matter?

Outputs (results/niche/tables/<variable>/):
  variant_summary.csv     per variant (<best|alt>_<filter>): supported species, agreement with independent information
                          (measured optimum, niche from measured sample labels only)
  variant_agreement.csv   pairs of variants: how much the niche (q05 / q50 / q95) of the species supported in both changes
  model_agreement_phylum.csv  best vs taxonomic sample model by phylum (headline filter): does circularity / model choice matter anywhere?
  threshold_sensitivity.csv  min_samples x min_bioprojects grid: species kept, calibration offset and its spread, correlation with measured optima
  reliability.csv         split-half reliability: bioprojects are randomly divided in two halves, the niche is estimated in each half
  reliability_by_n.csv    the same, by number of samples of the species
  z_check.csv             are the bootstrap standard errors right? standardised differences between half-sample estimates (should have SD ~ 1)
  uncertainty_components.csv  standard error from study sampling alone vs study sampling + sample prediction error
  shrinkage_samples.csv   sample model on real labelled samples (leave-one-bioproject-out): mean prediction per bin of the real value, SD, slope of pred on real
  shrinkage_species.csv   species niche (q05 / q50 / q95) from the same labelled samples, measured vs predicted: the shrinkage as it reaches the niche
  range_coverage.csv      share of a species' abundance outside its genome-based [Tmin, Tmax], measured vs predicted bounds (fundamental variables)
"""
import os

import numpy as np
import polars as pl
from scipy import stats

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
VAL = CFG["validation"]
FUND = bool(snakemake.params["fundamental"])
MIN_SAMPLES, MIN_BP = int(CFG["min_samples"]), int(CFG["min_bioprojects"])
HEADLINE = CFG["headline"]
OUT = os.path.dirname(snakemake.output["variant_summary"])
RNG = np.random.default_rng(int(VAL["seed"]))
STATS3 = ["q05", "q50", "q95"]


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan, np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), float(stats.spearmanr(a[ok], b[ok])[0])


# ---- variants --------------------------------------------------------------------------------------------------------------------------
def variant_outputs(var, niche):
    names = var["variant"].unique().to_list()
    ref = niche.select("taxonomy", "ogt_measured", "measured_q50", "measured_n_samples") if FUND else niche.select("taxonomy", "measured_q50", "measured_n_samples")
    rows = []
    for name in names:
        v = var.filter((pl.col("variant") == name) & pl.col("supported")).join(ref, on="taxonomy", how="left")
        row = {"variant": name, "n_supported": v.height, "median_q50": float(v["q50"].median()), "median_breadth": float((v["q95"] - v["q05"]).median())}
        m = v.filter(pl.col("measured_n_samples") >= 5)
        r, rho = corr(m["q50"].to_numpy(), m["measured_q50"].to_numpy()) if name != "measured" else (np.nan, np.nan)
        row.update(n_vs_measured_labels=m.height, r_vs_measured_labels=r, rho_vs_measured_labels=rho)
        if FUND:
            c = v.filter(pl.col("ogt_measured").is_not_null())
            r, rho = corr(c["q50"].to_numpy(), c["ogt_measured"].to_numpy())
            d = (c["q50"] - c["ogt_measured"]).to_numpy()
            row.update(n_vs_measured_optimum=c.height, r_vs_measured_optimum=r, rho_vs_measured_optimum=rho,
                       offset_median=float(np.median(d)) if len(d) else np.nan, offset_robust_sd=N.robust_sd(d))
        rows.append(row)
    pl.DataFrame(rows).write_csv(snakemake.output["variant_summary"])

    pairs = [(n, HEADLINE) for n in names if n not in (HEADLINE, "measured")]
    pairs += [(f"best_{f}", f"alt_{f}") for f in N.FILTERS if f"best_{f}" in names and f"alt_{f}" in names]
    rows = []
    for a, b in dict.fromkeys(pairs):
        j = (var.filter((pl.col("variant") == a) & pl.col("supported")).join(var.filter((pl.col("variant") == b) & pl.col("supported")),
                                                                              on="taxonomy", suffix="_b"))
        row = {"variant_a": a, "variant_b": b, "n_species": j.height}
        for s in STATS3:
            x, y = j[s].to_numpy(), j[f"{s}_b"].to_numpy()
            r, rho = corr(x, y)
            row.update({f"r_{s}": r, f"rho_{s}": rho, f"mean_diff_{s}": float(np.mean(x - y)) if j.height else np.nan,
                        f"mad_{s}": float(np.median(np.abs(x - y))) if j.height else np.nan})
        rows.append(row)
    pl.DataFrame(rows).write_csv(snakemake.output["variant_agreement"])

    alt = CFG["alternative"]
    a_ = var.filter((pl.col("variant") == HEADLINE) & pl.col("supported")).select("taxonomy", "q50")
    b_ = var.filter((pl.col("variant") == alt) & pl.col("supported")).select("taxonomy", pl.col("q50").alias("q50_alt"))
    j = a_.join(b_, on="taxonomy").with_columns(pl.col("taxonomy").str.extract(r"p__([^;]*)").alias("phylum"))
    rows = []
    for ph, g in j.group_by("phylum"):
        if g.height >= 30:
            r, rho = corr(g["q50"].to_numpy(), g["q50_alt"].to_numpy())
            rows.append({"phylum": ph[0], "n_species": g.height, "r_q50": r, "rho_q50": rho, "mean_diff": float((g["q50"] - g["q50_alt"]).mean()),
                         "mad": float((g["q50"] - g["q50_alt"]).abs().median())})
    pl.DataFrame(rows, schema={"phylum": pl.Utf8, "n_species": pl.Int64, "r_q50": pl.Float64, "rho_q50": pl.Float64, "mean_diff": pl.Float64,
                               "mad": pl.Float64}).sort("n_species", descending=True).write_csv(snakemake.output["model_agreement_phylum"])


def threshold_outputs(var, niche):
    v = var.filter(pl.col("variant") == HEADLINE)
    if FUND:
        v = v.join(niche.select("taxonomy", "ogt_measured"), on="taxonomy", how="left")
    rows = []
    for ms in VAL["thresholds"]["min_samples"]:
        for mb in VAL["thresholds"]["min_bioprojects"]:
            s = v.filter((pl.col("n_samples") >= ms) & (pl.col("n_bioprojects") >= mb))
            row = {"min_samples": ms, "min_bioprojects": mb, "n_supported": s.height}
            if FUND:
                c = s.filter(pl.col("ogt_measured").is_not_null())
                d = (c["q50"] - c["ogt_measured"]).to_numpy()
                r, rho = corr(c["q50"].to_numpy(), c["ogt_measured"].to_numpy())
                row.update(n_calibration=c.height, offset_median=float(np.median(d)) if len(d) else np.nan, offset_robust_sd=N.robust_sd(d) if len(d) else np.nan,
                           r_vs_measured_optimum=r)
            rows.append(row)
    pl.DataFrame(rows).write_csv(snakemake.output["threshold_sensitivity"])


# ---- reliability and standard-error check --------------------------------------------------------------------------------------------------
def headline_long(samples, rel):
    model, filt = N.parse_variant(HEADLINE)
    v = N.variant_frame(samples, model, filt, list(CFG["strict_classes"]))
    return rel.join(v, on="sample", how="inner").with_columns((pl.col("w") * pl.col("wmult")).alias("w"))


def reliability_outputs(long):
    half_min_n, half_min_bp = max(MIN_SAMPLES // 2, 3), 2
    bps = long["bioproject"].unique().to_list()
    rows, by_n = [], []
    for rep in range(int(VAL["split_repeats"])):
        half = RNG.integers(0, 2, len(bps))
        mp = pl.DataFrame({"bioproject": bps, "half": half})
        parts = []
        for h in (0, 1):
            sub = long.join(mp.filter(pl.col("half") == h).select("bioproject"), on="bioproject", how="inner")
            parts.append(N.species_summary(sub.select("taxonomy", "w", "temp", "bioproject"), "", extra=False).filter(
                (pl.col("n_samples") >= half_min_n) & (pl.col("n_bioprojects") >= half_min_bp)))
        j = parts[0].join(parts[1], on="taxonomy", suffix="_b")
        for s in STATS3 + ["bp_balanced_mean"]:
            x, y = j[s].to_numpy(), j[f"{s}_b"].to_numpy()
            r, rho = corr(x, y)
            rows.append({"repeat": rep, "stat": s, "n_species": j.height, "r": r, "spearman_brown": 2 * r / (1 + r) if r == r else np.nan, "rho": rho,
                         "mad": float(np.median(np.abs(x - y)))})
        tot = (j["n_samples"] + j["n_samples_b"]).to_numpy()
        for lo, hi in ((20, 40), (40, 80), (80, 160), (160, 10 ** 9)):
            m = (tot >= lo) & (tot < hi)
            if m.sum() >= 30:
                r, _ = corr(j["q50"].to_numpy()[m], j["q50_b"].to_numpy()[m])
                by_n.append({"repeat": rep, "n_samples_low": lo, "n_samples_high": hi if hi < 10 ** 9 else None, "n_species": int(m.sum()), "r": r,
                             "spearman_brown": 2 * r / (1 + r), "mad": float(np.median(np.abs(j["q50"].to_numpy()[m] - j["q50_b"].to_numpy()[m])))})
    pl.DataFrame(rows).write_csv(snakemake.output["reliability"])
    pl.DataFrame(by_n, schema={"repeat": pl.Int64, "n_samples_low": pl.Int64, "n_samples_high": pl.Int64, "n_species": pl.Int64, "r": pl.Float64,
                               "spearman_brown": pl.Float64, "mad": pl.Float64}).write_csv(snakemake.output["reliability_by_n"])
    summ = pl.DataFrame(rows).group_by("stat").agg(pl.col("r").mean(), pl.col("spearman_brown").mean(), pl.col("n_species").mean())
    logger.info("split-half reliability (Spearman-Brown): " + str({r["stat"]: round(r["spearman_brown"], 3) for r in summ.to_dicts()}))


def species_arrays(long, species):
    sub = long.filter(pl.col("taxonomy").is_in(species)).sort("taxonomy")
    g = sub.select(pl.col("taxonomy").rle_id().alias("g"))["g"].to_numpy()
    starts = np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)]
    return sub, starts


def z_check_outputs(long, lobo):
    cnt = long.group_by("taxonomy").agg(pl.len().alias("n"), pl.col("bioproject").n_unique().alias("k"))
    cand = cnt.filter((pl.col("n") >= MIN_SAMPLES) & (pl.col("k") >= 2 * MIN_BP))["taxonomy"].to_list()
    species = list(RNG.choice(cand, size=min(int(VAL["z_check_species"]), len(cand)), replace=False))
    sub, starts = species_arrays(long, species)
    temp, w = sub["temp"].to_numpy().astype(float), sub["w"].to_numpy().astype(float)
    bpc = sub["bioproject"].rank("dense").to_numpy().astype(np.int64)
    real = sub["real"].to_numpy().astype(bool)
    names = sub["taxonomy"].gather(starts[:-1].tolist()).to_list()
    lo = pl.read_csv(lobo).drop_nulls(["real", "pred"])
    edges, grid = N.residual_grid(lo["pred"].to_numpy(), lo["real"].to_numpy(), int(CFG["uncertainty"]["residual_bins"]))
    nb = np.where(real, -1, N.bin_index(temp, edges))
    B = int(VAL["z_check_boot"])
    zrows, comp = [], []
    for i, name in enumerate(names):
        a, b = starts[i], starts[i + 1]
        _, bp = np.unique(bpc[a:b], return_inverse=True)
        k = bp.max() + 1
        # whole-species standard errors: study sampling alone vs study sampling + sample prediction error
        s_only = N.bootstrap_species(temp[a:b], w[a:b], bp, nb[a:b], None, B, RNG)
        s_all = N.bootstrap_species(temp[a:b], w[a:b], bp, nb[a:b], grid, B, RNG)
        comp.append({"taxonomy": name, "n_samples": b - a, "n_bioprojects": int(k), "se_q50_study": float(s_only[:, 2].std(ddof=1)),
                     "se_q50_total": float(s_all[:, 2].std(ddof=1)), "se_q05_study": float(s_only[:, 0].std(ddof=1)), "se_q05_total": float(s_all[:, 0].std(ddof=1)),
                     "se_q95_study": float(s_only[:, 4].std(ddof=1)), "se_q95_total": float(s_all[:, 4].std(ddof=1))})
        for rep in range(2):                          # two random splits of the species' own bioprojects
            perm = RNG.permutation(k)
            halves = [np.isin(bp, perm[: k // 2]), np.isin(bp, perm[k // 2: 2 * (k // 2)])]
            est, se = [], []
            for h in halves:
                _, bph = np.unique(bp[h], return_inverse=True)
                est.append(N.weighted_quantile(temp[a:b][h], w[a:b][h])[[0, 2, 4]])
                # with the prediction noise (grid), so the SE is the one the intervals use; study resampling alone omits the error the halves differ by
                rep_ = N.bootstrap_species(temp[a:b][h], w[a:b][h], bph, nb[a:b][h], grid, B, RNG)
                se.append(rep_[:, [0, 2, 4]].std(axis=0, ddof=1))
            for j, s in enumerate(STATS3):
                d = est[0][j] - est[1][j]
                sd = float(np.sqrt(se[0][j] ** 2 + se[1][j] ** 2))
                zrows.append({"taxonomy": name, "split": rep, "stat": s, "n_samples": b - a, "n_bioprojects": int(k), "diff": float(d), "se_diff": sd,
                              "z": float(d / sd) if sd > 0 else np.nan})
    z = pl.DataFrame(zrows)
    z.write_csv(snakemake.output["z_check"])
    pl.DataFrame(comp).write_csv(snakemake.output["uncertainty_components"])
    for s in STATS3:
        zz = z.filter(pl.col("stat") == s)["z"].drop_nulls().to_numpy()
        logger.info(f"standard-error check {s}: SD(z) = {zz.std(ddof=1):.2f} (robust {N.robust_sd(zz):.2f}), |z| < 1.96 in {np.mean(np.abs(zz) < 1.96):.1%} of {len(zz)} splits")


def shrinkage_outputs(rel, lobo):
    """Shrinkage of the sample model on real labelled samples, and what it does to species niches (same samples, measured vs predicted)."""
    lo = pl.read_csv(lobo).drop_nulls(["real", "pred"]).rename({"acc": "sample", "group": "bioproject"})
    pl.DataFrame(N.shrinkage_by_bin(lo["real"].to_numpy(), lo["pred"].to_numpy(), int(CFG["uncertainty"]["residual_bins"]))).write_csv(
        snakemake.output["shrinkage_samples"])
    long = rel.join(lo, on="sample", how="inner")
    # same samples, weights and support rule for both niches, so any difference is the sample model's error (leave-one-bioproject-out)
    parts = [N.species_summary(long.select("taxonomy", "w", pl.col(c).alias("temp"), "bioproject"), "", extra=False).select(
        "taxonomy", "n_samples", "n_bioprojects", *[pl.col(s).alias(f"{s}_{c}") for s in STATS3]) for c in ("real", "pred")]
    j = parts[0].join(parts[1].drop("n_samples", "n_bioprojects"), on="taxonomy").filter(
        (pl.col("n_samples") >= MIN_SAMPLES) & (pl.col("n_bioprojects") >= MIN_BP))
    j.with_columns(*[(pl.col(f"{s}_pred") - pl.col(f"{s}_real")).alias(f"{s}_diff") for s in STATS3]).write_csv(snakemake.output["shrinkage_species"])
    logger.info("shrinkage, mean predicted - measured niche over " + f"{j.height} species: " + str({s: round(float((j[f'{s}_pred'] - j[f'{s}_real']).mean()), 2) for s in STATS3}))


def range_outputs(niche):
    rows = []
    if FUND:
        s = niche.filter(pl.col("supported") & pl.col("frac_below_tmin").is_not_null())
        for label, m in (("both bounds measured", pl.col("tmin_measured").is_not_null() & pl.col("tmax_measured").is_not_null()),
                         ("bounds predicted", pl.col("tmin_measured").is_null() & pl.col("tmax_measured").is_null()), ("all", pl.lit(True))):
            g = s.filter(m)
            rows.append({"bounds": label, "n_species": g.height, "median_frac_below": float(g["frac_below_tmin"].median()) if g.height else np.nan,
                         "median_frac_above": float(g["frac_above_tmax"].median()) if g.height else np.nan,
                         "share_mostly_below": float((g["frac_below_tmin"] > 0.5).mean()) if g.height else np.nan,
                         "share_mostly_above": float((g["frac_above_tmax"] > 0.5).mean()) if g.height else np.nan})
    pl.DataFrame(rows, schema={"bounds": pl.Utf8, "n_species": pl.Int64, "median_frac_below": pl.Float64, "median_frac_above": pl.Float64,
                               "share_mostly_below": pl.Float64, "share_mostly_above": pl.Float64}).write_csv(snakemake.output["range_coverage"])


def main():
    os.makedirs(OUT, exist_ok=True)
    niche = pl.read_csv(snakemake.input["niche"], infer_schema_length=10000)
    var = pl.read_csv(snakemake.input["variants"], infer_schema_length=10000)
    variant_outputs(var, niche)
    threshold_outputs(var, niche)
    range_outputs(niche)
    samples = pl.read_csv(snakemake.input["samples"], infer_schema_length=10000)
    rel = (pl.scan_csv(snakemake.input["relabund"]).filter(pl.col("relabund") >= float(CFG["min_relabund"]))
           .select("sample", pl.col("relabund").alias("w"), "taxonomy").collect())
    long = headline_long(samples, rel)
    reliability_outputs(long)
    z_check_outputs(long, snakemake.input["lobo_best"])
    shrinkage_outputs(rel, snakemake.input["lobo_best"])


main()
