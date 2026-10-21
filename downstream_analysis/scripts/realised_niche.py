"""Realised temperature niche of every species vs its genome-based fundamental niche.

Realised niche: for each species (SingleM/Sandpiper species string) the abundance-weighted distribution
of the (predicted or measured) temperature of the samples it occurs in.
Fundamental niche: Tmin / Topt / Tmax predicted from the genome (model_training OGT models), averaged over
the GlobDB genomes that carry the species string.

Disagreements are only meaningful against a baseline, so species whose growth temperatures were MEASURED
(the model's training labels) form a calibration set: their realised-vs-measured offset is the expected
offset between a lab optimum and where a species is found in nature. A species disagrees when its offset
leaves that distribution by more than the combined spread and genome-model error.
"""
import os

import numpy as np
import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
QS = [0.05, 0.25, 0.5, 0.75, 0.95]
MIN_SAMPLES, MIN_BP = int(CFG["min_samples"]), int(CFG["min_bioprojects"])


def load_temperature(path, measured_only=False):
    df = pl.read_csv(path)
    if measured_only:
        df = df.filter(pl.col("real_or_pred") == "real")
    return df.select(pl.col("acc").alias("sample"), pl.col("value").alias("temp"))


def realised(long, prefix):
    """Per-taxonomy abundance-weighted niche summary of `long` (taxonomy, w, temp, bioproject)."""
    long = long.sort("taxonomy", "temp").with_columns(
        pl.col("w").cum_sum().over("taxonomy").alias("_cw"), pl.col("w").sum().over("taxonomy").alias("_tot"))
    base = long.group_by("taxonomy").agg(
        pl.len().alias("n_samples"), pl.col("bioproject").n_unique().alias("n_bioprojects"),
        ((pl.col("w") * pl.col("temp")).sum() / pl.col("w").sum()).alias("mean"),
        pl.col("temp").std().alias("sd_unweighted"),
        (pl.col("w").max() / pl.col("w").sum()).alias("max_sample_share"))
    out = base
    for q in QS:
        qdf = (long.filter(pl.col("_cw") >= q * pl.col("_tot")).group_by("taxonomy")
               .agg(pl.col("temp").first().alias(f"q{int(q * 100):02d}")))
        out = out.join(qdf, on="taxonomy", how="left")
    # each bioproject counts once: mean of per-bioproject weighted means (guards against one dominant study)
    bp = (long.group_by("taxonomy", "bioproject")
          .agg(((pl.col("w") * pl.col("temp")).sum() / pl.col("w").sum()).alias("m"))
          .group_by("taxonomy").agg(pl.col("m").mean().alias("bp_balanced_mean")))
    out = out.join(bp, on="taxonomy", how="left")
    return out.rename({c: f"{prefix}_{c}" for c in out.columns if c != "taxonomy"})


def main():
    species_map = pl.read_csv(snakemake.input["species_map"])
    ogt = pl.read_csv(snakemake.input["ogt"], infer_schema_length=None)
    meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
        pl.col("acc").alias("sample"), "bioproject").with_columns(pl.col("bioproject").fill_null("NA"))

    rel = (pl.scan_csv(snakemake.input["relabund"]).filter(pl.col("relabund") >= float(CFG["min_relabund"]))
           .select("sample", pl.col("relabund").alias("w"), "taxonomy"))

    tables = []
    for name, path, measured in (("realised", snakemake.input["temp_primary"], False),
                                 ("measured", snakemake.input["temp_primary"], True),
                                 ("alt", snakemake.input["temp_alt"], False)):
        long = rel.join(load_temperature(path, measured).lazy(), on="sample", how="inner") \
                  .join(meta.lazy(), on="sample", how="left").collect()
        logger.info(f"{name}: {long.height} (sample, species) rows, {long['taxonomy'].n_unique()} species")
        tables.append(realised(long, name))
        if name == "realised":
            long_main = long
    niche = tables[0]
    for t in tables[1:]:
        niche = niche.join(t, on="taxonomy", how="left")

    # fundamental niche per species string
    fundamental = (species_map.join(ogt, on="acc", how="inner").group_by("taxonomy").agg(
        pl.len().alias("n_genomes"),
        pl.col("ogt_pred").mean(), pl.col("tmin_pred").mean(), pl.col("tmax_pred").mean(),
        pl.col("ogt_sd").mean().alias("ogt_sd"),
        pl.col("ogt_measured").mean(), pl.col("tmin_measured").mean(), pl.col("tmax_measured").mean(),
        pl.col("labelled").any().alias("labelled")))
    niche = niche.join(fundamental, on="taxonomy", how="inner")
    # measured value wins where we have one
    niche = niche.with_columns(
        pl.coalesce("ogt_measured", "ogt_pred").alias("ogt"), pl.coalesce("tmin_measured", "tmin_pred").alias("tmin"),
        pl.coalesce("tmax_measured", "tmax_pred").alias("tmax"))

    # fraction of a species' abundance found outside its genome-based [Tmin, Tmax] (beyond model error)
    def family_rmse(path):
        m = pl.read_csv(path)
        row = m.filter(pl.col("scheme") == "family")
        return float(row["rmse"][0]) if row.height else float(m["rmse"].max())

    tol_min, tol_max = family_rmse(snakemake.input["metrics_tmin"]), family_rmse(snakemake.input["metrics_tmax"])
    rmse = family_rmse(snakemake.input["metrics_ogt"])
    logger.info(f"family-CV RMSE: ogt {rmse:.2f}, tmin {tol_min:.2f}, tmax {tol_max:.2f} degC")
    bounds = niche.select("taxonomy", "tmin", "tmax")
    outside = (long_main.join(bounds, on="taxonomy", how="inner").group_by("taxonomy").agg(
        (pl.col("w") * (pl.col("temp") < pl.col("tmin") - tol_min)).sum().alias("_below"),
        (pl.col("w") * (pl.col("temp") > pl.col("tmax") + tol_max)).sum().alias("_above"),
        pl.col("w").sum().alias("_tot")).select(
        "taxonomy", (pl.col("_below") / pl.col("_tot")).alias("frac_below_tmin"),
        (pl.col("_above") / pl.col("_tot")).alias("frac_above_tmax")))
    niche = niche.join(outside, on="taxonomy", how="left")

    niche = niche.with_columns(
        (pl.col("realised_q50") - pl.col("ogt")).alias("delta_median_ogt"),
        (pl.col("realised_bp_balanced_mean") - pl.col("ogt")).alias("delta_bp_ogt"),
        (pl.col("realised_n_samples") >= MIN_SAMPLES).__and__(pl.col("realised_n_bioprojects") >= MIN_BP).alias("supported"),
        pl.col("taxonomy").str.split(";").list.get(1).str.replace("p__", "").alias("phylum"),
        pl.col("taxonomy").str.split(";").list.last().str.replace("s__", "").alias("species"))

    # calibration: species with a MEASURED optimum. The offset between where a species is found and its lab
    # optimum is estimated separately for each realised-niche estimate (primary taxonomic model, alternative
    # genome-feature model, study-balanced mean) so each is judged against its own baseline.
    cal = niche.filter(pl.col("supported") & pl.col("ogt_measured").is_not_null())
    logger.info(f"calibration species: {cal.height}")
    estimates = {"": "realised_q50", "_alt": "alt_q50", "_bp": "realised_bp_balanced_mean"}
    stats_ = {}
    for suffix, col in estimates.items():
        d = (cal[col] - cal["ogt"]).drop_nulls()
        med = float(d.median())
        mad = float((d - med).abs().median()) * 1.4826
        stats_[suffix] = (med, mad)
        logger.info(f"offset ({col} - measured OGT): median {med:.2f}, robust SD {mad:.2f}")
    niche = niche.with_columns(
        (pl.col("realised_q50") - pl.col("ogt")).alias("delta_median_ogt"),
        (pl.col("realised_bp_balanced_mean") - pl.col("ogt")).alias("delta_bp_ogt"))
    for suffix, col in estimates.items():
        med, mad = stats_[suffix]
        sd = pl.when(pl.col("ogt_measured").is_not_null()).then(pl.lit(mad)).otherwise((pl.lit(mad) ** 2 + pl.lit(rmse) ** 2).sqrt())
        niche = niche.with_columns(((pl.col(col) - pl.col("ogt") - med) / sd).alias(f"z_offset{suffix}"))
    med, mad = stats_[""]
    niche = niche.with_columns(
        pl.when(pl.col("ogt_measured").is_not_null()).then(pl.lit(mad)).otherwise((pl.lit(mad) ** 2 + pl.lit(rmse) ** 2).sqrt()).alias("delta_sd"))
    thr = float(CFG["z_threshold"])
    # robust disagreement: the primary AND the alternative sample model AND the study-balanced mean all deviate, in the same direction
    consistent = (pl.col("z_offset").sign() == pl.col("z_offset_alt").sign()) & (pl.col("z_offset").sign() == pl.col("z_offset_bp").sign())
    niche = niche.with_columns(
        (pl.col("supported") & (pl.col("z_offset").abs() > thr) & (pl.col("z_offset_alt").abs() > thr) & consistent).alias("disagrees"),
        (pl.col("supported") & (pl.col("z_offset").abs() > thr)).alias("disagrees_primary_only"),
        (pl.col("supported") & ((pl.col("frac_below_tmin") > 0.5) | (pl.col("frac_above_tmax") > 0.5))).alias("outside_range"),
        pl.lit(med).alias("calibration_median"), pl.lit(mad).alias("calibration_sd"))

    sup = niche.filter(pl.col("supported") & pl.col("alt_q50").is_not_null())
    if sup.height > 10:
        logger.info(f"primary (taxonomic) vs alternative (genome-feature) sample model, realised median: "
                    f"Pearson r = {sup.select(pl.corr('realised_q50', 'alt_q50')).item():.3f} over {sup.height} supported species")
    sub = sup.filter(pl.col("measured_q50").is_not_null())
    if sub.height > 10:
        logger.info(f"realised median from MEASURED-temperature samples only vs all samples: "
                    f"Pearson r = {sub.select(pl.corr('realised_q50', 'measured_q50')).item():.3f} over {sub.height} species")

    os.makedirs(os.path.dirname(snakemake.output["niche"]), exist_ok=True)
    niche.write_csv(snakemake.output["niche"])
    logger.info(f"{niche.height} species with both niches; supported {niche['supported'].sum()}; "
                f"disagree {niche['disagrees'].sum()}; outside range {niche['outside_range'].sum()}")


if __name__ == "__main__":
    main()
