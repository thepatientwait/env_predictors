"""Realised niche of every species (per variable), and for temperature its genome-based fundamental niche.

Realised niche: for each species (SingleM/Sandpiper species string) the abundance-weighted distribution (q05 ... q95, mean,
study-balanced mean) of the value of the samples it occurs in. Which samples and which sample model are used is a *variant*
(`<best|tax>_<none|artefact|strict|soft>`, see niche_samples.py / common/niche.py); all variants of `niche.variants` are written
to variants.csv (long format), the headline variant feeds the main columns `realised_*`, the alternative `alt_*`, and
`measured_*` uses measured labels only.

Fundamental niche (variables with `fundamental: true`): Tmin / Topt / Tmax predicted from the genome (model_training OGT models),
averaged over the GlobDB genomes that carry the species string; measured values win where they exist. The calibrated comparison of
the two niches is done in niche_calibration.py.

Also written per species: the dominant habitat (organism / domain / biome with the largest abundance-weighted share) used by the
enrichment analysis, and the share of the abundance found outside the genome-based [Tmin, Tmax] (beyond model error).
"""
import os

import polars as pl

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
FUND = bool(snakemake.params["fundamental"])
MIN_SAMPLES, MIN_BP = int(CFG["min_samples"]), int(CFG["min_bioprojects"])
HEADLINE, ALT = CFG["headline"], CFG["alternative"]
STRICT = list(CFG["strict_classes"])


def dominant(long, col, name):
    """Category of `col` with the largest abundance-weighted share per species, and that share."""
    g = (long.drop_nulls(col).group_by("taxonomy", col).agg(pl.col("w").sum().alias("_w"))
         .sort("taxonomy", "_w", descending=[False, True]))
    tot = g.group_by("taxonomy").agg(pl.col("_w").sum().alias("_tot"))
    top = g.group_by("taxonomy", maintain_order=True).first().join(tot, on="taxonomy")
    return top.select("taxonomy", pl.col(col).alias(f"dominant_{name}"), (pl.col("_w") / pl.col("_tot")).alias(f"dominant_{name}_share"))


def main():
    samples = pl.read_csv(snakemake.input["samples"], infer_schema_length=10000)
    rel = (pl.scan_csv(snakemake.input["relabund"]).filter(pl.col("relabund") >= float(CFG["min_relabund"]))
           .select("sample", pl.col("relabund").alias("w"), "taxonomy").collect())
    logger.info(f"{rel.height} (sample, species) rows; {rel['taxonomy'].n_unique()} species; {samples.height} samples")

    names = list(dict.fromkeys(list(CFG["variants"]) + [HEADLINE, ALT]))
    plain, variant_rows = {}, []
    for name in names + ["measured"]:
        model, filt = N.parse_variant(name)
        v = N.variant_frame(samples, model, filt, STRICT)
        long = rel.join(v, on="sample", how="inner").with_columns((pl.col("w") * pl.col("wmult")).alias("w"))
        if name == HEADLINE:
            long_main = long
        tab = N.species_summary(long.select("taxonomy", "w", "temp", "bioproject"), "", extra=False)
        sup = (pl.col("n_samples") >= MIN_SAMPLES) & (pl.col("n_bioprojects") >= MIN_BP)
        logger.info(f"{name}: {v.height} samples, {long.height} rows, {tab.height} species, {tab.filter(sup).height} supported")
        variant_rows.append(tab.with_columns(pl.lit(name).alias("variant"), sup.alias("supported")))
        plain[name] = tab
        del long

    var = pl.concat(variant_rows, how="vertical_relaxed")
    keep = var.filter(pl.col("supported")).select("taxonomy").unique()
    os.makedirs(os.path.dirname(snakemake.output["variants"]), exist_ok=True)
    var.join(keep, on="taxonomy", how="inner").write_csv(snakemake.output["variants"])

    def prefixed(tab, prefix):
        return tab.rename({c: f"{prefix}_{c}" for c in tab.columns if c != "taxonomy"})

    # the headline gets the full summary (SD, largest sample share); alternative / measured the common columns
    niche = N.species_summary(long_main.select("taxonomy", "w", "temp", "bioproject"), "realised", extra=True)
    niche = niche.join(prefixed(plain["measured"], "measured"), on="taxonomy", how="left")
    niche = niche.join(prefixed(plain[ALT], "alt"), on="taxonomy", how="left")

    # dominant habitat of the headline variant (abundance-weighted)
    habitat = long_main.join(samples.select("sample", "organism", "domain", "biome"), on="sample", how="left")
    for col in ("organism", "domain", "biome"):
        niche = niche.join(dominant(habitat.filter(pl.col(col) != ""), col, col), on="taxonomy", how="left")

    if FUND:
        niche = add_fundamental(niche, long_main)
    niche = niche.with_columns(
        ((pl.col("realised_n_samples") >= MIN_SAMPLES) & (pl.col("realised_n_bioprojects") >= MIN_BP)).alias("supported"),
        pl.col("taxonomy").str.extract(r"p__([^;]*)").alias("phylum"), pl.col("taxonomy").str.extract(r"c__([^;]*)").alias("class"),
        pl.col("taxonomy").str.extract(r"f__([^;]*)").alias("family"), pl.col("taxonomy").str.extract(r"s__([^;]*)$").alias("species"),
        (pl.col("realised_q95") - pl.col("realised_q05")).alias("realised_breadth"))
    niche.write_csv(snakemake.output["niche"])
    logger.info(f"{niche.height} species; supported {int(niche['supported'].sum())}"
                + (f"; with genome-based niche {niche.drop_nulls('ogt').height}" if FUND else ""))


def add_fundamental(niche, long_main):
    species_map = pl.read_csv(snakemake.input["species_map"])
    ogt = pl.read_csv(snakemake.input["ogt"], infer_schema_length=None)
    fundamental = (species_map.join(ogt, on="acc", how="inner").group_by("taxonomy").agg(
        pl.len().alias("n_genomes"),
        pl.col("ogt_pred").mean(), pl.col("tmin_pred").mean(), pl.col("tmax_pred").mean(), pl.col("ogt_sd").mean().alias("ogt_sd"),
        pl.col("ogt_measured").mean(), pl.col("tmin_measured").mean(), pl.col("tmax_measured").mean(),
        pl.col("labelled").any().alias("labelled")))
    niche = niche.join(fundamental, on="taxonomy", how="inner")
    niche = niche.with_columns(                                      # a measured value wins over the prediction
        pl.coalesce("ogt_measured", "ogt_pred").alias("ogt"), pl.coalesce("tmin_measured", "tmin_pred").alias("tmin"),
        pl.coalesce("tmax_measured", "tmax_pred").alias("tmax"))
    niche = niche.with_columns((pl.col("tmax") - pl.col("tmin")).alias("fund_breadth"))

    def family_rmse(path):
        m = pl.read_csv(path)
        row = m.filter(pl.col("scheme") == "family")
        return float(row["rmse"][0]) if row.height else float(m["rmse"].max())

    tol_min, tol_max = family_rmse(snakemake.input["metrics_tmin"]), family_rmse(snakemake.input["metrics_tmax"])
    rmse = family_rmse(snakemake.input["metrics_ogt"])
    logger.info(f"family-CV RMSE: ogt {rmse:.2f}, tmin {tol_min:.2f}, tmax {tol_max:.2f}")
    bounds = niche.select("taxonomy", "tmin", "tmax")
    outside = (long_main.join(bounds, on="taxonomy", how="inner").group_by("taxonomy").agg(
        (pl.col("w") * (pl.col("temp") < pl.col("tmin") - tol_min)).sum().alias("_below"),
        (pl.col("w") * (pl.col("temp") > pl.col("tmax") + tol_max)).sum().alias("_above"),
        pl.col("w").sum().alias("_tot")).select(
        "taxonomy", (pl.col("_below") / pl.col("_tot")).alias("frac_below_tmin"), (pl.col("_above") / pl.col("_tot")).alias("frac_above_tmax")))
    return niche.join(outside, on="taxonomy", how="left").with_columns(
        pl.lit(rmse).alias("ogt_family_rmse"), pl.lit(tol_min).alias("tmin_family_rmse"), pl.lit(tol_max).alias("tmax_family_rmse"))


main()
