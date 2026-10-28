"""What do the species that disagree with their genome-based niche have in common?

Enrichment (Fisher's exact test, Benjamini-Hochberg over all tests) of the species called *colder* / *warmer* than expected among
  * taxa (phylum, class) and
  * habitats: the dominant organism (metagenome type), domain (marine / terrestrial) and biome of the samples a species occurs in
    (abundance-weighted, from the headline variant),
against all supported species. Groups with fewer than `enrichment.min_group` supported species are not tested.

Genome traits (GenomeSPOT table, mean over the species' genomes): rank correlation with the standardised offset z, over all supported species
and over the species with a MEASURED optimum only (whose z does not depend on a trait-derived optimum prediction), and the AUC of each trait for
telling colder-than-expected (and warmer-than-expected) species from the rest.

Outputs: enrichment.csv, trait_associations.csv.
"""
import os

import numpy as np
import polars as pl
from scipy import stats

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
EN = CFG["enrichment"]
MIN_GROUP = int(EN["min_group"])


def enrichment(calls):
    rows = []
    n_total = calls.height
    for level in ("phylum", "class", "dominant_organism", "dominant_domain", "dominant_biome"):
        g = calls.filter(pl.col(level).is_not_null()).group_by(level).agg(pl.len().alias("n_group"),
                                                                           (pl.col("direction") == "colder").sum().alias("hit_colder"),
                                                                           (pl.col("direction") == "warmer").sum().alias("hit_warmer"),
                                                                           pl.col("z_offset").median().alias("median_z"))
        tot = {"colder": int((calls["direction"] == "colder").sum()), "warmer": int((calls["direction"] == "warmer").sum())}
        for r in g.filter(pl.col("n_group") >= MIN_GROUP).iter_rows(named=True):
            for d in ("colder", "warmer"):
                a, n_g = r[f"hit_{d}"], r["n_group"]
                b, c = n_g - a, tot[d] - a
                dd = n_total - n_g - c
                odds, p = stats.fisher_exact([[a, b], [c, dd]])
                rows.append({"level": level, "group": r[level], "direction": d, "n_group": n_g, "n_hit": a, "share_in_group": a / n_g,
                             "share_elsewhere": c / max(n_total - n_g, 1), "odds_ratio": odds, "p": p, "median_z": r["median_z"]})
    out = pl.DataFrame(rows)
    return out.with_columns(pl.Series("q", N.bh_fdr(out["p"].to_numpy()))).sort("q")


def traits(calls):
    cols = list(EN["traits"])
    acc = pl.read_csv(snakemake.input["species_map"])
    feat = (pl.scan_csv(snakemake.input["traits"], infer_schema_length=10000).select(["acc"] + cols)
            .with_columns(pl.exclude("acc").cast(pl.Float64, strict=False)).collect())
    t = acc.join(feat, on="acc", how="inner").group_by("taxonomy").agg([pl.col(c).mean() for c in cols])
    d = calls.select("taxonomy", "z_offset", "direction", "ogt_is_measured").join(t, on="taxonomy", how="inner")
    rows = []
    for c in cols:
        for label, sub in (("all species", d), ("measured optimum", d.filter(pl.col("ogt_is_measured")))):
            x, z = sub[c].to_numpy(), sub["z_offset"].to_numpy()
            ok = np.isfinite(x) & np.isfinite(z)
            if ok.sum() < 20:
                continue
            rho, p = stats.spearmanr(x[ok], z[ok])
            row = {"trait": c, "subset": label, "n": int(ok.sum()), "rho_z": float(rho), "p": float(p)}
            for dname in ("colder", "warmer"):
                hit = (sub["direction"] == dname).to_numpy()[ok]
                if hit.sum() >= 5 and (~hit).sum() >= 5:
                    u = stats.mannwhitneyu(x[ok][hit], x[ok][~hit]).statistic
                    row[f"auc_{dname}"] = float(u / (hit.sum() * (~hit).sum()))
                    row[f"n_{dname}"] = int(hit.sum())
            rows.append(row)
    out = pl.DataFrame(rows, infer_schema_length=None)
    return out.with_columns(pl.Series("q", N.bh_fdr(out["p"].to_numpy())))


def main():
    calls = pl.read_csv(snakemake.input["calls"], infer_schema_length=10000).with_columns(pl.col("direction").fill_null(""))
    enr = enrichment(calls)
    os.makedirs(os.path.dirname(snakemake.output["enrichment"]), exist_ok=True)
    enr.write_csv(snakemake.output["enrichment"])
    sig = enr.filter(pl.col("q") < 0.05)
    logger.info(f"{enr.height} enrichment tests, {sig.height} with q < 0.05: "
                + "; ".join(f"{r['level']}={r['group']} ({r['direction']}, OR {r['odds_ratio']:.1f})" for r in sig.head(8).iter_rows(named=True)))
    tr = traits(calls)
    tr.write_csv(snakemake.output["traits"])
    logger.info(f"trait associations: {tr.filter(pl.col('q') < 0.05).height} of {tr.height} with q < 0.05")


main()
