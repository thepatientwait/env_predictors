"""Leave-one-species-out check of the realised niche (circularity of sample temperature predictions).

The taxonomic temperature model (the top rank_relabund model; its rank is `params.rank`, genus by default) takes relative
abundances of taxa as features, so a species contributes to the prediction of the very samples used to describe its niche.
Only species whose taxon at that rank is among the model's *selected* features can do so. For those species we remove the
species from every sample it occurs in (taxon feature -= species relative abundance), re-predict with the same fitted model, and report
how much the species' realised temperature niche moves. A small shift means the niche is not an artefact of
the species predicting its own samples.

To bound the cost, at most `max_samples` samples per species (those where it is most abundant) are re-predicted.
"""
import os
import pickle
import warnings

import numpy as np
import polars as pl

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
RANK_LETTER = {"phylum": "p", "class": "c", "order": "o", "family": "f", "genus": "g"}
RANK = RANK_LETTER[snakemake.params["rank"]]
THREADS = int(snakemake.threads)


def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pickle.load(open(snakemake.input["model"], "rb"))
    if hasattr(model, "set_params") and "n_jobs" in model.get_params():
        model.set_params(n_jobs=THREADS)
    features = [c for c in pl.read_csv(snakemake.input["train"], n_rows=0).columns if c not in ("acc", "target")]
    genus_index = {g: i for i, g in enumerate(features)}

    rel = (pl.scan_csv(snakemake.input["relabund"]).filter(pl.col("relabund") >= float(CFG["min_relabund"]))
           .with_columns(pl.col("taxonomy").str.extract(rf"^(.*?(?:^|;){RANK}__[^;]*)", 1).alias("genus"))   # taxon of the model's rank
           .filter(pl.col("genus").is_in(features)).collect())
    counts = rel.group_by("taxonomy").len().filter(pl.col("len") >= int(CFG["min_samples"]))
    rel = rel.join(counts.select("taxonomy"), on="taxonomy", how="semi")
    logger.info(f"{counts.height} species in {rel['genus'].n_unique()} selected genera; {rel.height} (sample, species) pairs")
    cap = int(CFG["loso_max_samples"])
    rel = (rel.sort("relabund", descending=True).group_by("taxonomy", maintain_order=True).head(cap))

    samples = rel["sample"].unique().to_list()
    X = (pl.scan_csv(snakemake.input["genus_features"], infer_schema=False).select(["acc"] + features)
         .filter(pl.col("acc").is_in(samples)).with_columns(pl.exclude("acc").cast(pl.Float32, strict=False))
         .with_columns(pl.exclude("acc").fill_null(0.0)).collect(engine="streaming"))
    row_of = {a: i for i, a in enumerate(X["acc"])}
    Xm = X.select(features).to_numpy()

    pairs = rel.filter(pl.col("sample").is_in(list(row_of)))
    rows = np.array([row_of[s] for s in pairs["sample"]])
    cols = np.array([genus_index[g] for g in pairs["genus"]])
    w = pairs["relabund"].to_numpy().astype(np.float32)

    p_orig_by_sample = model.predict(Xm)
    p_orig = p_orig_by_sample[rows]
    p_loso = np.empty(len(rows))
    chunk = 100_000
    for start in range(0, len(rows), chunk):
        sl = slice(start, start + chunk)
        Xc = Xm[rows[sl]].copy()
        idx = np.arange(Xc.shape[0])
        Xc[idx, cols[sl]] = np.maximum(Xc[idx, cols[sl]] - w[sl], 0.0)
        p_loso[sl] = model.predict(Xc)
        logger.info(f"re-predicted {min(start + chunk, len(rows))}/{len(rows)}")

    out = pairs.select("taxonomy", "sample", "relabund").with_columns(
        pl.Series("pred_orig", p_orig), pl.Series("pred_loso", p_loso)).with_columns(
        (pl.col("pred_loso") - pl.col("pred_orig")).alias("delta"))
    summary = []
    for (tax,), g in out.group_by("taxonomy"):
        wts, a, b = g["relabund"].to_numpy(), g["pred_orig"].to_numpy(), g["pred_loso"].to_numpy()
        summary.append({"taxonomy": tax, "n_pairs": g.height,
                        "mean_delta": float(np.average(b - a, weights=wts)),
                        "mean_abs_delta": float(np.average(np.abs(b - a), weights=wts)),
                        "median_orig": weighted_median(a, wts), "median_loso": weighted_median(b, wts)})
    summary = pl.DataFrame(summary).with_columns((pl.col("median_loso") - pl.col("median_orig")).alias("median_shift"))
    os.makedirs(os.path.dirname(snakemake.output["loso"]), exist_ok=True)
    summary.write_csv(snakemake.output["loso"])
    logger.info(f"{summary.height} species; median |shift| {summary['median_shift'].abs().median():.3f} degC, "
                f"90th pct {summary['median_shift'].abs().quantile(0.9):.3f}, max {summary['median_shift'].abs().max():.3f}")


if __name__ == "__main__":
    main()
