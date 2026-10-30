"""Confidence intervals of the realised-niche quantiles.

Two sources of uncertainty are propagated by a Monte-Carlo bootstrap, species by species:
  * which studies a species was found in: bioprojects are resampled with replacement (cluster bootstrap), so one study cannot
    dominate and the interval reflects how much the niche depends on the particular studies;
  * how well each sample's value is known: a predicted sample value is perturbed by a residual drawn from the leave-one-bioproject-out
    errors of the sample model in the same bin of the predicted value (measured labels are not perturbed).
Each replicate yields q05 ... q95, the study-balanced mean and the breadth q95 - q05. For every statistic the output has the bootstrap mean,
standard error and the 2.5 / 97.5 % percentiles (`<stat>_boot_mean|_se|_lo|_hi`).

Variants (niche.uncertainty.variants: 'headline' / 'alternative' or explicit names) are processed for the species that are supported
under that variant. Output: one row per (variant, species).
"""
import multiprocessing as mp
import os

import numpy as np
import polars as pl

from common import niche as N
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

CFG = snakemake.params["cfg"]
UNC = CFG["uncertainty"]
THREADS = int(snakemake.threads)
MIN_SAMPLES, MIN_BP = int(CFG["min_samples"]), int(CFG["min_bioprojects"])
STATS = [N.qname(q) for q in N.QS] + ["bpmean", "breadth"]
_G = {}


def species_task(span):
    """Bootstrap the species in [lo, hi) of the shared sorted arrays; returns {species index: (n_boot, 7) replicate matrix}."""
    lo, hi, seed = span
    rng = np.random.default_rng(seed)
    out = []
    starts, temp, w, bpg, nb = _G["starts"], _G["temp"], _G["w"], _G["bp"], _G["noise_bin"]
    for i in range(lo, hi):
        a, b = starts[i], starts[i + 1]
        _, bp = np.unique(bpg[a:b], return_inverse=True)
        rep = N.bootstrap_species(temp[a:b], w[a:b], bp, nb[a:b], _G["grid"], int(UNC["n_boot"]), rng)
        out.append(np.column_stack([rep, rep[:, 4] - rep[:, 0]]))
    return out


def summarise(rep):
    """(n_stats * 4,) bootstrap mean, se, 2.5 %, 97.5 % of every statistic."""
    lo, hi = np.percentile(rep, [2.5, 97.5], axis=0)
    return np.column_stack([rep.mean(axis=0), rep.std(axis=0, ddof=1), lo, hi]).ravel()


def run_variant(name, samples, rel, lobo, seed):
    model, filt = N.parse_variant(name)
    v = N.variant_frame(samples, model, filt, list(CFG["strict_classes"]))
    long = rel.join(v, on="sample", how="inner").with_columns((pl.col("w") * pl.col("wmult")).alias("w"))
    cnt = long.group_by("taxonomy").agg(pl.len().alias("n"), pl.col("bioproject").n_unique().alias("k"))
    sup = cnt.filter((pl.col("n") >= MIN_SAMPLES) & (pl.col("k") >= MIN_BP))
    long = long.join(sup.select("taxonomy"), on="taxonomy", how="inner").sort("taxonomy")
    logger.info(f"{name}: {sup.height} supported species, {long.height} rows")
    lobo = pl.read_csv(lobo).drop_nulls(["real", "pred"])
    edges, grid = N.residual_grid(lobo["pred"].to_numpy(), lobo["real"].to_numpy(), int(UNC["residual_bins"]))
    logger.info(f"{name}: residual grid from {lobo.height} leave-one-bioproject-out predictions "
                f"(IQR of the residual by predicted-value bin: {np.round(grid[:, 150] - grid[:, 50], 2).tolist()})")
    temp = long["temp"].to_numpy().astype(float)
    real = long["real"].to_numpy().astype(bool)
    g = long.select(pl.col("taxonomy").rle_id().alias("g"))["g"].to_numpy()
    starts = np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)]
    names = long["taxonomy"].gather(starts[:-1].tolist()).to_list()
    _G.update(starts=starts, temp=temp, w=long["w"].to_numpy().astype(float),
              bp=long["bioproject"].rank("dense").to_numpy().astype(np.int64),
              noise_bin=np.where(real, -1, N.bin_index(temp, edges)), grid=grid)
    n_sp = len(names)
    n_chunks = max(THREADS * 8, 1)
    bounds = np.linspace(0, n_sp, n_chunks + 1).astype(int)
    seeds = np.random.SeedSequence(seed).spawn(n_chunks)
    spans = [(int(bounds[i]), int(bounds[i + 1]), seeds[i]) for i in range(n_chunks) if bounds[i + 1] > bounds[i]]
    with mp.get_context("fork").Pool(THREADS) as pool:
        parts = pool.map(species_task, spans)
    rows = np.vstack([summarise(r) for chunk in parts for r in chunk])
    cols = [f"{s}_{k}" for s in STATS for k in ("boot_mean", "boot_se", "boot_lo", "boot_hi")]
    out = pl.DataFrame({"taxonomy": names, "variant": name}).hstack(pl.DataFrame(rows, schema=cols))
    return out


def main():
    samples = pl.read_csv(snakemake.input["samples"], infer_schema_length=10000)
    rel = (pl.scan_csv(snakemake.input["relabund"]).filter(pl.col("relabund") >= float(CFG["min_relabund"]))
           .select("sample", pl.col("relabund").alias("w"), "taxonomy").collect())
    want = []
    for v in UNC["variants"]:
        want.append({"headline": CFG["headline"], "alternative": CFG["alternative"]}.get(v, v))
    want = list(dict.fromkeys(want))
    parts = []
    for i, name in enumerate(want):
        lobo = snakemake.input["lobo_best" if N.parse_variant(name)[0] == "best" else "lobo_alt"]
        parts.append(run_variant(name, samples, rel, lobo, int(UNC["seed"]) + i))
    out = pl.concat(parts)
    os.makedirs(os.path.dirname(snakemake.output["intervals"]), exist_ok=True)
    out.write_csv(snakemake.output["intervals"])
    for name in want:
        d = out.filter(pl.col("variant") == name)
        logger.info(f"{name}: median SE of q50 {d['q50_boot_se'].median():.2f}, of q05 {d['q05_boot_se'].median():.2f}, "
                    f"of q95 {d['q95_boot_se'].median():.2f}; median 95% CI width of q50 {(d['q50_boot_hi'] - d['q50_boot_lo']).median():.2f}")


main()
