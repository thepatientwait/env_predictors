#!/usr/bin/env python3
"""Species-level niche labels (pH, oxygen, temperature) from the SRA sample labels, by source. Standalone: no models, no workflow.

For every species (SingleM / Sandpiper species string) the samples it occurs in (relative abundance >= --min-relabund) give a distribution of the
environmental value, weighted by relative abundance: quantiles q05..q95, weighted mean, study-balanced mean (mean of per-bioproject weighted means),
breadth (q95 - q05), the number of samples and bioprojects, and `supported` (>= 20 samples from >= 3 bioprojects, the niche pipeline's rule) and
`supported_relaxed` (>= 10 from >= 2). The quantile definition is that of downstream_analysis/scripts/common/niche.py.

Sources (columns of the sample metadata):  measured = `label~<t>` (SRA metadata)   grid = `labelgrid~<t>` (WOA / GLODAP ocean, OpenLandMap pH land: modelled values)
Outputs in --out-dir: niche_<t>_<source>.csv, and comparison_<t>.csv / comparison.txt (measured against grid: per sample where both exist, per species
where both are supported).  Genome mapping: `n_genomes` and `genome` (first accession) from the GlobDB species map; no GTDB mapping yet.

    python tools/species_niche_labels.py --out-dir /tmp/niche_labels            (from env_predictors/, polars env, e.g. model_training/.pixi/envs/default)
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

QS = (0.05, 0.25, 0.5, 0.75, 0.95)
SOURCES = {"measured": "label~{t}", "grid": "labelgrid~{t}"}


def weighted_quantiles(values, weights, qs=QS):
    """Smallest value whose cumulative weight reaches q x total (same definition as common/niche.py)."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values, kind="stable")
    cw = np.cumsum(weights[order])
    idx = np.minimum(np.searchsorted(cw, np.asarray(qs) * cw[-1], side="left"), len(values) - 1)
    return values[order][idx]


def species_table(long, min_samples=20, min_bioprojects=3, relaxed=(10, 2)):
    """``long``: rows (species, value, weight, bioproject) -> one row per species."""
    bp = (long.group_by(["species", "bioproject"]).agg(((pl.col("value") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("m"))
          .group_by("species").agg(pl.col("m").mean().alias("balanced_mean")))
    agg = long.group_by("species").agg(pl.col("value"), pl.col("weight"), pl.len().alias("n_samples"), pl.col("bioproject").n_unique().alias("n_bioprojects"),
                                       ((pl.col("value") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("wmean"))
    rows = []
    for r in agg.iter_rows(named=True):
        q = weighted_quantiles(r["value"], r["weight"])
        rows.append({"species": r["species"], "n_samples": r["n_samples"], "n_bioprojects": r["n_bioprojects"], "wmean": r["wmean"],
                     **{f"q{int(x * 100):02d}": v for x, v in zip(QS, q)}, "breadth": q[-1] - q[0]})
    out = pl.DataFrame(rows).join(bp, on="species", how="left")
    return out.with_columns(((pl.col("n_samples") >= min_samples) & (pl.col("n_bioprojects") >= min_bioprojects)).alias("supported"),
                            ((pl.col("n_samples") >= relaxed[0]) & (pl.col("n_bioprojects") >= relaxed[1])).alias("supported_relaxed"))


def spearman(df, a, b):
    if df.height < 3:
        return float("nan")
    return df.select(pl.corr(pl.col(a).rank(), pl.col(b).rank())).item()


def compare(samples, tables, t):
    """Measured against grid: per sample (both present) and per species (both supported); returns lines of text and the species frame."""
    both = samples.filter(pl.col("measured").is_not_null() & pl.col("grid").is_not_null())
    lines = [f"{t}: samples with both a measured and a gridded value: {both.height}"]
    if both.height:
        d = (both["measured"] - both["grid"])
        lines.append(f"  per sample: Spearman {spearman(both, 'measured', 'grid'):.3f}, median (measured - grid) {d.median():.3f}, median |difference| {d.abs().median():.3f}")
    m, g = tables.get("measured"), tables.get("grid")
    sp = None
    if m is not None and g is not None:
        sp = (m.filter(pl.col("supported_relaxed")).select("species", pl.col("q50").alias("q50_measured"), pl.col("n_samples").alias("n_measured"))
              .join(g.filter(pl.col("supported_relaxed")).select("species", pl.col("q50").alias("q50_grid"), pl.col("n_samples").alias("n_grid")), on="species"))
        lines.append(f"  per species (supported_relaxed in both): {sp.height}; Spearman of q50 {spearman(sp, 'q50_measured', 'q50_grid'):.3f}; "
                     f"median |difference| {(sp['q50_measured'] - sp['q50_grid']).abs().median() if sp.height else float('nan'):.3f}")
    return lines, sp


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--targets", nargs="+", default=["ph", "oxy", "temp"])
    ap.add_argument("--metadata", default=str(root / "model_training/data/metadata/fully_wrangled_metadata.csv"))
    ap.add_argument("--abundance", default=str(root / "data_wrangling/data/filtered_relabund_spp.csv"))
    ap.add_argument("--species-map", default=str(root / "data_wrangling/data/globdb/globdb_species_map.csv"))
    ap.add_argument("--min-relabund", type=float, default=0.001)
    ap.add_argument("--min-samples", type=int, default=20)
    ap.add_argument("--min-bioprojects", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = pl.read_csv(args.metadata, infer_schema_length=0)
    genomes = (pl.scan_csv(args.species_map).group_by(pl.col("taxonomy").alias("species")).agg(pl.len().alias("n_genomes"), pl.col("acc").first().alias("genome")).collect())
    ab = pl.scan_csv(args.abundance).filter(pl.col("relabund") >= args.min_relabund).select(pl.col("sample"), pl.col("taxonomy").alias("species"), pl.col("relabund").alias("weight"))
    report = []
    for t in args.targets:
        cols = {s: c.format(t=t) for s, c in SOURCES.items()}
        samples = meta.select(pl.col("acc"), pl.col("bioproject"), *[pl.col(c).cast(pl.Float64, strict=False).alias(s) for s, c in cols.items()])
        tables = {}
        for s in SOURCES:
            labelled = samples.filter(pl.col(s).is_not_null()).select("acc", "bioproject", pl.col(s).alias("value"))
            long = ab.join(labelled.lazy(), left_on="sample", right_on="acc").collect()
            tab = species_table(long, args.min_samples, args.min_bioprojects).join(genomes, on="species", how="left").sort("n_samples", descending=True)
            tab.write_csv(out / f"niche_{t}_{s}.csv")
            tables[s] = tab
            report.append(f"{t} {s}: {labelled.height} labelled samples, {tab.height} species, supported {tab['supported'].sum()}, supported_relaxed {tab['supported_relaxed'].sum()}")
        lines, sp = compare(samples, tables, t)
        report += lines
        if sp is not None:
            sp.write_csv(out / f"comparison_{t}.csv")
    (out / "comparison.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
