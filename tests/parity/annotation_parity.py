"""Parity: long-format annotation aggregation (microbiome_ml.wrangle.annotations) vs the local sample_wise_features.py functions
(remove_uncommon_features_long -> pivot -> filter_species_wise_features -> get_sample_features) on slices of the REAL eggNOG / KEGG tables.

Reads only data/ inputs and the annotation tables (read-only), writes to a temp dir.

    PYTHONPATH=../microbiome-ml/src <env with scipy>/bin/python tests/parity/annotation_parity.py --rows 4000000
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from aggregation_parity import load_local  # noqa: E402

D = Path("/mnt/hpccs01/home/n9985158/phd/env_predictors/data_wrangling/data")
OG = Path("/mnt/hpccs01/home/n9985158/phd/globdb_og_annotations")
TABLES = {
    "kegg": (OG / "kegg/glob_db_keggs.csv", "KEGG"),
    "eggnog": (OG / "eggnog/glob_db_eggnogs.csv", "eggNOG_OGs"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4_000_000)
    ap.add_argument("--samples", type=int, default=150)
    ap.add_argument("--which", default="kegg,eggnog")
    args = ap.parse_args()

    from microbiome_ml.wrangle.annotations import aggregate_annotations, scan_annotation_matrix

    mod = load_local()
    tmp = Path(tempfile.mkdtemp(prefix="annot_parity_"))
    amap = pl.read_csv(D / "globdb/globdb_species_map.csv")
    ok_all = True
    for name in args.which.split(","):
        path, feat = TABLES[name]
        long = pl.scan_csv(path).head(args.rows).collect()
        # a table cut mid-genome would bias the comparison: drop the last genome
        last = long["acc"][-1]
        long = long.filter(pl.col("acc") != last)
        long_path = tmp / f"{name}.csv"
        long.write_csv(long_path)
        genomes = set(long["acc"].unique())
        taxa = amap.filter(pl.col("acc").is_in(genomes))
        rel = (
            pl.scan_csv(D / "filtered_relabund_spp.csv")
            .join(taxa.lazy().select("taxonomy"), on="taxonomy", how="semi")
            .collect()
        )
        counts = rel.group_by("sample").len().filter(pl.col("len") >= 4).sort("sample")
        keep = counts.head(args.samples)["sample"].to_list()
        rel = rel.filter(pl.col("sample").is_in(keep))
        print(f"\n== {name}: {long.height} rows, {len(genomes)} genomes, {long[feat].n_unique()} features; {len(keep)} samples, {rel.height} species rows", flush=True)

        # local dense pipeline
        feats_long = pl.scan_csv(long_path)
        local_long = mod.remove_uncommon_features_long(feats_long, uncommon_feature_cutoff=0.05, feature_col=feat).collect().lazy()
        filtered = mod.filter_species_wise_features(local_long, rel.lazy(), amap.lazy()).collect().lazy()

        ann = scan_annotation_matrix(long_path, feat, taxonomy_map=amap, min_prevalence=0.05)
        for method, weight in [("arithmetic_mean", "none"), ("arithmetic_mean", "abundance"), ("arithmetic_mean", "sqrt_abundance"),
                               ("geometric_mean", "abundance"), ("harmonic_mean", "sqrt_abundance"), ("median", "none"), ("max_abundance", "none"), ("min_abundance", "none")]:
            loc = mod.get_sample_features(filtered, rel.lazy(), method=mod.AggregationMethod(method), weighting=mod.WeightingStrategy(weight)).collect().sort("acc")
            new = aggregate_annotations(ann, rel.lazy(), method=method, weighting=weight, chunk_samples=50).sort("acc")
            if method in ("max_abundance", "min_abundance"):
                tied = (rel.join(taxa, on="taxonomy").group_by("sample")
                        .agg((pl.col("relabund") == (pl.col("relabund").max() if method == "max_abundance" else pl.col("relabund").min())).sum().alias("n"))
                        .filter(pl.col("n") > 1)["sample"].to_list())
                loc, new = loc.filter(~pl.col("acc").is_in(tied)), new.filter(~pl.col("acc").is_in(tied))
                note = f" ({len(tied)} tied samples excluded)"
            else:
                note = ""
            same_s = loc["acc"].to_list() == new["acc"].to_list()
            same_c = sorted(loc.columns) == sorted(new.columns)
            cols = [c for c in loc.columns if c != "acc"]
            a, b = loc.select(cols).to_numpy().astype(float), new.select(cols).to_numpy().astype(float)
            diff = np.abs(a - b)
            rel_d = (diff / np.maximum(np.abs(a), 1e-12))[np.abs(a) > 1e-12].max() if (np.abs(a) > 1e-12).any() else 0
            good = same_s and same_c and rel_d < 1e-6
            ok_all &= good
            print(f"  {method:16s} {weight:15s} samples equal {same_s}, columns equal {same_c} ({len(cols)}), cells {a.size}, max|diff| {diff.max():.2g}, max rel {rel_d:.2g}{note}  {'OK' if good else 'DIFF'}", flush=True)
    print("\nANNOTATION PARITY:", "OK" if ok_all else "DIFFERENCES")
    return ok_all


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
