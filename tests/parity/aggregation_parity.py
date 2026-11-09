"""Parity check: data_wrangling/scripts/sample_wise_features.py vs microbiome_ml.

Loads the real local script with a stubbed ``snakemake`` object (so its own
functions are what is tested), runs both implementations on

  * a slice of data/filtered_relabund_spp.csv (real profiles), and
  * a synthetic species x feature table over the genomes of
    data/globdb/globdb_species_map.csv that occur in the slice,

and prints, per method x weighting, the number of cells compared and the
largest absolute difference. Nothing here writes outside --out (default: a
temp dir) and nothing reads ``outputs/``: it only reads the two ``data/``
inputs, which the feature workflow never rewrites.

Usage (any env that has polars; point PYTHONPATH at the module's src):

    PYTHONPATH=../microbiome-ml/src python tests/parity/aggregation_parity.py \
        --data /path/to/env_predictors/data_wrangling/data --rows 600000
"""

import argparse
import importlib.util
import logging
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import polars as pl

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[2] / "data_wrangling" / "scripts"


class _Params(dict):
    pass


def load_local():
    """Import sample_wise_features.py without running its main()."""
    sm = types.SimpleNamespace(
        input=_Params(relabund="x", tax_acc_map="x", species_wise_features="x"),
        params=_Params(
            aggregation_method=["arithmetic_mean"],
            weighting_strategy=["none"],
            uncommon_feature_cutoff=0.05,
            feature_col=None,
        ),
        output=_Params(output="x"),
    )
    lc = types.ModuleType("log_config")
    lc.configure_logger = lambda name=None: logging.getLogger(name or "x")
    sys.modules["log_config"] = lc
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "local_swf", SCRIPTS / "sample_wise_features.py"
    )
    mod = importlib.util.module_from_spec(spec)
    mod.snakemake = sm
    mod.__dict__["snakemake"] = sm
    spec.loader.exec_module(mod)
    return mod


def build_inputs(data_dir: Path, rows: int, n_features: int, seed: int):
    rel = pl.scan_csv(data_dir / "filtered_relabund_spp.csv").head(rows).collect()
    last = rel["sample"][-1]
    rel = rel.filter(pl.col("sample") != last)  # last sample may be cut off
    amap = pl.read_csv(data_dir / "globdb" / "globdb_species_map.csv")
    present = amap.join(
        rel.select("taxonomy").unique(), on="taxonomy", how="semi"
    )
    rng = np.random.default_rng(seed)
    n = present.height
    feats = {
        f"f{j}": np.where(
            rng.random(n) < 0.3, 0.0, rng.gamma(2.0, 2.0, n)
        )
        for j in range(n_features)
    }
    # also a genome that is not in the profiles, to exercise the filter
    species = pl.DataFrame({"acc": present["acc"], **feats})
    extra = pl.DataFrame(
        {"acc": ["NOT_IN_PROFILES"], **{k: [1.0] for k in feats}}
    )
    species = pl.concat([species, extra])
    return rel, amap, species


def run_local(mod, rel, amap, species, method, weighting):
    m = mod.AggregationMethod(method)
    w = mod.WeightingStrategy(weighting)
    filtered = mod.filter_species_wise_features(
        species.lazy(), rel.lazy(), amap.lazy()
    ).collect()
    return mod.get_sample_features(
        filtered.lazy(), rel.lazy(), method=m, weighting=w
    ).collect()


def run_module(rel, amap, species, method, weighting, tmp, chunk=None):
    from microbiome_ml.core.config import (
        AggregationConfig,
        AggregationMethod,
        WeightingStrategy,
    )
    from microbiome_ml.wrangle.aggregation import FeatureAggregator
    from microbiome_ml.wrangle.species_table import LazySpeciesFeatureSet

    path = tmp / "species.parquet"
    species.write_parquet(path)
    lazy = LazySpeciesFeatureSet.scan(
        path, "t", key_col="acc", taxonomy_map=amap
    )
    cfg = AggregationConfig(
        method=AggregationMethod(method),
        weighting=WeightingStrategy(weighting),
        uncommon_feature_cutoff=1,
        chunk_columns=chunk,
    )
    return (
        FeatureAggregator()
        .get_sample_features(
            lazy, rel.lazy().select("sample", "taxonomy", "relabund"), cfg
        )
        .collect()
    )


def compare(a: pl.DataFrame, b: pl.DataFrame):
    a = a.sort("acc")
    b = b.sort("acc")
    if a["acc"].to_list() != b["acc"].to_list():
        return None, f"sample sets differ ({a.height} vs {b.height})"
    cols = [c for c in a.columns if c != "acc" and c in b.columns]
    x = a.select(cols).to_numpy().astype(float)
    y = b.select(cols).to_numpy().astype(float)
    both_nan = np.isnan(x) & np.isnan(y)
    diff = np.where(both_nan, 0.0, np.abs(x - y))
    nan_mismatch = int((np.isnan(x) ^ np.isnan(y)).sum())
    return (x.size, float(np.nanmax(diff)), nan_mismatch), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--rows", type=int, default=600_000)
    ap.add_argument("--features", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="agg_parity_"))
    mod = load_local()
    rel, amap, species = build_inputs(
        args.data, args.rows, args.features, args.seed
    )
    print(
        f"slice: {rel['sample'].n_unique()} samples, {rel.height} rows, "
        f"{species.height - 1} genomes with features, "
        f"{args.features} features"
    )
    print(
        f"{'method':18s} {'weighting':15s} {'cells':>8s} {'max|diff|':>11s} "
        f"{'nan mismatch':>13s}  note"
    )
    methods = [
        "arithmetic_mean",
        "geometric_mean",
        "harmonic_mean",
        "median",
        "max_abundance",
        "min_abundance",
    ]
    for method in methods:
        for weighting in ("none", "abundance", "sqrt_abundance"):
            if method in ("median", "max_abundance", "min_abundance") and (
                weighting != "none"
            ):
                continue
            loc = run_local(mod, rel, amap, species, method, weighting)
            new = run_module(rel, amap, species, method, weighting, tmp)
            chunked = run_module(
                rel, amap, species, method, weighting, tmp, chunk=5
            )
            r2, e2 = compare(new, chunked)
            note_ties = ""
            if method in ("max_abundance", "min_abundance"):
                # Ties for the extreme abundance are broken by row order in
                # the local script (first()); the module averages them. Compare
                # only samples whose extreme is unique.
                joined = rel.join(
                    species.select("acc").join(amap, on="acc"),
                    on="taxonomy",
                    how="inner",
                )
                ext = "max" if method == "max_abundance" else "min"
                tied = (
                    joined.group_by("sample")
                    .agg(
                        (
                            pl.col("relabund")
                            == getattr(pl.col("relabund"), ext)()
                        )
                        .sum()
                        .alias("n_ext")
                    )
                    .filter(pl.col("n_ext") > 1)["sample"]
                )
                note_ties = f"{tied.len()} of {rel['sample'].n_unique()} samples tied (excluded)"
                loc = loc.filter(~pl.col("acc").is_in(tied.implode()))
                new = new.filter(~pl.col("acc").is_in(tied.implode()))
            res, err = compare(loc, new)
            if err:
                print(f"{method:18s} {weighting:15s} {err}")
                continue
            cells, mx, nanm = res
            note = note_ties + ("" if (e2 is None and r2[1] <= 1e-9) else " CHUNK DIFFERS")
            print(
                f"{method:18s} {weighting:15s} {cells:8d} {mx:11.3g} "
                f"{nanm:13d}  {note}"
            )


if __name__ == "__main__":
    main()
