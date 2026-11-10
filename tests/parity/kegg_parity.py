"""Parity: steps.kegg_completeness_features vs the local data_wrangling/scripts/kegg.py (get_sample_kegg_features) on a slice of the real
KEGG ortholog table with the real module / pathway link files and GlobDB taxonomy. Temp outputs only.

    PYTHONPATH=../microbiome-ml/src <env with scipy>/bin/python tests/parity/kegg_parity.py --rows 3000000
"""
import argparse
import importlib.util
import logging
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
D = Path("/mnt/hpccs01/home/n9985158/phd/env_predictors/data_wrangling/data")
OG = Path("/mnt/hpccs01/home/n9985158/phd/globdb_og_annotations/kegg")
TAX = Path("/mnt/hpccs01/home/n9985158/phd/env_predictors/data_wrangling/data/globdb")


def load_kegg():
    lc = types.ModuleType("log_config")
    lc.configure_logger = lambda name=None: logging.getLogger(name or "x")
    sys.modules["log_config"] = lc
    sm = types.SimpleNamespace(
        input={k: "x" for k in ("filtered_samples", "relabund", "globdb_taxonomy", "kegg", "kegg_modules", "kegg_pathways")},
        output={"module_output": "x", "pathway_output": "x"},
    )
    path = REPO / "data_wrangling/scripts/kegg.py"
    spec = importlib.util.spec_from_file_location("local_kegg", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["snakemake"] = sm
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3_000_000)
    ap.add_argument("--samples", type=int, default=120)
    args = ap.parse_args()
    from microbiome_ml import steps

    mod = load_kegg()
    tmp = Path(tempfile.mkdtemp(prefix="kegg_parity_"))
    long = pl.scan_csv(OG / "glob_db_keggs.csv").head(args.rows).collect()
    long = long.filter(pl.col("acc") != long["acc"][-1])
    long.write_csv(tmp / "kegg.csv")
    tax_tsv = Path("/work/microbiome/db/globdb/226/globdb_r226_taxonomy.tsv.gz")
    if not tax_tsv.exists():
        raise SystemExit("GlobDB taxonomy TSV not found")
    amap = pl.read_csv(D / "globdb/globdb_species_map.csv")
    genomes = set(long["acc"])
    taxa = amap.filter(pl.col("acc").is_in(genomes))
    rel = (pl.scan_csv(D / "filtered_relabund_spp.csv").join(taxa.lazy().select("taxonomy"), on="taxonomy", how="semi").collect())
    keep = rel.group_by("sample").len().filter(pl.col("len") >= 4).sort("sample").head(args.samples)["sample"].to_list()
    rel = rel.filter(pl.col("sample").is_in(keep))
    rel.write_csv(tmp / "rel.csv")
    pl.DataFrame({"acc": keep}).write_csv(tmp / "samples.csv")
    print(f"{long.height} KO rows, {len(genomes)} genomes, {len(keep)} samples, {rel.height} species rows; taxonomy file {tax_tsv.name}", flush=True)

    # local
    samples = pl.scan_csv(tmp / "samples.csv").select(pl.col("acc").alias("sample"))
    tax_map = pl.scan_csv(tax_tsv, separator="\t", has_header=False, new_columns=["acc", "taxonomy"]).with_columns(pl.col("taxonomy").str.replace_all(" ", "_"))
    keggs = pl.scan_csv(tmp / "kegg.csv")
    relabund = pl.scan_csv(tmp / "rel.csv").filter(pl.col("taxonomy").str.contains(";s__"))
    module = (pl.scan_csv(OG / "module", separator="\t", has_header=False, new_columns=["module", "KEGG"])
              .with_columns(pl.col("KEGG").str.split(":").list.get(1), pl.col("module").str.split(":").list.get(1)))
    pathway = (pl.scan_csv(OG / "pathway", separator="\t", has_header=False, new_columns=["pathway", "KEGG"])
               .with_columns(pl.col("KEGG").str.split(":").list.get(1), pl.col("pathway").str.split(":").list.get(1))
               .filter(pl.col("pathway").str.contains("map")))
    loc = {}
    for name, feat in (("module", module), ("pathway", pathway)):
        out = tmp / f"local_{name}.csv"
        mod.get_sample_kegg_features(samples, tax_map, relabund, keggs, feat, name, str(out), n_batches=2)
        loc[name] = pl.read_csv(out).sort("acc")

    steps.kegg_completeness_features(
        tmp / "rel.csv", tmp / "kegg.csv", tax_tsv, {"module": OG / "module", "pathway": OG / "pathway"},
        {"module": tmp / "new_module.csv", "pathway": tmp / "new_pathway.csv"}, samples=tmp / "samples.csv", keep_if_contains={"pathway": "map"},
    )
    ok = True
    for name in ("module", "pathway"):
        new = pl.read_csv(tmp / f"new_{name}.csv").sort("acc")
        a = loc[name]
        same_s = a["acc"].to_list() == new["acc"].to_list()
        same_c = sorted(a.columns) == sorted(new.columns)
        cols = [c for c in a.columns if c != "acc"]
        x, y = a.select(cols).to_numpy().astype(float), new.select(cols).to_numpy().astype(float)
        d = np.abs(x - y).max() if x.size else 0
        good = same_s and same_c and d < 1e-12
        ok &= good
        print(f"{name:8s}: samples equal {same_s} ({a.height}); columns equal {same_c} ({len(cols)}); cells {x.size}; max|diff| {d:.2g}  {'OK' if good else 'DIFF'}", flush=True)
    print("KEGG PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
