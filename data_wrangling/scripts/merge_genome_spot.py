"""genome_spot features = GenomeSPOT table + protein 2-/3-mer columns (joined on acc)."""
import os

import polars as pl

base = pl.read_csv(snakemake.input["base"], infer_schema_length=None)
kmer = pl.read_csv(snakemake.input["protein_kmer"], infer_schema_length=None)
clash = (set(base.columns) & set(kmer.columns)) - {"acc"}
if clash:
    raise ValueError(f"duplicate columns between genome_spot and protein k-mers: {sorted(clash)[:5]}")
out = snakemake.output["batch_output"]
os.makedirs(os.path.dirname(out), exist_ok=True)
base.join(kmer, on="acc", how="left").write_csv(out)
