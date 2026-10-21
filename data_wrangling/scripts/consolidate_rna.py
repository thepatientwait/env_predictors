"""Concatenate the per-genome outputs of one RNA tool into one gzipped file per batch."""
from rna_batch import consolidate

accs = list(snakemake.params["accs"])
files = list(snakemake.input["files"])
assert len(accs) == len(files)
consolidate(zip(accs, files), snakemake.output["consolidated"])
