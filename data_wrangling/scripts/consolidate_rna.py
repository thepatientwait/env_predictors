"""Concatenate the per-genome outputs of one RNA tool into one gzipped file per batch."""
from rna_batch import consolidate
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(__file__)

accs = list(snakemake.params["accs"])
files = list(snakemake.input["files"])
assert len(accs) == len(files)
consolidate(zip(accs, files), snakemake.output["consolidated"])
