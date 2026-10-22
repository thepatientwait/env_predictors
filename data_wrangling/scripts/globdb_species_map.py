"""acc -> taxonomy string in the SAME format as the SingleM/Sandpiper species table.

GlobDB's taxonomy file writes unnamed species as 's__UBA5066 AMXMAG_0088' (with a space); the
relative-abundance table spells that 's__UBA5066_AMXMAG_0088'. Matching on the original labels file
(`globdb_labels.csv`, species mostly 's__NA') links only ~56k of 189k species strings and loses about
half of the relative abundance of the species-level profiles. Replacing the space by '_' links 188,954
of 188,956.
"""
import os

import polars as pl
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(__file__)

tax = (pl.read_csv(snakemake.input["taxonomy"], separator="\t", has_header=False, new_columns=["acc", "taxonomy"])
       .with_columns(pl.col("taxonomy").str.replace_all(" ", "_")))
os.makedirs(os.path.dirname(snakemake.output["species_map"]), exist_ok=True)
tax.write_csv(snakemake.output["species_map"])
print(f"{tax.height} genomes, {tax['taxonomy'].n_unique()} distinct taxonomy strings")
