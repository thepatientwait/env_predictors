"""Species-level growth-temperature labels (OGT, Tmin, Tmax) mapped onto GlobDB genomes.

Sources
  * genomeSPOT table (`reported_temperature_*` columns only: measured values, not genomeSPOT's own
    predictions). Its train/test partition for temperature is kept.
  * the curated spreadsheet (GTDB accession, Tmin/Topt/Tmax).
The sources use GenBank/RefSeq accessions, GlobDB uses its own ids for MAGs/SAGs and GCA_/GCF_ ids for
isolates. Genomes are matched on the numeric part of the NCBI accession (GCA/GCF and version
ignored). Genomes in both sources: spreadsheet first, except genomeSPOT test genomes, which keep the
genomeSPOT values so the test set is comparable to the genomeSPOT paper.
"""
import io
import os

import polars as pl
import xlsx2csv

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TSV = snakemake.input["genomespot"]
XLSX = snakemake.input["spreadsheet"]
GLOBDB_LABELS = snakemake.input["globdb_labels"]
OUTPUT = snakemake.output["labels"]

RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]


def core_id(col):
    """Numeric NCBI id without GB_/RS_, GCA_/GCF_ prefix or version."""
    return (col.str.replace(r"^(GB_|RS_)", "").str.replace(r"^(GCA|GCF)_", "").str.replace(r"\.\d+$", ""))


def genomespot_labels():
    raw = pl.read_csv(TSV, separator="\t", infer_schema_length=0, null_values=["none", ""])
    df = raw.select(
        pl.col("genbank_accession").alias("source_acc"),
        pl.col("reported_temperature_optimum").cast(pl.Float64, strict=False).alias("ogt"),
        pl.col("reported_temperature_min").cast(pl.Float64, strict=False).alias("tmin"),
        pl.col("reported_temperature_max").cast(pl.Float64, strict=False).alias("tmax"),
        pl.col("partition_temperature").alias("partition"),
    ).filter(pl.col("ogt").is_not_null())
    return df.with_columns(pl.lit("genomespot").alias("source"))


def spreadsheet_labels():
    buf = io.StringIO()
    xlsx2csv.Xlsx2csv(XLSX).convert(buf, sheetid=1)
    raw = pl.read_csv(io.BytesIO(buf.getvalue().encode()), infer_schema_length=0)
    df = raw.select(
        pl.col("GTDB accession").alias("source_acc"),
        pl.col("Topt (oC)").cast(pl.Float64, strict=False).alias("ogt"),
        pl.col("Tmin (oC)").cast(pl.Float64, strict=False).alias("tmin"),
        pl.col("Tmax (oC)").cast(pl.Float64, strict=False).alias("tmax"),
        pl.lit(None, dtype=pl.Utf8).alias("partition"),
    ).filter(pl.col("ogt").is_not_null())
    return df.with_columns(pl.lit("spreadsheet").alias("source"))


def main():
    globdb = pl.read_csv(GLOBDB_LABELS).with_columns(
        core_id(pl.col("acc")).alias("core"),
        pl.col("acc").str.contains(r"^GC[AF]_").alias("ncbi"))
    ncbi = globdb.filter(pl.col("ncbi"))
    if ncbi["core"].n_unique() != ncbi.height:
        logger.warning("some NCBI ids occur in more than one GlobDB genome; keeping the first")
        ncbi = ncbi.unique("core", keep="first")

    parts = []
    for name, df in (("genomeSPOT", genomespot_labels()), ("spreadsheet", spreadsheet_labels())):
        df = df.with_columns(core_id(pl.col("source_acc")).alias("core"))
        matched = df.join(ncbi.select("core", "acc"), on="core", how="inner")
        logger.info(f"{name}: {df.height} labelled genomes, {matched.height} found among GlobDB genomes "
                    f"({df.height - matched.height} dropped)")
        parts.append(matched)

    both = pl.concat(parts, how="vertical_relaxed")
    # priority: genomeSPOT test genomes first (comparable test set), then spreadsheet, then genomeSPOT
    both = both.with_columns(
        pl.when((pl.col("source") == "genomespot") & (pl.col("partition") == "test")).then(0)
          .when(pl.col("source") == "spreadsheet").then(1).otherwise(2).alias("priority"))
    labels = both.sort("priority").unique("acc", keep="first", maintain_order=True)
    logger.info(f"{labels.height} labelled GlobDB genomes after merging sources "
                f"({both.height - labels.height} duplicates removed); sources: "
                f"{labels['source'].value_counts().to_dicts()}")

    # genomeSPOT partition of a spreadsheet-only genome is unknown -> null (train data)
    tax = (globdb.select("acc", "taxonomy")
           .with_columns(pl.col("taxonomy").str.split(";").alias("_t")))
    for i, rank in enumerate(RANKS):
        tax = tax.with_columns(pl.col("_t").list.slice(0, i + 1).list.join(";").alias(rank))
    tax = tax.select("acc", "taxonomy", *RANKS)

    out = labels.join(tax, on="acc", how="left").select(
        "acc", "ogt", "tmin", "tmax", "source", "partition", *RANKS, "taxonomy")
    n_test = out.filter(pl.col("partition") == "test").height
    logger.info(f"genomeSPOT test genomes available: {n_test}; "
                f"with tmin/tmax: {out['tmin'].count()} / {out['tmax'].count()}")
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    out.write_csv(OUTPUT)


if __name__ == "__main__":
    main()
