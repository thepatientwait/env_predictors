import re
from pathlib import Path

import polars as pl

from helpers import get_mem_mb, get_runtime


EXT_PATTERN = re.compile(r"\.(fa|fna|faa)(\.gz)?$")


def get_domain_map(globdb_labels, acc_set):
    return (
        pl.read_csv(globdb_labels)
        .filter(pl.col("acc").is_in(acc_set))
        .select(
            pl.col("acc").alias("acc"),
            pl.col("taxonomy").str.split(";").list.get(0).str.replace("d__", "").alias("domain"),
        )
    )


def create_file_mapping(pattern_str):
    pattern_path = Path(pattern_str)

    base_dir = pattern_path
    while "{globdb_acc}" in str(base_dir) or "*" in str(base_dir):
        base_dir = base_dir.parent

    search_pattern = pattern_str.replace("{globdb_acc}", "*")

    try:
        relative_pattern = str(Path(search_pattern).relative_to(base_dir))
    except ValueError:
        relative_pattern = search_pattern

    file_map = {}
    for file_path in base_dir.glob(relative_pattern):
        acc = EXT_PATTERN.sub("", file_path.name)
        file_map[acc] = str(file_path)

    return file_map


def create_batches(file_map, batch_size, accs):
    batches = {}
    for i in range(0, len(accs), batch_size):
        batch_id = str(i // batch_size)
        batch_accs = accs[i : i + batch_size]
        batches[batch_id] = {acc: file_map[acc] for acc in batch_accs}

    return batches


def build_species_manifest(manifest_path, genome_pattern, cds_pattern, protein_pattern, labels_csv, batch_size):
    """Compact per-genome manifest (parquet) replacing three pickled dicts of 306k paths.

    Columns: acc, batch_id, domain, genome, cds, protein. Rebuilt only when a pattern, the labels file or the batch size
    changed (recorded in a sidecar JSON together with the number of batches). Returns the sidecar dict.
    """
    import json

    manifest_path = Path(manifest_path)
    meta_path = manifest_path.with_suffix(".json")
    key = {"genome": genome_pattern, "cds": cds_pattern, "protein": protein_pattern,
           "labels": str(labels_csv), "labels_mtime": Path(labels_csv).stat().st_mtime, "batch_size": int(batch_size)}
    if manifest_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("key") == key:
            return meta

    genome, cds, protein = (create_file_mapping(p) for p in (genome_pattern, cds_pattern, protein_pattern))
    accs = sorted(set(genome) & set(cds) & set(protein))
    domains = (pl.scan_csv(labels_csv).select("acc", pl.col("taxonomy").str.split(";").list.get(0)
                                                .str.replace("d__", "").alias("domain"))
               .collect())
    frame = (pl.DataFrame({"acc": accs,
                           "batch_id": [str(i // int(batch_size)) for i in range(len(accs))],
                           "genome": [genome[a] for a in accs],
                           "cds": [cds[a] for a in accs],
                           "protein": [protein[a] for a in accs]})
             .join(domains, on="acc", how="left").with_columns(pl.col("domain").fill_null("Unclassified")))
    del genome, cds, protein
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(manifest_path)
    meta = {"key": key, "n_genomes": len(accs), "batch_ids": sorted(frame["batch_id"].unique().to_list(), key=int)}
    meta_path.write_text(json.dumps(meta))
    return meta
