import os
import re
from pathlib import Path

import polars as pl

from helpers import get_mem_mb, get_runtime, table_columns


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


def species_table_shape(path):
    """``(columns, bytes)`` of a species-wise table: a CSV file (header line, file size) or a Parquet directory (schema of its first file, summed
    size of the files). ``(0, 0)`` when it does not exist yet."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if not files:
            return 0, 0
        return len(pl.read_parquet_schema(files[0])), sum(f.stat().st_size for f in files)
    try:
        return table_columns(path), p.stat().st_size
    except OSError:
        return table_columns(path), 0


def sample_wise_resources(feature_type, agg, species_table, cfg, attempt=1):
    """``(mem_mb, minutes)`` for one ``sample_wise_features`` job, from the size of its input instead of one flat request.

    Memory = ``base_mb`` + columns x ``mb_per_column[feature_type][agg]`` times ``margin`` (``extrapolation_margin`` instead when the table has more than
    twice the columns the coefficient was measured on), doubled per retry. ``columns`` is the header of a wide species table (nucleotide, genome_spot)
    or the measured number of output columns for the long annotation tables (eggnog, kegg: their width is the number of common features, not a header).
    Runtime = the measured maximum of the long tables, else ``base`` + ``per_gb`` x file size in GB, times ``runtime_margin``, times the attempt.
    A species table that does not exist yet (it is made in the same run) takes ``expected_columns`` / ``expected_gb`` of the config.
    The numbers come from ``tools/resource_history.py`` on earlier runs (``config.yaml: rule_resources.sample_wise_features``).
    """
    long_types = set(cfg["long_format_types"])
    measured = cfg["measured_columns"][feature_type]
    table_cols, table_bytes = species_table_shape(species_table)
    if not table_cols:                                    # not built yet when the DAG is built: assume the expected v2 size, never the minimum request
        table_cols = cfg.get("expected_columns", {}).get(feature_type, measured + 1)
        table_bytes = cfg.get("expected_gb", {}).get(feature_type, 0) * 1e9
    columns = measured if feature_type in long_types else table_cols - 1
    per_column = cfg["mb_per_column"][feature_type][agg]
    margin = cfg["extrapolation_margin"] if columns > 2 * measured else cfg["margin"]
    mem = (cfg["base_mb"] + columns * per_column) * margin
    mem = int(min(max(mem, cfg["min_mb"]), cfg["max_mb"])) * 2 ** (attempt - 1)
    minutes_cfg = cfg["minutes"]
    if feature_type in minutes_cfg["fixed"]:
        minutes = minutes_cfg["fixed"][feature_type]
    else:
        minutes = minutes_cfg["base"] + minutes_cfg["per_gb"] * table_bytes / 1e9
    minutes = int(min(max(minutes * cfg["runtime_margin"], cfg["min_minutes"]), cfg["max_minutes"] / attempt)) * attempt
    return mem, minutes
