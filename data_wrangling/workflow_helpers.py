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
