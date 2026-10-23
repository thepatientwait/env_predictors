"""Nucleotide features of a batch of genomes (cheap; the RNA tools ran in earlier rules).

Per genome: gDNA k-mers (1, 2, canonical 4), cDNA k-mers (1, 2, 4) and in-frame codons, tRNA/rRNA
sequence k-mers (1, 2) plus anticodon / subunit counts parsed from the consolidated tool outputs.
"""
import os
import re
from concurrent.futures import ProcessPoolExecutor

import polars as pl

from kmers import dna_features, read_fasta
from log_config import configure_logger
from rna_batch import read_consolidated

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TRNA_ITEM = re.compile(r"\((\w+)\)")            # anticodon, e.g. 'Ala (TGC) 72 bp'
RRNA_ITEM = re.compile(r"^\s*(.*?)\s*::")       # barrnap product, e.g. '16S_rRNA::contig:1-1500(+)'


def rna_features(records, prefix, pattern, item_name):
    feats = dna_features([seq for _, seq in records], prefix, ks=(1, 2))
    items = {}
    for header, _ in records:
        m = pattern.search(header)
        if m:
            items[m.group(1)] = items.get(m.group(1), 0) + 1
    feats.update({f"{prefix}_{item_name}_{k}": v for k, v in items.items()})
    feats[f"total_{prefix}_{item_name}_count"] = sum(items.values())
    return feats


def genome_row(args):
    acc, full_fna, cds_fna, trna, rrna = args
    row = {"acc": acc}
    row.update(rna_features(trna, "tRNA", TRNA_ITEM, "anticodon"))
    row.update(rna_features(rrna, "rRNA", RRNA_ITEM, "subunit"))
    row.update(dna_features((s for _, s in read_fasta(full_fna)), "gDNA", canonical_k=(4,)))
    row.update(dna_features((s for _, s in read_fasta(cds_fna)), "cDNA", ks=(1, 2, 4), codons=True))
    return row


def main():
    accs = list(snakemake.params["accs"])
    full, cds = list(snakemake.input["full_fna"]), list(snakemake.input["coding_fna"])
    trna, rrna = read_consolidated(snakemake.input["trna"]), read_consolidated(snakemake.input["rrna"])
    missing = [a for a in accs if a not in trna or a not in rrna]
    if missing:
        raise ValueError(f"{len(missing)} genomes missing from the consolidated RNA files, e.g. {missing[:3]}")

    jobs = [(a, f, c, trna[a], rrna[a]) for a, f, c in zip(accs, full, cds)]
    threads = max(1, int(snakemake.threads))
    with ProcessPoolExecutor(max_workers=threads) as pool:
        rows = list(pool.map(genome_row, jobs, chunksize=max(1, len(jobs) // (4 * threads))))

    out = snakemake.output["batch_output"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # tRNA anticodons / rRNA subunits are only listed for genomes that have them: absent = a count of 0, not missing
    table = pl.from_dicts(rows, infer_schema_length=None).with_columns(pl.exclude('acc').fill_null(0))
    table.write_csv(out)
    logger.info(f"wrote {out}: {len(rows)} genomes")


if __name__ == "__main__":
    main()
