"""Amino-acid 2-mer and 3-mer frequencies (whole proteome, 'all' compartment) for a batch of genomes."""
import os
from concurrent.futures import ProcessPoolExecutor

import polars as pl

from kmers import protein_kmer_features, read_fasta
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])


def genome_row(args):
    acc, faa = args
    row = {"acc": acc}
    row.update(protein_kmer_features([s for _, s in read_fasta(faa)], ks=(2, 3)))
    return row


def main():
    accs, faas = list(snakemake.params["accs"]), list(snakemake.input["proteins"])
    threads = max(1, int(snakemake.threads))
    with ProcessPoolExecutor(max_workers=threads) as pool:
        rows = list(pool.map(genome_row, zip(accs, faas), chunksize=max(1, len(accs) // (4 * threads))))
    out = snakemake.output["batch_output"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pl.from_dicts(rows, infer_schema_length=None).write_csv(out)
    logger.info(f"wrote {out}: {len(rows)} genomes")


if __name__ == "__main__":
    main()
