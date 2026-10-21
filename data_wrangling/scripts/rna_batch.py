"""Consolidated per-batch RNA-tool outputs.

tRNAscan-SE and barrnap run once per genome (expensive). Their raw FASTA outputs are
concatenated into one gzipped file per batch so (a) the file count stays small and (b) the
cheap counting step can be changed and rerun without rerunning the tools.

Format: for every genome a marker line ``#genome<TAB><acc>`` followed by that genome's FASTA
records (possibly none: the marker alone means 'ran, found nothing').
"""
import gzip

from kmers import read_fasta

MARK = "#genome\t"


def consolidate(acc_paths, out_path):
    with gzip.open(out_path, "wt") as out:
        for acc, path in acc_paths:
            out.write(f"{MARK}{acc}\n")
            with open(path) as handle:
                for line in handle:
                    if line.strip():
                        out.write(line if line.endswith("\n") else line + "\n")


def read_consolidated(path):
    """Return {acc: [(header, sequence), ...]}."""
    records, acc, header, chunks = {}, None, None, []

    def flush():
        if header is not None:
            records[acc].append((header, "".join(chunks)))

    with gzip.open(path, "rt") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(MARK):
                flush()
                acc, header, chunks = line[len(MARK):], None, []
                records[acc] = []
            elif line.startswith(">"):
                flush()
                header, chunks = line[1:], []
            elif line:
                chunks.append(line.strip())
    flush()
    return records
