"""Exact, vectorised k-mer counting for nucleotide and protein sequences.

All counts use *overlapping* windows that stay inside one record (a window never spans two
contigs/proteins) and skip any window containing a non-standard symbol. Counting is done
with integer-encoded sliding windows + ``numpy.bincount``; it is exact and much faster
than 4**k calls to ``str.count`` (which also ignores overlapping matches).
"""
import gzip
import itertools
from functools import lru_cache

import numpy as np

NUC = "ACGT"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


# ------------------------------------------------------------------ io
def read_fasta(path):
    """Yield (header, sequence) from a plain or gzipped FASTA file."""
    opener = gzip.open if str(path).endswith(".gz") else open
    header, chunks = None, []
    with opener(path, "rt") as handle:
        for line in handle:
            line = line.rstrip()
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:], []
            elif line:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


# ------------------------------------------------------------------ encoding
def _lookup(alphabet):
    table = np.full(256, 255, dtype=np.uint8)
    for i, ch in enumerate(alphabet):
        table[ord(ch)] = i
        table[ord(ch.lower())] = i
    return table


_NUC_TABLE, _AA_TABLE = _lookup(NUC), _lookup(AMINO)


def encode(seq, table):
    return table[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


def _window_counts(codes, k, base, step=1):
    """Counts of valid k-mers (as base-`base` integers) in one encoded record."""
    n = len(codes) - k + 1
    if n <= 0:
        return None
    idx = np.zeros(n, dtype=np.int64)
    ok = np.ones(n, dtype=bool)
    for i in range(k):
        part = codes[i:i + n]
        ok &= part < base
        idx = idx * base + part
    idx = idx[::step]
    ok = ok[::step]
    return np.bincount(idx[ok], minlength=base ** k)


def count_kmers(sequences, k, alphabet=NUC, step=1):
    """Total counts (length base**k, lexicographic order) over an iterable of sequences."""
    base = len(alphabet)
    table = _NUC_TABLE if alphabet == NUC else _AA_TABLE if alphabet == AMINO else _lookup(alphabet)
    total = np.zeros(base ** k, dtype=np.int64)
    for seq in sequences:
        c = _window_counts(encode(seq, table), k, base, step)
        if c is not None:
            total += c
    return total


# ------------------------------------------------------------------ names and canonical form
@lru_cache(maxsize=None)
def kmer_names(k, alphabet=NUC):
    return ["".join(p) for p in itertools.product(alphabet, repeat=k)]


def revcomp(kmer):
    return "".join(_COMP[c] for c in reversed(kmer))


@lru_cache(maxsize=None)
def canonical_index(k):
    """(canonical names, map from kmer index -> canonical column) for strand-symmetric counts."""
    names = kmer_names(k)
    canon = sorted({min(n, revcomp(n)) for n in names})
    col = {n: i for i, n in enumerate(canon)}
    return canon, np.array([col[min(n, revcomp(n))] for n in names])


def fold_canonical(counts, k):
    canon, mapping = canonical_index(k)
    return canon, np.bincount(mapping, weights=counts, minlength=len(canon))


def to_frequencies(counts):
    total = counts.sum()
    return counts / total if total > 0 else np.zeros(len(counts))


# ------------------------------------------------------------------ feature dictionaries
def dna_features(sequences, prefix, canonical_k=(), codons=False, ks=(1, 2)):
    """Frequency features of a DNA compartment.

    ks            plain k-mers (all 4**k columns)           e.g. (1, 2)
    canonical_k   strand-collapsed k-mers (gDNA only)       e.g. (4,)
    codons        in-frame 3-mers, step 3 within each record (coding sequences)
    Columns are named ``<prefix>_<kmer>``.
    """
    sequences = list(sequences)
    out = {}
    for k in ks:
        out.update({f"{prefix}_{n}": v for n, v in zip(kmer_names(k), to_frequencies(count_kmers(sequences, k)))})
    for k in canonical_k:
        names, folded = fold_canonical(count_kmers(sequences, k), k)
        out.update({f"{prefix}_{n}": v for n, v in zip(names, to_frequencies(folded))})
    if codons:
        # in-frame codons; non-ACGT codons are skipped
        c = count_kmers(sequences, 3, step=3)
        out.update({f"{prefix}_{n}": v for n, v in zip(kmer_names(3), to_frequencies(c)) if v > 0})
    return out


def protein_kmer_features(sequences, ks=(2, 3), suffix="~all"):
    """Amino-acid k-mer frequencies, named ``aa<k>_<kmer><suffix>`` (e.g. aa2_AC~all)."""
    sequences = [s.rstrip("*") for s in sequences]
    out = {}
    for k in ks:
        counts = count_kmers(sequences, k, AMINO)
        out.update({f"aa{k}_{n}{suffix}": v for n, v in zip(kmer_names(k, AMINO), to_frequencies(counts))})
    return out
