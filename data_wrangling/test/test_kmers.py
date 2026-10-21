"""Check the vectorised counters against slow, obviously-correct reference code.
Run: python -m pytest data_wrangling/test/test_kmers.py   (or python data_wrangling/test/test_kmers.py)"""
import itertools
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import kmers  # noqa: E402


def slow_counts(seqs, k, alphabet, step=1):
    names = ["".join(p) for p in itertools.product(alphabet, repeat=k)]
    counts = {n: 0 for n in names}
    for s in seqs:
        s = s.upper()
        for i in range(0, len(s) - k + 1, step):
            w = s[i:i + k]
            if w in counts:
                counts[w] += 1
    return np.array([counts[n] for n in names])


def _seqs(alphabet, n=5, length=400, junk="N"):
    rnd = random.Random(1)
    return ["".join(rnd.choice(alphabet + junk) for _ in range(rnd.randint(length // 2, length))) for _ in range(n)]


def test_overlap_is_counted():
    c = kmers.count_kmers(["AAAA"], 2)
    assert c[kmers.kmer_names(2).index("AA")] == 3          # str.count would say 2


def test_dna_kmers_match_reference():
    seqs = _seqs("ACGT")
    for k in (1, 2, 3, 4):
        assert (kmers.count_kmers(seqs, k) == slow_counts(seqs, k, "ACGT")).all()


def test_codons_in_frame():
    seqs = _seqs("ACGT", length=300)
    assert (kmers.count_kmers(seqs, 3, step=3) == slow_counts(seqs, 3, "ACGT", step=3)).all()


def test_protein_kmers_match_reference():
    seqs = _seqs(kmers.AMINO, junk="XB", length=200)
    for k in (2, 3):
        assert (kmers.count_kmers(seqs, k, kmers.AMINO) == slow_counts(seqs, k, kmers.AMINO)).all()


def test_windows_do_not_span_records():
    assert kmers.count_kmers(["AC", "GT"], 2).sum() == 2    # AC and GT only, never CG


def test_canonical_fold():
    names, folded = kmers.fold_canonical(kmers.count_kmers(_seqs("ACGT"), 4), 4)
    assert len(names) == 136 and folded.sum() == kmers.count_kmers(_seqs("ACGT"), 4).sum()
    # a sequence and its reverse complement give identical folded counts
    s = _seqs("ACGT", n=1, junk="")[0]
    rc = kmers.revcomp(s)
    a = kmers.fold_canonical(kmers.count_kmers([s], 4), 4)[1]
    b = kmers.fold_canonical(kmers.count_kmers([rc], 4), 4)[1]
    assert (a == b).all()


def test_feature_names_and_normalisation():
    f = kmers.dna_features(_seqs("ACGT"), "gDNA", canonical_k=(4,))
    assert len([c for c in f if len(c) == len("gDNA_") + 4]) == 136
    assert abs(sum(v for c, v in f.items() if len(c) == len("gDNA_") + 4) - 1) < 1e-9
    p = kmers.protein_kmer_features(_seqs(kmers.AMINO, junk=""))
    assert len(p) == 400 + 8000 and "aa2_AC~all" in p


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
