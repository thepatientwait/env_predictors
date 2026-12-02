"""Tests of scripts/common/niche.py against slow references. Run: python tests/test_niche.py  (from downstream_analysis/)."""
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from common import niche as N  # noqa: E402


def slow_wq(v, w, q):
    pairs = sorted(zip(v, w))
    tot = sum(p[1] for p in pairs)
    acc = 0.0
    for val, wt in pairs:
        acc += wt
        if acc >= q * tot - 1e-12:
            return val
    return pairs[-1][0]


def test_weighted_quantile():
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 50, 300):
        v, w = rng.normal(size=n), rng.random(n) + 0.01
        got = N.weighted_quantile(v, w)
        for g, q in zip(got, N.QS):
            assert abs(g - slow_wq(v, w, q)) < 1e-12, (n, q)
        # batched version == single version row by row
        V, W = rng.normal(size=(5, n)), rng.random((5, n)) + 0.01
        B = N.weighted_quantiles_batch(V, W)
        for i in range(5):
            assert np.allclose(B[i], N.weighted_quantile(V[i], W[i])), (n, i)


def test_species_summary_matches_numpy():
    rng = np.random.default_rng(1)
    rows = [(f"sp{s}", rng.normal(20, 5), rng.random() + 0.01, f"bp{rng.integers(0, 4)}") for s in range(3) for _ in range(40)]
    long = pl.DataFrame(rows, schema=["taxonomy", "temp", "w", "bioproject"], orient="row")
    out = N.species_summary(long, "r")
    for sp in ("sp0", "sp1", "sp2"):
        d = long.filter(pl.col("taxonomy") == sp)
        got = out.filter(pl.col("taxonomy") == sp)
        exp = N.weighted_quantile(d["temp"].to_numpy(), d["w"].to_numpy())
        for q, e in zip(N.QS, exp):
            assert abs(got[f"r_{N.qname(q)}"][0] - e) < 1e-9
        bpm = np.mean([np.average(g["temp"].to_numpy(), weights=g["w"].to_numpy()) for _, g in d.group_by("bioproject")])
        assert abs(got["r_bp_balanced_mean"][0] - bpm) < 1e-9


def test_degenerate():
    v = np.r_[np.full(30, 65.9), np.full(5, 40.0), np.linspace(10, 30, 20), np.full(30, 12.3)]
    real = np.r_[np.zeros(30, bool), np.zeros(5, bool), np.zeros(20, bool), np.ones(30, bool)]   # last 30 are measured
    m = N.degenerate_mask(v, real, 20)
    assert m[:30].all() and not m[30:].any()


def test_variant_frame_filters():
    s = pl.DataFrame({"sample": list("abcdef"), "bioproject": ["p"] * 6, "value_best": [1., 2., 3., 4., 5., 6.], "value_alt": [1., 2., 3., 4., 5., None],
                      "degenerate_best": [False, False, True, False, False, False], "degenerate_alt": [False] * 6,
                      "real": [False, False, False, False, True, False], "supported": [True] * 6,
                      "domain_class": ["confident", "low", "confident", "borderline", "out_of_domain", "out_of_domain"]})
    assert N.variant_frame(s, "best", "none")["sample"].to_list() == list("abcdef")
    assert N.variant_frame(s, "best", "artefact")["sample"].to_list() == list("abdef")            # degenerate prediction dropped
    assert N.variant_frame(s, "best", "strict")["sample"].to_list() == ["a", "d", "e"]            # low / out_of_domain dropped, measured label kept
    assert N.variant_frame(s, "alt", "none")["sample"].to_list() == list("abcde")                 # no alt prediction for f
    assert (N.variant_frame(s, "best", "strict")["wmult"] == 1.0).all()                           # samples are selected, never weighted
    assert N.variant_frame(s, "measured", "none")["sample"].to_list() == ["e"]
    try:
        N.variant_frame(s, "best", "soft")
        raise AssertionError("soft filter must not exist")
    except ValueError:
        pass


def test_bootstrap_matches_manual():
    """With no prediction error and one bioproject per row, the replicate quantiles are weighted quantiles of resampled rows."""
    rng = np.random.default_rng(3)
    n = 25
    temp, w = rng.normal(15, 4, n), rng.random(n) + 0.1
    bp = np.arange(n)
    r1 = np.random.default_rng(11)
    got = N.bootstrap_species(temp, w, bp, np.full(n, -1), None, 20, r1)
    r2 = np.random.default_rng(11)
    counts = r2.multinomial(n, np.full(n, 1.0 / n), size=20)
    for i in range(20):
        exp = N.weighted_quantile(temp, w * counts[i])
        assert np.allclose(got[i, :5], exp)
        assert abs(got[i, 5] - (counts[i] * temp).sum() / n) < 1e-9


def test_bootstrap_noise_widens():
    rng = np.random.default_rng(5)
    n = 200
    temp, w, bp = rng.normal(15, 2, n), np.ones(n), rng.integers(0, 10, n)
    grid = np.tile(np.linspace(-5, 5, 201), (3, 1))
    quiet = N.bootstrap_species(temp, w, bp, np.full(n, -1), grid, 200, np.random.default_rng(1))
    noisy = N.bootstrap_species(temp, w, bp, rng.integers(0, 3, n), grid, 200, np.random.default_rng(1))
    assert noisy[:, 4].std() > 0 and noisy[:, 0].mean() < quiet[:, 0].mean()      # noise spreads the tails


def test_residual_grid():
    rng = np.random.default_rng(2)
    pred = rng.uniform(0, 30, 3000)
    real = pred + rng.normal(0, 1 + pred / 10)
    edges, grid = N.residual_grid(pred, real, n_bins=4)
    assert grid.shape == (4, 201)
    spread = grid[:, 180] - grid[:, 20]
    assert spread[-1] > spread[0]                                   # error grows with the prediction in this synthetic case


def test_shrinkage_by_bin():
    """Predictions pulled halfway to the mean: slope 0.5, cold samples predicted warmer, hot ones colder."""
    rng = np.random.default_rng(4)
    real = rng.normal(15, 8, 5000)
    rows = N.shrinkage_by_bin(real, 15 + 0.5 * (real - 15) + rng.normal(0, 1, 5000))
    assert abs(rows[-1]["slope_pred_on_real"] - 0.5) < 0.03 and rows[-1]["sd_pred"] < rows[-1]["sd_real"]
    assert rows[0]["mean_pred"] > rows[0]["mean_real"] and rows[-2]["mean_pred"] < rows[-2]["mean_real"]


def test_stats():
    p = np.array([0.001, 0.01, 0.04, 0.5, np.nan])
    q = N.bh_fdr(p)
    assert np.isnan(q[-1]) and np.all(np.diff(q[:4]) >= 0) and q[0] <= q[1] <= q[2]
    assert abs(q[0] - 0.004) < 1e-12
    shr, grand, tau2 = N.eb_shrink([1.0, 5.0, 3.0], [100, 3, 50], 4.0)
    assert abs(shr[0] - 1.0) < abs(shr[1] - 5.0) + 3.9 and shr[1] < 5.0 and shr[1] > grand
    X = np.c_[np.ones(100), np.linspace(0, 10, 100)]
    y = 2 + 0.5 * X[:, 1] + np.random.default_rng(0).normal(0, 0.1, 100)
    y[:5] += 50                                                      # outliers
    b = N.huber_fit(X, y)
    assert abs(b[0] - 2) < 0.5 and abs(b[1] - 0.5) < 0.1
    f = N.grouped_folds(np.repeat(np.arange(20), 5), 4, 0)
    for g in range(20):
        assert len(set(f[g * 5:(g + 1) * 5])) == 1
    assert set(f) == {0, 1, 2, 3}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
