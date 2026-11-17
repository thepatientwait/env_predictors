import sys
import unittest
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_niche_labels as sn  # noqa: E402


class TestNiche(unittest.TestCase):
    def test_weighted_quantile_follows_the_weights(self):
        q = sn.weighted_quantiles([1, 2, 3, 4], [1, 1, 1, 7])
        self.assertEqual(list(q), [1, 3, 4, 4, 4])           # cumulative weight 1, 2, 3, 10 of 10: q25 -> 3, q50 and up -> 4

    def test_species_table(self):
        rows = [("a", 7.0, 1.0, "p1")] * 12 + [("a", 9.0, 3.0, "p2")] * 12 + [("b", 5.0, 1.0, "p1")] * 3
        long = pl.DataFrame(rows, schema=["species", "value", "weight", "bioproject"], orient="row")
        t = sn.species_table(long, min_samples=20, min_bioprojects=2, relaxed=(10, 2)).sort("species")
        a, b = t.row(0, named=True), t.row(1, named=True)
        self.assertEqual((a["n_samples"], a["n_bioprojects"]), (24, 2))
        self.assertAlmostEqual(a["wmean"], (12 * 7 + 12 * 27) / (12 + 36))
        self.assertAlmostEqual(a["balanced_mean"], 8.0)      # mean of the study means 7 and 9, not weighted by abundance
        self.assertEqual(a["breadth"], a["q95"] - a["q05"])
        self.assertTrue(a["supported"] and a["supported_relaxed"])
        self.assertFalse(b["supported"] or b["supported_relaxed"])

    def test_compare(self):
        samples = pl.DataFrame({"measured": [1.0, 2.0, 3.0, None], "grid": [1.5, 2.5, 3.5, 9.0]})
        lines, sp = sn.compare(samples, {}, "x")
        self.assertIn("3", lines[0])
        self.assertIsNone(sp)


if __name__ == "__main__":
    unittest.main()
