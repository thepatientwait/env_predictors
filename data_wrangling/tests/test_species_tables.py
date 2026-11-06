import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from species_tables import scan_species_wise_features  # noqa: E402


def write(tmp, rows):
    path = Path(tmp) / "t.csv"
    path.write_text("\n".join(rows) + "\n")
    return str(path)


class TestScan(unittest.TestCase):
    ROWS = ["acc,a,tRNA_anticodon_TAN,b"] + [f"g{i},0.5,0,1.5" for i in range(300)] + ["g300,0.5,0.0,1.5", "g301,0.5,2.25,", "g302,,3,1"]

    def test_default_scan_fails_on_a_sparse_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(pl.exceptions.ComputeError):
                pl.scan_csv(write(tmp, self.ROWS)).collect()          # the bug: column typed as integer from the first rows

    def test_wide_table_is_read_as_floats(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = scan_species_wise_features(write(tmp, self.ROWS), None).collect()
            self.assertEqual(df.shape, (303, 4))
            self.assertEqual(df["tRNA_anticodon_TAN"].dtype, pl.Float64)
            self.assertEqual(df["acc"].dtype, pl.String)
            self.assertEqual((df["b"].null_count(), df["a"].null_count()), (1, 1))          # empty cells stay missing values

    def test_long_table_keeps_the_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, ["acc,eggNOG_OGs,count", "g1,COG0001,3", "g2,COG0002,4"])
            df = scan_species_wise_features(path, "eggNOG_OGs").collect()
            self.assertEqual(df["eggNOG_OGs"].dtype, pl.String)


if __name__ == "__main__":
    unittest.main()
