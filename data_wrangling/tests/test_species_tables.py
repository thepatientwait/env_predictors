import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from species_tables import batch_csv_to_parquet, scan_species_wise_features, union_columns  # noqa: E402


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


class TestParquet(unittest.TestCase):
    def batches(self, tmp):
        a = Path(tmp) / "a.csv"
        b = Path(tmp) / "b.csv"
        a.write_text("acc,x,y\ng1,1,0.5\ng2,2,\n")                    # x is an integer column here, a float in b
        b.write_text("acc,z,x\ng3,7,1.5\n")
        return [str(a), str(b)]

    def test_union_keeps_first_appearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(union_columns(self.batches(tmp)), ["acc", "x", "y", "z"])

    def test_batches_become_one_typed_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self.batches(tmp)
            columns = union_columns(files)
            out = Path(tmp) / "parquet"
            out.mkdir()
            rows = sum(batch_csv_to_parquet(f, str(out / (Path(f).stem + ".parquet")), columns, 0.0) for f in files)
            self.assertEqual(rows, 3)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["a.parquet", "b.parquet"])      # no leftover .tmp file
            df = scan_species_wise_features(str(out), None).collect().sort("acc")
            self.assertEqual(df.columns, columns)
            self.assertTrue(all(df[c].dtype == pl.Float64 for c in columns[1:]))
            self.assertEqual(df["y"].to_list(), [0.5, None, 0.0])        # empty cell stays missing, a column the batch lacks takes the fill
            self.assertEqual(df["z"].to_list(), [0.0, 0.0, 7.0])

    def test_missing_columns_are_null_without_a_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self.batches(tmp)
            out = str(Path(tmp) / "b.parquet")
            batch_csv_to_parquet(files[1], out, union_columns(files), None)
            self.assertEqual(pl.read_parquet(out)["y"].to_list(), [None])


if __name__ == "__main__":
    unittest.main()
