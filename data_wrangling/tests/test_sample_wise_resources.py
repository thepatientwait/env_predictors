import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import workflow_helpers as wh  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())["data_wrangling"]["rule_resources"]["sample_wise_features"]


def table(tmp, columns, size_mb=0.0):
    path = Path(tmp) / f"t{columns}.csv"
    path.write_text(",".join(["acc"] + [f"c{i}" for i in range(columns)]) + "\n")
    if size_mb:
        with open(path, "ab") as handle:
            handle.truncate(int(size_mb * 1e6))
    return str(path)


class TestSampleWiseResources(unittest.TestCase):
    def test_table_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(wh.table_columns(table(tmp, 5)), 6)
        self.assertEqual(wh.table_columns("/no/such/file.csv"), 0)

    def test_memory_follows_the_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = table(tmp, 210)
            mean, med, mx = (wh.sample_wise_resources("genome_spot", a, t, CFG)[0] for a in ("arithmetic_mean", "median", "max_abundance"))
            self.assertLess(mean, med)
            self.assertLess(med, mx)

    def test_reproduces_the_measured_peaks_within_the_margin(self):
        # measured on the recomputed tables (2026-11-07, 71,435 samples, join fixed): eggnog geometric_mean peak 99.9 GB, kegg geometric_mean 146.2 GB
        with tempfile.TemporaryDirectory() as tmp:
            for ft, agg, used_gb in (("eggnog", "geometric_mean", 99.9), ("kegg", "geometric_mean", 146.2)):
                mem_gb = wh.sample_wise_resources(ft, agg, "/no/file.csv", CFG)[0] / 1024
                self.assertGreaterEqual(mem_gb, used_gb, f"{ft} {agg}: request {mem_gb:.0f} GB is below the measured peak {used_gb} GB")
                self.assertLess(mem_gb, 1.6 * used_gb, f"{ft} {agg}: request {mem_gb:.0f} GB is much more than the measured {used_gb} GB")
            # the February peaks (nucleotide / genome_spot v1 tables, the other eggnog / kegg aggregations): the request must not be below them
            for ft, agg, used_gb, cols in (("eggnog", "median", 75.3, 0), ("kegg", "max_abundance", 109.9, 0), ("nucleotide", "max_abundance", 9.9, 242),
                                           ("genome_spot", "max_abundance", 11.3, 210)):
                mem_gb = wh.sample_wise_resources(ft, agg, table(tmp, cols) if cols else "/no/file.csv", CFG)[0] / 1024
                self.assertGreaterEqual(mem_gb, used_gb, f"{ft} {agg}: request {mem_gb:.0f} GB is below the measured peak {used_gb} GB")

    def test_wide_table_scales_with_columns_and_uses_the_extrapolation_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = wh.sample_wise_resources("genome_spot", "arithmetic_mean", table(tmp, 210), CFG)[0]
            big = wh.sample_wise_resources("genome_spot", "arithmetic_mean", table(tmp, 8610), CFG)[0]
            self.assertGreater(big, 10 * small)
            expected = (CFG["base_mb"] + 8610 * CFG["mb_per_column"]["genome_spot"]["arithmetic_mean"]) * CFG["extrapolation_margin"]
            self.assertEqual(big, int(expected))

    def test_retry_doubles_memory_and_scales_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = table(tmp, 631)
            m1, r1 = wh.sample_wise_resources("nucleotide", "geometric_mean", t, CFG, 1)
            m2, r2 = wh.sample_wise_resources("nucleotide", "geometric_mean", t, CFG, 2)
            m3, r3 = wh.sample_wise_resources("nucleotide", "geometric_mean", t, CFG, 3)
            self.assertEqual((m2, m3), (2 * m1, 4 * m1))
            self.assertEqual((r2, r3), (2 * r1, 3 * r1))

    def test_runtime_by_input_size_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiny = wh.sample_wise_resources("nucleotide", "median", table(tmp, 10, size_mb=1), CFG)[1]
            huge = wh.sample_wise_resources("genome_spot", "median", table(tmp, 10, size_mb=60000), CFG)[1]
            self.assertEqual(tiny, CFG["min_minutes"])
            self.assertGreater(huge, 8 * 60)                                  # 60 GB: reading alone takes hours
            self.assertLessEqual(huge, CFG["max_minutes"])
            self.assertEqual(wh.sample_wise_resources("kegg", "median", "/no/file.csv", CFG)[1], int(CFG["minutes"]["fixed"]["kegg"] * CFG["runtime_margin"]))
            capped = wh.sample_wise_resources("genome_spot", "median", table(tmp, 10, size_mb=900000), CFG, 3)[1]
            self.assertLessEqual(capped, CFG["max_minutes"])                   # never above what the queue allows, even on retries

    def test_memory_cap_and_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(wh.sample_wise_resources("genome_spot", "max_abundance", table(tmp, 80000), CFG)[0], CFG["max_mb"])
            self.assertEqual(wh.sample_wise_resources("nucleotide", "arithmetic_mean", table(tmp, 5), CFG)[0], CFG["min_mb"])

    def test_parquet_directory_has_the_same_width_as_the_csv(self):
        import polars as pl
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "parquet"
            d.mkdir()
            pl.DataFrame({"acc": ["a"], **{f"c{i}": [1.0] for i in range(8610)}}).write_parquet(d / "batch_0.parquet")
            columns, size = wh.species_table_shape(str(d))
            self.assertEqual(columns, 8611)
            self.assertGreater(size, 0)
            self.assertEqual(wh.sample_wise_resources("genome_spot", "arithmetic_mean", str(d), CFG)[0],
                             wh.sample_wise_resources("genome_spot", "arithmetic_mean", table(tmp, 8610), CFG)[0])
        self.assertEqual(wh.species_table_shape("/no/such/dir"), (0, 0))

    def test_table_built_in_the_same_run_gets_the_expected_size(self):
        mem, minutes = wh.sample_wise_resources("genome_spot", "arithmetic_mean", "/no/such/dir", CFG)
        self.assertGreater(mem / 1024, 50)                       # not the minimum request: the v2 genome_spot table has 8,610 columns
        self.assertGreater(minutes, 100)


if __name__ == "__main__":
    unittest.main()
