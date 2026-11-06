import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent))
import helpers  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())["model_training"]["rule_resources"]["job_resources"]


def table(tmp, columns):
    path = Path(tmp) / f"t{columns}.csv"
    path.write_text(",".join(["acc"] + [f"c{i}" for i in range(columns)]) + "\n")
    return str(path)


class TestTrainingResources(unittest.TestCase):
    def test_measured_jobs_fit_in_their_request(self):
        # peaks of the successful jobs of earlier runs: (rule, feature type, model, GB, minutes)
        for rule, ft, model, gb, minutes in (("logo", "kegg", "rf", 19.8, 573), ("logo", "kegg", "ridge", 29.2, 10.6), ("logo", "eggnog", "rf", 12.0, 150.5),
                                             ("logo", "nucleotide", "ridge", 6.6, 0.4), ("cv_grid_search", "kegg", "rf", 37.1, 467),
                                             ("cv_grid_search", "eggnog", "ridge", 30.3, 273), ("cv_grid_search", "genome_spot", "ridge", 22.6, 21),
                                             ("feature_selection", "kegg", None, 102.4, 975), ("feature_selection", "eggnog", None, 59.4, 855),
                                             ("feature_selection", "genome_spot", None, 0.8, 18)):
            mem_mb, wall = helpers.training_resources(rule, ft, model, CFG, feature_table=None)
            self.assertGreaterEqual(mem_mb / 1024, gb, f"{rule} {ft} {model}: memory")
            self.assertGreaterEqual(wall, minutes, f"{rule} {ft} {model}: runtime")

    def test_small_jobs_are_not_over_requested(self):
        mem, wall = helpers.training_resources("logo", "nucleotide", "ridge", CFG)
        self.assertLessEqual(mem / 1024, 12)                       # was 48 GB for a 7 GB job
        self.assertLessEqual(wall, 30)                             # was 6 h for a 1 minute job

    def test_unmeasured_model_takes_the_largest_measured_one(self):
        rf = helpers.training_resources("logo", "kegg", "rf", CFG)
        gb = helpers.training_resources("logo", "kegg", "gb", CFG)
        self.assertEqual(gb[1], rf[1])                             # the slowest measured model of kegg
        self.assertGreaterEqual(gb[0], helpers.training_resources("logo", "kegg", "rf", CFG)[0])

    def test_unknown_feature_type_uses_default(self):
        self.assertEqual(helpers.training_resources("cv_grid_search", "protein", "rf", CFG), helpers.training_resources("cv_grid_search", "kegg", "rf", CFG))

    def test_wide_table_is_extrapolated_only_when_much_wider(self):
        with tempfile.TemporaryDirectory() as tmp:
            same = helpers.training_resources("feature_selection", "genome_spot", None, CFG, feature_table=table(tmp, 210))
            wide = helpers.training_resources("feature_selection", "genome_spot", None, CFG, feature_table=table(tmp, 8610))
            self.assertEqual(same, helpers.training_resources("feature_selection", "genome_spot", None, CFG))
            self.assertGreater(wide[0] / 1024, 100)                # ~150 GB x margin for 8,610 columns
            self.assertGreater(wide[1], 24 * 60)                   # more than a day: Boruta on 8.6k columns
            self.assertLessEqual(wide[1], CFG["max_minutes"])
            rank = helpers.training_resources("feature_selection", "rank_relabund", None, CFG, feature_table=table(tmp, 30000))
            self.assertEqual(rank, helpers.training_resources("feature_selection", "rank_relabund", None, CFG))      # no measured width: never extrapolated

    def test_retries(self):
        m1, r1 = helpers.training_resources("cv_grid_search", "eggnog", "rf", CFG, 1)
        m2, r2 = helpers.training_resources("cv_grid_search", "eggnog", "rf", CFG, 2)
        m3, r3 = helpers.training_resources("cv_grid_search", "eggnog", "rf", CFG, 3)
        self.assertEqual((m2, m3), (2 * m1, 4 * m1))
        self.assertEqual((r2, r3), (2 * r1, 3 * r1))
        self.assertLessEqual(helpers.training_resources("feature_selection", "kegg", None, CFG, 4)[1], CFG["max_minutes"])


if __name__ == "__main__":
    unittest.main()
