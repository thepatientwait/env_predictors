import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resource_history as rh  # noqa: E402

OU = """PBS Job 1.aqua
resources_used   : cput=01:30:00,mem=5242880kb,walltime=01:10:05,ncpus=1,cpupercent=50,vmem=946052kb
Resource_List    : mem=48gb,walltime=08:00:00,ncpus=1,place=pack
Exit_status      : {exit}
"""
ER = "rule sample_wise_features:\\n    wildcards: feature_type=eggnog, agg=median, weight=none\\n"


class TestParse(unittest.TestCase):
    def test_units(self):
        self.assertEqual(rh.mem_gb("48gb"), 48.0)
        self.assertEqual(rh.mem_gb("5242880kb"), 5.0)
        self.assertEqual(rh.mem_gb("2048mb"), 2.0)
        self.assertIsNone(rh.mem_gb("lots"))
        self.assertEqual(rh.hms("01:10:30"), 70.5)
        self.assertEqual(rh.hms("1:00:00:00"), 1440.0)
        self.assertIsNone(rh.hms(""))

    def test_parse_job(self):
        j = rh.parse_job(OU.format(exit=0), ER.replace("\\n", "\n"))
        self.assertEqual((j["req_mem_gb"], j["used_mem_gb"], j["req_wall_min"], j["used_wall_min"], j["exit"]), (48.0, 5.0, 480.0, 70.1, "0"))
        self.assertEqual(rh.wildcard_value(j["wildcards"], "agg"), "median")
        self.assertEqual(rh.wildcard_value(j["wildcards"], "feature_type"), "eggnog")

    def test_collect_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (exit_status, mem) in enumerate((("0", "1048576kb"), ("0", "2097152kb"), ("143", "4194304kb"))):
                d = root / "2026-02-04" / f"data_wrangling.sample_wise_features.{i}-1"
                d.mkdir(parents=True)
                (d / "x.OU").write_text(OU.format(exit=exit_status).replace("5242880kb", mem))
                (d / "x.ER").write_text(ER.replace("\\n", "\n"))
            (root / "2026-02-04" / "data_wrangling.genome.9-1").mkdir()                       # skipped by default
            old = root / "2026-02-04" / "snakejobsample_wise_features.7.sh-5"                  # job name without the workflow (unpatched snakemake_mqsub)
            old.mkdir()
            (old / "x.OU").write_text(OU.format(exit="0"))
            (old / "x.ER").write_text("  Snakefile: /home/u/phd/env_predictors/data_wrangling/snakefile\n" + ER.replace("\\n", "\n"))
            rows = rh.collect(root=root)
            self.assertEqual(len(rows), 4)
            self.assertEqual({r['workflow'] for r in rows}, {'data_wrangling'})
            self.assertEqual(len(rh.collect(root=root, workflows=['model_training'])), 0)
            rows = [r for r in rows if r['jobid'] != '7']
            s = rh.summarise(rows, ("rule", "agg"))[0]
            self.assertEqual((s["jobs"], s["ok"], s["failed"], s["exits"]), (3, 2, 1, "143:1"))
            self.assertEqual((s["mem_used_p50"], s["mem_used_max"], s["mem_req_over_max"]), (1.5, 2.0, 24.0))     # 48 GB requested for a 2 GB peak
            self.assertEqual(rh.collect(root=root, since="2027-01-01"), [])


if __name__ == "__main__":
    unittest.main()
