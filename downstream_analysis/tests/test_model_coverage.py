"""Run scripts/model_coverage.py on real inputs: python tests/test_model_coverage.py <feature_type> <sub_type> <target> [out_dir]"""
import os, sys, time
from harness import run_script
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ft, st, tg = sys.argv[1:4]
out = sys.argv[4] if len(sys.argv) > 4 else "/tmp"
t = time.time()
run_script("model_coverage.py",
           input=dict(features=f"{ROOT}/data_wrangling/outputs/features/sample/{ft}/{st}.csv",
                      train=f"{ROOT}/model_training/data/selected_features/train/{ft}/{st}~{tg}.csv",
                      test=f"{ROOT}/model_training/data/selected_features/test/{ft}/{st}~{tg}.csv"),
           output=dict(coverage=f"{out}/{ft}~{st}~{tg}.csv"),
           params=dict(key=dict(feature_type=ft, sub_type=st, target=tg), min_samples=20))
print(open(f"{out}/{ft}~{st}~{tg}.csv").read(), f"{time.time()-t:.0f}s")
