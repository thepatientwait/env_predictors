"""select_models: degenerate models are never selected; top model per target and per model group. Run: python tests/test_select_models.py (tables env)."""
import os
import sys
import tempfile

import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
from harness import run_script  # noqa: E402

rows = [  # feature_type, sub_type, target, score, excluded_degenerate
    ("rank_relabund", "genus", "temp", 0.70, True),       # strongest, but degenerate
    ("rank_relabund", "family", "temp", 0.55, False),
    ("genome_spot", "a~b", "temp", 0.60, False),
    ("kegg", "a~b", "temp", 0.50, False),
    ("rank_relabund", "genus", "ph", 0.40, False),
    ("genome_spot", "a~b", "ph", 0.30, False),
]
df = pl.DataFrame({"feature_type": [r[0] for r in rows], "sub_type": [r[1] for r in rows], "target": [r[2] for r in rows], "model": "rf",
                   "aggregate": "x", "weight": "y", "logo_r2": 0.5, "score": [r[3] for r in rows], "test_r2": [r[3] for r in rows], "excluded_degenerate": [r[4] for r in rows]})
d = tempfile.mkdtemp()
df.write_csv(f"{d}/scores.csv")
run_script("select_models.py", input=dict(scores=f"{d}/scores.csv"),
           output=dict(best_strategy=f"{d}/best.csv", top_models=f"{d}/top.csv", top_by_group=f"{d}/groups.csv", model_types=f"{d}/types.csv"),
           params=dict(exclude_feature_types=[], model_groups={"taxonomy": ["rank_relabund"]}))
top = pl.read_csv(f"{d}/top.csv").sort("target")
t = {r["target"]: (r["feature_type"], r["sub_type"]) for r in top.iter_rows(named=True)}
assert t["temp"] == ("genome_spot", "a~b"), t                  # the degenerate genus model (0.70) is never chosen; genome_spot (0.60) beats family (0.55)
assert t["ph"] == ("rank_relabund", "genus"), t
g = {(r["target"], r["model_group"]): (r["feature_type"], r["sub_type"]) for r in pl.read_csv(f"{d}/groups.csv").iter_rows(named=True)}
assert g[("temp", "taxonomy")] == ("rank_relabund", "family"), g
assert g[("temp", "genome")] == ("genome_spot", "a~b"), g
assert g[("ph", "genome")] == ("genome_spot", "a~b") and g[("ph", "taxonomy")] == ("rank_relabund", "genus"), g
best = pl.read_csv(f"{d}/best.csv")
assert not ((best["feature_type"] == "rank_relabund") & (best["sub_type"] == "genus") & (best["target"] == "temp")).any()
types = pl.read_csv(f"{d}/types.csv")
assert set(types.columns) >= {"target", "model", "n_feature_sets", "mean_score", "wins"}, types.columns
# two model types on one feature set: the better one wins
rows2 = rows + [("genome_spot", "a~b", "temp", 0.65, False)]
df2 = pl.DataFrame({"feature_type": [r[0] for r in rows2], "sub_type": [r[1] for r in rows2], "target": [r[2] for r in rows2],
                    "model": ["rf"] * len(rows) + ["ridge"], "aggregate": "x", "weight": "y", "logo_r2": 0.5, "score": [r[3] for r in rows2],
                    "test_r2": [r[3] for r in rows2], "excluded_degenerate": [r[4] for r in rows2]})
df2.write_csv(f"{d}/scores2.csv")
run_script("select_models.py", input=dict(scores=f"{d}/scores2.csv"),
           output=dict(best_strategy=f"{d}/best2.csv", top_models=f"{d}/top2.csv", top_by_group=f"{d}/groups2.csv", model_types=f"{d}/types2.csv"),
           params=dict(exclude_feature_types=[], model_groups={"taxonomy": ["rank_relabund"]}))
t2 = {r["model"]: r for r in pl.read_csv(f"{d}/types2.csv").filter(pl.col("target") == "temp").iter_rows(named=True)}
assert t2["ridge"]["wins"] == 1 and t2["rf"]["wins"] == 0, t2          # ridge beats rf on the one feature set that has both
print("ok test_select_models")
