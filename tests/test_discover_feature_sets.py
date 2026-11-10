"""discover_feature_sets skips retired sample-wise tables left on disk by older runs. Run: python tests/test_discover_feature_sets.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import RETIRED_SUB_TYPES, discover_feature_sets  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for ft in ("kegg", "eggnog"):
        (root / ft).mkdir()
        for sub in ("arithmetic_mean~none", "arithmetic_mean~abundance", "median~none", "median~abundance", "median~sqrt_abundance",
                    "presence_absence~none", "presence_absence~abundance", "max_abundance~abundance"):
            (root / ft / f"{sub}.csv").write_text("acc\n")
    (root / "rank_relabund").mkdir()
    (root / "rank_relabund" / "genus.csv").write_text("acc\n")

    found = discover_feature_sets(root)
    subs = {s for _, s in found}
    assert subs == {"arithmetic_mean~none", "arithmetic_mean~abundance", "median~none", "max_abundance~abundance", "genus"}, subs
    assert len(found) == 2 * 4 + 1, found
    # the old behaviour is still available
    assert len(discover_feature_sets(root, exclude=())) == 2 * 8 + 1
    # a retired table cannot be selected by name either (unless exclusion is switched off)
    try:
        discover_feature_sets(root, {"kegg": "median~abundance"})
        raise AssertionError("a retired table was selectable")
    except ValueError:
        pass
    assert discover_feature_sets(root, {"kegg": "median~abundance"}, exclude=()) == [("kegg", "median~abundance")]
    assert discover_feature_sets(root, {"kegg": "median~none"}) == [("kegg", "median~none")]
    assert "presence_absence~*" in RETIRED_SUB_TYPES
print("discover_feature_sets: OK")
