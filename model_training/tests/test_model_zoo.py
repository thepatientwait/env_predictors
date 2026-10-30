"""model_zoo: every model type builds, fits, takes its hyperparameters and gives importances that sum to 1; the copies agree.
Run: .pixi/envs/train/bin/python tests/test_model_zoo.py  (from model_training/)"""
import os
import sys
import warnings

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "training"))
import model_zoo as z  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
X = rng.normal(size=(120, 6)) * np.array([1e-6, 1, 1e5, 1, 1, 1])      # wildly different scales
X[3, 1] = np.nan                                                        # linear models must impute
y = np.nan_to_num(X[:, 1]) * 2 + np.nan_to_num(X[:, 2]) / 1e5 + rng.normal(scale=0.1, size=120)
H = yaml.safe_load(open(os.path.join(HERE, "..", "hyperparameters.yaml")))

for name in z.MODEL_SPECS:
    assert name in H, f"no hyperparameters.yaml block for {name}"
    est = z.build(name)
    grid = z.prefix_params(name, {k: v[0] for k, v in H[name].items()})
    est.set_params(**grid)
    if name in ("rf", "gb"):
        est.set_params(n_estimators=20)
        assert not z.is_scaled(name) and "model__" not in "".join(grid)
    else:
        assert z.is_scaled(name) and all(k.startswith("model__") for k in grid), grid
    z_has_trees = z.has_trees(est)
    assert z_has_trees == (name == "rf"), name
    est.fit(np.nan_to_num(X) if name in ("rf", "gb") else X, y)
    pred = est.predict(np.nan_to_num(X) if name in ("rf", "gb") else X)
    imp = z.feature_importance(est)
    assert imp.shape == (6,) and abs(imp.sum() - 1) < 1e-9, (name, imp)
    if name in ("ridge", "en"):
        assert imp[[1, 2]].sum() > 0.7, (name, imp)                   # the two informative features dominate despite the scales
    w = np.ones(len(y))
    z.fit_weighted(est, np.nan_to_num(X) if name in ("rf", "gb") else X, y, w if name not in ("mlp",) else None)
    print("ok", name, "r2 %.2f" % (1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()))

assert z.prefix_params("ridge", {"alpha": [1]}) == {"model__alpha": [1]}
assert z.prefix_params("rf", {"n_estimators": [1]}) == {"n_estimators": [1]}
a = open(os.path.join(HERE, "..", "scripts", "training", "model_zoo.py")).read()
for other in (os.path.join(HERE, "..", "scripts", "analysis", "model_zoo.py"), os.path.join(HERE, "..", "scripts", "gridded", "model_zoo.py"), os.path.join(HERE, "..", "..", "downstream_analysis", "scripts", "common", "model_zoo.py")):
    assert open(other).read() == a, f"{other} must be a copy of scripts/training/model_zoo.py"
print("ok test_model_zoo")
