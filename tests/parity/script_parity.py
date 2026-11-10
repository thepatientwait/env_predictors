"""Parity of the thin rule scripts against the scripts they replace.

Runs the ORIGINAL script (from git, base commit) and the NEW thin script with the same stub ``snakemake`` object on the same small inputs and
compares their outputs. Nothing outside a temp directory is touched.

    # cv_grid_search (train env: needs pandas, which the old script imports)
    PYTHONPATH=../microbiome-ml/src <train env>/bin/python tests/parity/script_parity.py cv
    # feature_selection (selection env: needs boruta)
    PYTHONPATH=../microbiome-ml/src <selection env>/bin/python tests/parity/script_parity.py select
"""

import logging
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import polars as pl
import yaml

REPO = Path(__file__).resolve().parents[2]
BASE = "5085bf1"  # the commit before the refactor


class Named(dict):
    """dict with attribute access, like snakemake's Namedlist."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def git_show(path: str, dest: Path) -> Path:
    out = subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    dest.write_text(out)
    return dest


def run_script(path: Path, sm: types.SimpleNamespace, extra_paths=()):
    lc = types.ModuleType("log_config")
    lc.configure_logger = lambda name=None: logging.getLogger(name or "x")
    sys.modules["log_config"] = lc
    for p in extra_paths:
        sys.path.insert(0, str(p))
    ns = {"__name__": "__main__", "__file__": str(path), "snakemake": sm}
    code = compile(path.read_text(), str(path), "exec")
    exec(code, ns)
    for p in extra_paths:
        sys.path.remove(str(p))
    sys.modules.pop("model_zoo", None)


def make_tables(tmp: Path, n=240, p=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.3, n)
    acc = [f"S{i}" for i in range(n)]
    cols = {f"f{i}": X[:, i] for i in range(p)}
    train = pl.DataFrame({**{k: v[:180] for k, v in cols.items()}, "target": y[:180], "acc": acc[:180]})
    test = pl.DataFrame({**{k: v[180:] for k, v in cols.items()}, "target": y[180:], "acc": acc[180:]})
    train.write_csv(tmp / "train.csv")
    test.write_csv(tmp / "test.csv")
    return X, y, acc


def parity_cv():
    tmp = Path(tempfile.mkdtemp(prefix="parity_cv_"))
    make_tables(tmp)
    old_dir = tmp / "old_src"
    old_dir.mkdir()
    old = git_show("model_training/scripts/training/cv_grid_search.py", old_dir / "cv_grid_search.py")
    git_show("model_training/scripts/training/model_zoo.py", old_dir / "model_zoo.py")
    new = REPO / "model_training/scripts/training/cv_grid_search.py"
    config = {"ridge": {"alpha": [0.1, 1.0, 10.0]}, "rf": {"n_estimators": [20], "max_features": [None]}}

    def sm(tag, model):
        out = tmp / tag
        out.mkdir(exist_ok=True)
        return types.SimpleNamespace(
            input=Named(data=str(tmp / "train.csv"), test_data=str(tmp / "test.csv")),
            output=Named(
                pickle=str(out / "m.pkl"), hyperparams=str(out / "p.yaml"), predictions=str(out / "cv.csv"),
                validation_results=str(out / "test.csv"), validation_metrics=str(out / "metrics.csv"),
            ),
            wildcards=Named(model=model, target="oxy", feature_type="tax", sub_type="genus"),
            threads=1, config=config, params=Named(), resources=Named(),
        )

    results = {}
    for model in ("ridge", "rf"):
        s_old, s_new = sm("old_" + model, model), sm("new_" + model, model)
        run_script(old, s_old, [old_dir])
        run_script(new, s_new)
        results[model] = (s_old, s_new)

    ok = True
    for model, (a, b) in results.items():
        pa = yaml.safe_load(open(a.output["hyperparams"]))
        pb = yaml.safe_load(open(b.output["hyperparams"]))
        ma, mb = pl.read_csv(a.output["validation_metrics"]), pl.read_csv(b.output["validation_metrics"])
        same_cols = ma.columns == mb.columns
        same_meta = ma.select("model", "feature", "target", "n_samples", "comment").equals(mb.select("model", "feature", "target", "n_samples", "comment"))
        cvp_a, cvp_b = pl.read_csv(a.output["predictions"]), pl.read_csv(b.output["predictions"])
        tp_a, tp_b = pl.read_csv(a.output["validation_results"]), pl.read_csv(b.output["validation_results"])
        print(f"[{model}] best params old={pa} new={pb}")
        print(f"[{model}] metrics columns equal: {same_cols}; label/size/comment equal: {same_meta}")
        print(f"[{model}] cv prediction columns {cvp_a.columns == cvp_b.columns}, same samples {sorted(cvp_a['acc']) == sorted(cvp_b['acc'])}; test columns {tp_a.columns == tp_b.columns}")
        print(f"[{model}] test r2 old={ma['r2'][0]:.4f} new={mb['r2'][0]:.4f}; test pval old={ma['pval'][0]:.3g} new={mb['pval'][0]:.3g}")
        ok &= same_cols and same_meta and cvp_a.columns == cvp_b.columns and tp_a.columns == tp_b.columns

    # exact equality for a deterministic model when the folds are the same (consecutive, shuffle=False)
    from microbiome_ml import steps

    out = tmp / "exact"
    out.mkdir()
    steps.fit_table_model(
        tmp / "train.csv", "ridge", config["ridge"], out / "m.pkl", out / "p.yaml", out / "cv.csv",
        test=tmp / "test.csv", out_test_predictions=out / "t.csv", out_test_metrics=out / "tm.csv",
        feature_label="tax/genus", target_label="oxy", shuffle=False,
    )
    a = results["ridge"][0]
    cv_equal = np.allclose(pl.read_csv(a.output["predictions"])["pred"].to_numpy(), pl.read_csv(out / "cv.csv")["pred"].to_numpy(), atol=1e-12)
    t_equal = np.allclose(pl.read_csv(a.output["validation_results"])["pred"].to_numpy(), pl.read_csv(out / "t.csv")["pred"].to_numpy(), atol=1e-12)
    p_equal = yaml.safe_load(open(a.output["hyperparams"])) == yaml.safe_load(open(out / "p.yaml"))
    m_equal = pl.read_csv(a.output["validation_metrics"]).equals(pl.read_csv(out / "tm.csv"))
    print(f"[ridge, shuffle=False] best params equal {p_equal}; out-of-fold predictions equal {cv_equal}; test predictions equal {t_equal}; metrics file equal {m_equal}")
    ok &= cv_equal and t_equal and p_equal and m_equal
    print("CV PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


def parity_select():
    tmp = Path(tempfile.mkdtemp(prefix="parity_sel_"))
    X, y, acc = make_tables(tmp, n=300)
    cols = {f"f{i}": X[:, i] for i in range(X.shape[1])}
    pl.DataFrame({"acc": acc, **cols}).write_csv(tmp / "features.csv")
    part = ["train"] * 220 + ["test"] * 80
    pl.DataFrame({"acc": acc, "label~oxy": y, "label~oxy_partition": part}).write_csv(tmp / "meta.csv")
    old_dir = tmp / "old_src"
    old_dir.mkdir()
    old = git_show("model_training/scripts/training/feature_selection.py", old_dir / "feature_selection.py")
    new = REPO / "model_training/scripts/training/feature_selection.py"

    def sm(tag):
        out = tmp / tag
        out.mkdir(exist_ok=True)
        return types.SimpleNamespace(
            input=Named(data=str(tmp / "features.csv")),
            output=Named(train=str(out / "train.csv"), test=str(out / "test.csv")),
            params=Named(metadata=str(tmp / "meta.csv")),
            wildcards=Named(feature_type="tax", sub_type="genus", target="oxy"),
            threads=2, config={}, resources=Named(),
        )

    a, b = sm("old"), sm("new")
    run_script(old, a)
    run_script(new, b)
    ta, tb = pl.read_csv(a.output["train"]), pl.read_csv(b.output["train"])
    sa, sb = pl.read_csv(a.output["test"]), pl.read_csv(b.output["test"])
    fa, fb = set(ta.columns[:-2]), set(tb.columns[:-2])
    print(f"column layout: old ends {ta.columns[-2:]}, new ends {tb.columns[-2:]}")
    print(f"same train accs {set(ta['acc']) == set(tb['acc'])} ({ta.height}); same test accs {set(sa['acc']) == set(sb['acc'])} ({sa.height})")
    print(f"selected old={sorted(fa)}\n         new={sorted(fb)}")
    ok = (
        ta.columns[-2:] == tb.columns[-2:] == ["target", "acc"]
        and set(ta["acc"]) == set(tb["acc"])
        and set(sa["acc"]) == set(sb["acc"])
        and {"f0", "f1"} <= fa and {"f0", "f1"} <= fb
        and ta.columns[:-2] == sa.columns[:-2] and tb.columns[:-2] == sb.columns[:-2]
    )
    print("SELECT PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "cv"
    sys.exit(0 if {"cv": parity_cv, "select": parity_select}[which]() else 1)
