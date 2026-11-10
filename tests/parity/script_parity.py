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


def parity_logo():
    """Old logo.py vs the thin script. LOGO is deterministic and must agree exactly; LOGI uses the same holdout rows (pinned to what the old
    script chose) so the cross-validation inside each group must agree too."""
    tmp = Path(tempfile.mkdtemp(prefix="parity_logo_"))
    rng = np.random.default_rng(1)
    n, p = 420, 6
    X = rng.normal(size=(n, p))
    acc = [f"S{i}" for i in range(n)]
    eco = [f"eco{i // 70}" for i in range(n)]            # 6 ecoregions of 70 samples
    bp = [f"bp{i // 7}" for i in range(n)]               # 10 bioprojects per ecoregion
    y = rng.permutation(np.linspace(0, 10, n)) * 0 + (2 * X[:, 0] - X[:, 1] + np.linspace(0, 8, n)[rng.permutation(n)])
    pl.DataFrame({**{f"f{i}": X[:, i] for i in range(p)}, "target": y, "acc": acc}).write_csv(tmp / "train.csv")
    pl.DataFrame({"acc": acc, "ecoregion": eco, "bioproject": bp, "label~oxy": y}).write_csv(tmp / "meta.csv")
    (tmp / "best.yaml").write_text(yaml.safe_dump({"model__alpha": 1.0}))

    mt = tmp / "model_training" / "scripts" / "training"
    dw = tmp / "data_wrangling" / "scripts"
    mt.mkdir(parents=True)
    dw.mkdir(parents=True)
    old = git_show("model_training/scripts/training/logo.py", mt / "logo.py")
    git_show("model_training/scripts/training/model_zoo.py", mt / "model_zoo.py")
    git_show("data_wrangling/scripts/split_data.py", dw / "split_data.py")
    (dw / "log_config.py").write_text("import logging\ndef configure_logger(name=None):\n    return logging.getLogger(name or 'x')\n")
    new = REPO / "model_training/scripts/training/logo.py"

    def sm(tag):
        out = tmp / tag
        out.mkdir(exist_ok=True)
        names = ["predictions", "metrics", "importances", "logi_predictions", "logi_metrics", "logi_importances", "logi_holdout_predictions", "logi_holdout_metrics"]
        return types.SimpleNamespace(
            input=Named(best_params=str(tmp / "best.yaml"), data=str(tmp / "train.csv"), test_data=str(tmp / "train.csv")),
            output=Named({k: str(out / f"{k}.csv") for k in names}),
            params=Named(metadata=str(tmp / "meta.csv"), group_factor="ecoregion", mpl_style="default"),
            wildcards=Named(feature_type="tax", sub_type="genus", target="oxy", model="ridge", group_factor="ecoregion"),
            threads=1, config={}, resources=Named(),
        )

    a, b = sm("old"), sm("new")
    sys.path.insert(0, str(dw))
    run_script(old, a, [mt, dw])
    old_hold = pl.read_csv(a.output["logi_holdout_predictions"])
    hold_by_group = {g: set(old_hold.filter(pl.col("group") == g)["acc"]) for g in old_hold["group"].unique()}
    old_method = {g: m for g, m in old_hold.group_by("group").agg(pl.col("split_method").first()).iter_rows()}
    ok = True

    # LOGO through the thin script
    run_script(new, b)
    lo_a, lo_b = pl.read_csv(a.output["predictions"]).sort("acc"), pl.read_csv(b.output["predictions"]).sort("acc")
    logo_pred = lo_a.columns == lo_b.columns and np.allclose(lo_a["pred"].to_numpy(), lo_b["pred"].to_numpy(), atol=1e-10) and lo_a["group"].to_list() == lo_b["group"].to_list()
    ma, mb = pl.read_csv(a.output["metrics"]), pl.read_csv(b.output["metrics"])
    logo_metrics = ma.columns == mb.columns and all(np.isclose(ma[c][0], mb[c][0], rtol=1e-9) for c in ("mse", "r2", "q2", "pcc", "pval")) and ma["n_samples"][0] == mb["n_samples"][0] and ma["feature"][0] == mb["feature"][0]
    ia, ib = pl.read_csv(a.output["importances"]), pl.read_csv(b.output["importances"])
    logo_imp = ia.columns == ib.columns and ia.sort("feature")["importance"].to_numpy().round(10).tolist() == ib.sort("feature")["importance"].to_numpy().round(10).tolist()
    print(f"LOGO: predictions equal {logo_pred}; metrics equal {logo_metrics}; importances equal {logo_imp}")
    ok &= logo_pred and logo_metrics and logo_imp

    # LOGI with the old script's holdout rows pinned
    from microbiome_ml import steps

    def pinned(y, sub, test_size=0.2, seed=42, samples=None, **kw):
        g = next(k for k, v in hold_by_group.items() if v & set(samples))
        is_test = np.array([s in hold_by_group[g] for s in samples])
        return np.where(~is_test)[0], np.where(is_test)[0], old_method[g], is_test.mean()

    out = tmp / "pinned"
    out.mkdir()
    f = {k: out / f"{k}.csv" for k in ["p", "m", "i", "hp", "hm"]}
    steps.logi_table(tmp / "train.csv", tmp / "meta.csv", "ridge", tmp / "best.yaml", "ecoregion", f["p"], f["m"], f["i"], f["hp"], f["hm"],
                     feature_label="tax/genus", target_label="oxy", holdout_fn=pinned)
    la, lb = pl.read_csv(a.output["logi_metrics"]).sort("group"), pl.read_csv(f["m"]).sort("group")
    ha, hb = pl.read_csv(a.output["logi_holdout_metrics"]).sort("group"), pl.read_csv(f["hm"]).sort("group")
    cols_ok = la.columns == lb.columns and ha.columns == hb.columns
    num = ("mse", "r2", "q2", "pcc", "pval")
    cv_ok = all(np.allclose(la[c].to_numpy(), lb[c].to_numpy(), rtol=1e-9, equal_nan=True) for c in num) and la["n_samples"].to_list() == lb["n_samples"].to_list()
    ho_ok = all(np.allclose(ha[c].to_numpy(), hb[c].to_numpy(), rtol=1e-9, equal_nan=True) for c in num) and ha["n_samples"].to_list() == hb["n_samples"].to_list()
    com_ok = ha["comment"].to_list() == hb["comment"].to_list() and la["comment"].to_list() == lb["comment"].to_list()
    pa, pb = pl.read_csv(a.output["logi_predictions"]).sort("acc"), pl.read_csv(f["p"]).sort("acc")
    pred_ok = pa.columns == pb.columns and np.allclose(pa["pred"].to_numpy(), pb["pred"].to_numpy(), atol=1e-10)
    xa, xb = pl.read_csv(a.output["logi_importances"]), pl.read_csv(f["i"])
    imp_ok = xa.columns == xb.columns and np.isclose(xa["importance"].sum(), xb["importance"].sum())
    hpa, hpb = pl.read_csv(a.output["logi_holdout_predictions"]).sort("acc"), pl.read_csv(f["hp"]).sort("acc")
    hp_ok = hpa.columns == hpb.columns and np.allclose(hpa["pred"].to_numpy(), hpb["pred"].to_numpy(), atol=1e-10)
    print(f"LOGI (same holdout rows): columns {cols_ok}; cv metrics {cv_ok}; holdout metrics {ho_ok}; comments {com_ok}; cv predictions {pred_ok}; holdout predictions {hp_ok}; importances {imp_ok}")
    ok &= cols_ok and cv_ok and ho_ok and com_ok and pred_ok and hp_ok and imp_ok
    print("LOGO/LOGI PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


def parity_figs():
    """Old vs new visualisation scripts (visualisation, _logo, _logi, pca_plot, feature_importance) on the same inputs: images pixel-identical,
    importance table equal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import pickle

    from sklearn.ensemble import RandomForestRegressor

    tmp = Path(tempfile.mkdtemp(prefix="parity_figs_"))
    rng = np.random.default_rng(0)
    n, p = 500, 8
    acc = [f"S{i}" for i in range(n)]
    X = rng.normal(size=(n, p))
    y = 3 * X[:, 0] - X[:, 1] + rng.normal(0, 1, n) + 15
    pred = 0.8 * y + rng.normal(3, 1.5, n)
    eco = np.array([f"eco{g}" for g in rng.integers(0, 7, n)])
    pl.DataFrame({"acc": acc, "real": y, "pred": pred}).write_csv(tmp / "cv.csv")
    pl.DataFrame({"acc": acc[:120], "real": y[:120], "pred": pred[:120] + rng.normal(0, 1, 120)}).write_csv(tmp / "test.csv")
    pl.DataFrame({"acc": acc, "group": eco, "real": y, "pred": pred}).write_csv(tmp / "logo.csv")
    pl.DataFrame({"acc": acc, "group": eco, "real": y, "pred": pred}).write_csv(tmp / "logi_cv.csv")
    pl.DataFrame({"acc": acc[:200], "group": eco[:200], "real": y[:200], "pred": pred[:200] + 0.5, "split_method": ["bioproject_grouped"] * 200}).write_csv(tmp / "logi_ho.csv")
    feats = {f"d__Bacteria;p__Phylum{i}": X[:, i] for i in range(p)}
    pl.DataFrame({**{k: v[:380] for k, v in feats.items()}, "target": y[:380], "acc": acc[:380]}).write_csv(tmp / "train.csv")
    pl.DataFrame({**{k: v[380:] for k, v in feats.items()}, "target": y[380:], "acc": acc[380:]}).write_csv(tmp / "test_sel.csv")
    meta = pl.DataFrame({"acc": acc, "domain": rng.choice(["marine", "terrestrial"], n), "ecoregion": eco, "bioproject": [f"bp{i // 9}" for i in range(n)]})
    meta.write_csv(tmp / "meta.csv")
    model = RandomForestRegressor(30, random_state=0).fit(pl.read_csv(tmp / "train.csv").drop("target", "acc").to_numpy(), y[:380])
    pickle.dump(model, open(tmp / "model.pkl", "wb"))

    old_dir = tmp / "old"
    old_dir.mkdir()
    for f in ("visualisation_functions.py", "visualisation.py", "visualisation_logo.py", "visualisation_logi.py", "pca_plot.py", "feature_importance.py"):
        git_show(f"model_training/scripts/analysis/{f}", old_dir / f)
    git_show("model_training/scripts/training/model_zoo.py", old_dir / "model_zoo.py")
    AN = REPO / "model_training/scripts/analysis"
    pca_cfg = dict(n_components=2, scale=True, top_n_groups=4, legend_max_levels=12, other_color="lightgrey", clip_percentile=0.5)

    cases = {
        "visualisation": dict(
            input=Named(data=str(tmp / "cv.csv"), validation=str(tmp / "test.csv"), metadata=str(tmp / "meta.csv"), mpl_style="default"),
            params=Named(c_factor="domain", mpl_style="default"), wildcards=Named(model="rf", feature_type="tax", sub_type="genus", target="temp", style="duo_tone")),
        "visualisation_logo": dict(
            input=Named(data=str(tmp / "logo.csv"), metadata=str(tmp / "meta.csv")), params=Named(c_factor="ecoregion", style="default"),
            wildcards=Named(model="rf", feature_type="tax", sub_type="genus", target="temp", group_factor="ecoregion")),
        "visualisation_logi": dict(
            input=Named(cv_data=str(tmp / "logi_cv.csv"), holdout_data=str(tmp / "logi_ho.csv"), metadata=str(tmp / "meta.csv")), params=Named(c_factor="ecoregion", mpl_style="default"),
            wildcards=Named(model="rf", feature_type="tax", sub_type="genus", target="temp", group_factor="ecoregion")),
        "pca_plot": dict(
            input=Named(train=str(tmp / "train.csv"), test=str(tmp / "test_sel.csv"), metadata=str(tmp / "meta.csv")),
            params=Named(group_factors=["domain", "ecoregion", "bioproject"], pca_cfg=pca_cfg, mpl_style="default"),
            wildcards=Named(feature_type="rank_relabund", sub_type="genus", target="temp")),
        "feature_importance": dict(
            input=Named(data=str(tmp / "train.csv"), model=str(tmp / "model.pkl")), params=Named(mpl_style="default"),
            wildcards=Named(model="rf", feature_type="rank_relabund", sub_type="genus", target="temp")),
    }
    ok = True
    for name, c in cases.items():
        outs = {}
        for tag, path in (("old", old_dir / f"{name}.py"), ("new", AN / f"{name}.py")):
            d = tmp / tag / name
            d.mkdir(parents=True, exist_ok=True)
            if name == "visualisation_logi":
                output = Named(image=str(d / "images"))
            elif name == "feature_importance":
                output = Named(image=str(d / "i.png"), csv=str(d / "i.csv"))
            else:
                output = Named(image=str(d / "i.png"))
            sm = types.SimpleNamespace(input=c["input"], params=c["params"], wildcards=c["wildcards"], output=output, threads=1, config={}, resources=Named())
            run_script(path, sm, [old_dir] if tag == "old" else [])
            outs[tag] = output
        if name == "visualisation_logi":
            a_files = sorted(Path(outs["old"]["image"]).glob("*.png"))
            b_files = sorted(Path(outs["new"]["image"]).glob("*.png"))
            good = [f.name for f in a_files] == [f.name for f in b_files] and len(a_files) > 0 and all(
                np.array_equal(mpimg.imread(a), mpimg.imread(b)) for a, b in zip(a_files, b_files))
            msg = f"{len(a_files)} images"
        else:
            xa, xb = mpimg.imread(outs["old"]["image"]), mpimg.imread(outs["new"]["image"])
            good = xa.shape == xb.shape and np.array_equal(xa, xb)
            msg = f"shape {xa.shape}" + ("" if good else f", max diff {np.abs(xa.astype(float) - xb.astype(float)).max():.3g}" if xa.shape == xb.shape else f" vs {xb.shape}")
            if name == "feature_importance":
                ta, tb = pl.read_csv(outs["old"]["csv"]), pl.read_csv(outs["new"]["csv"])
                tab = ta.columns == tb.columns and ta.equals(tb)
                msg += f"; table equal {tab}"
                good &= tab
        ok &= good
        print(f"{name:20s} {'IDENTICAL' if good else 'DIFFERENT'}  ({msg})", flush=True)
    print("FIGURE SCRIPTS PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


def parity_swf():
    """Old vs new sample_wise_features.py (wide Parquet table and long annotation table) and kegg.py on small synthetic inputs."""
    tmp = Path(tempfile.mkdtemp(prefix="parity_swf_"))
    rng = np.random.default_rng(0)
    n_gen, n_feat = 60, 7
    taxa = [f"d__A;p__P;c__C;o__O;f__F;g__G;s__sp{i}" for i in range(n_gen)]
    amap = pl.DataFrame({"acc": [f"G{i}" for i in range(n_gen)], "taxonomy": taxa})
    amap.write_csv(tmp / "map.csv")
    prof = []
    for s in range(40):
        picks = rng.choice(n_gen, size=int(rng.integers(3, 15)), replace=False)
        rel = rng.random(len(picks)) + 0.02
        rel = rel / rel.sum()
        prof += [(f"S{s}", taxa[i], float(r)) for i, r in zip(picks, rel)]
    pl.DataFrame(prof, schema=["sample", "taxonomy", "relabund"], orient="row").write_csv(tmp / "rel.csv")
    wide = pl.DataFrame({"acc": amap["acc"]} | {f"f{j}": np.where(rng.random(n_gen) < 0.3, 0.0, rng.gamma(2.0, 2.0, n_gen)) for j in range(n_feat)})
    wide.write_csv(tmp / "wide.csv")
    rows = [(f"G{g}", f"K{j}", int(rng.integers(1, 6))) for g in range(n_gen) for j in range(12) if rng.random() < 0.4]
    pl.DataFrame(rows, schema=["acc", "KEGG", "count"], orient="row").write_csv(tmp / "long.csv")
    # kegg.py inputs
    pl.DataFrame({"acc": [f"S{s}" for s in range(40)]}).write_csv(tmp / "samples.csv")
    (tmp / "tax.tsv").write_text("".join(f"{a}\t{t}\n" for a, t in amap.iter_rows()))
    (tmp / "mod").write_text("".join(f"md:M{m}\tko:K{j}\n" for m in range(4) for j in rng.choice(12, 4, replace=False)))
    (tmp / "path").write_text("".join(f"path:map{m}\tko:K{j}\n" for m in range(3) for j in rng.choice(12, 5, replace=False)) + "path:ko1\tko:K1\n")

    dw = tmp / "old_src"
    dw.mkdir()
    old_swf = git_show("data_wrangling/scripts/sample_wise_features.py", dw / "sample_wise_features.py")
    old_kegg = git_show("data_wrangling/scripts/kegg.py", dw / "kegg.py")
    git_show("data_wrangling/scripts/species_tables.py", dw / "species_tables.py")
    new_swf = REPO / "data_wrangling/scripts/sample_wise_features.py"
    new_kegg = REPO / "data_wrangling/scripts/kegg.py"

    def sm_swf(tag, species, method, weight, feature_col):
        out = tmp / tag
        out.mkdir(exist_ok=True)
        return types.SimpleNamespace(
            input=Named(relabund=str(tmp / "rel.csv"), tax_acc_map=str(tmp / "map.csv"), species_wise_features=str(species)),
            params=Named(aggregation_method=[method], weighting_strategy=[weight], uncommon_feature_cutoff=0.05, feature_col=feature_col),
            output=Named(output=str(out / "o.csv")), wildcards=Named(), threads=1, config={}, resources=Named(),
        )

    ok = True
    for label, species, fcol, combos in [
        ("wide", tmp / "wide.csv", None, [("arithmetic_mean", "abundance"), ("geometric_mean", "sqrt_abundance"), ("harmonic_mean", "none"), ("median", "none")]),
        ("long", tmp / "long.csv", "KEGG", [("arithmetic_mean", "abundance"), ("geometric_mean", "abundance"), ("harmonic_mean", "sqrt_abundance"), ("median", "none")]),
    ]:
        for method, weight in combos:
            a, b = sm_swf("old", species, method, weight, fcol), sm_swf("new", species, method, weight, fcol)
            run_script(old_swf, a, [dw])
            run_script(new_swf, b)
            x, y = pl.read_csv(a.output["output"]).sort("acc"), pl.read_csv(b.output["output"]).sort("acc")
            same = x["acc"].to_list() == y["acc"].to_list() and sorted(x.columns) == sorted(y.columns)
            cols = [c for c in x.columns if c != "acc"]
            d = np.abs(x.select(cols).to_numpy() - y.select(cols).to_numpy()).max() if same else float("nan")
            good = same and d < 1e-9
            ok &= good
            print(f"[{label}] {method:16s} {weight:15s} samples/columns equal {same}; max|diff| {d:.2g}  {'OK' if good else 'DIFF'}")

    def sm_kegg(tag):
        out = tmp / tag
        out.mkdir(exist_ok=True)
        return types.SimpleNamespace(
            input=Named(filtered_samples=str(tmp / "samples.csv"), relabund=str(tmp / "rel.csv"), globdb_taxonomy=str(tmp / "tax.tsv"),
                        kegg=str(tmp / "long.csv"), kegg_modules=str(tmp / "mod"), kegg_pathways=str(tmp / "path")),
            output=Named(module_output=str(out / "m.csv"), pathway_output=str(out / "p.csv")),
            params=Named(), wildcards=Named(), threads=1, config={}, resources=Named(),
        )

    a, b = sm_kegg("kold"), sm_kegg("knew")
    run_script(old_kegg, a, [dw])
    run_script(new_kegg, b)
    for key in ("module_output", "pathway_output"):
        x, y = pl.read_csv(a.output[key]).sort("acc"), pl.read_csv(b.output[key]).sort("acc")
        same = x["acc"].to_list() == y["acc"].to_list() and sorted(x.columns) == sorted(y.columns)
        cols = [c for c in x.columns if c != "acc"]
        d = np.abs(x.select(cols).to_numpy() - y.select(cols).to_numpy()).max() if same else float("nan")
        good = same and d < 1e-12
        ok &= good
        print(f"[kegg] {key:14s} samples {x.height}, features {len(cols)}; equal {same}; max|diff| {d:.2g}  {'OK' if good else 'DIFF'}")
    print("SWF/KEGG PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "cv"
    sys.exit(0 if {"cv": parity_cv, "select": parity_select, "logo": parity_logo, "swf": parity_swf, "figs": parity_figs}[which]() else 1)
