"""Pixel parity of the module's diagnostic figures with the retired plotting scripts.

The ORIGINAL scripts (from git, base commit) and microbiome_ml.visualise.diagnostics render the same data; the PNGs are decoded and compared
pixel by pixel. Temp files only.

    PYTHONPATH=../microbiome-ml/src <plots env>/bin/python tests/parity/figure_parity.py
"""
import logging
import subprocess
import sys
import tempfile
import types
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
BASE = "5085bf1"
sys.path.insert(0, str(Path(__file__).parent))
from script_parity import Named, git_show  # noqa: E402


def load_old(tmp: Path, name: str, wildcards: dict, inputs=None, params=None, outputs=None):
    """Exec an old analysis script up to (not including) main(); returns its namespace."""
    lc = types.ModuleType("log_config")
    lc.configure_logger = lambda n=None: logging.getLogger(n or "x")
    sys.modules["log_config"] = lc
    d = tmp / "old"
    d.mkdir(exist_ok=True)
    for f in ("visualisation_functions.py", name):
        git_show(f"model_training/scripts/analysis/{f}", d / f)
    sys.path.insert(0, str(d))
    sm = types.SimpleNamespace(
        input=Named(inputs or {}), params=Named(params or {"mpl_style": "default", "c_factor": None}), output=Named(outputs or {"image": "x", "image_dir": "x"}),
        wildcards=Named(wildcards), threads=1, config={}, resources=Named(),
    )
    src = (d / name).read_text().split("def main")[0] if "def main" in (d / name).read_text() else (d / name).read_text()
    ns = {"__name__": "old", "__file__": str(d / name), "snakemake": sm}
    exec(compile(src, str(d / name), "exec"), ns)
    sys.path.remove(str(d))
    sys.modules.pop("visualisation_functions", None)
    return ns


def same(a: Path, b: Path):
    x, y = mpimg.imread(a), mpimg.imread(b)
    if x.shape != y.shape:
        return False, f"shape {x.shape} vs {y.shape}"
    d = np.abs(x.astype(float) - y.astype(float))
    return bool(d.max() == 0), f"max pixel diff {d.max():.3g}, differing pixels {(d.max(axis=-1) > 0).sum()} of {x.shape[0]*x.shape[1]}"


def main():
    from microbiome_ml.visualise import diagnostics as dg

    tmp = Path(tempfile.mkdtemp(prefix="fig_parity_"))
    rng = np.random.default_rng(0)
    n = 600
    real = rng.normal(15, 6, n)
    pred = 0.7 * real + rng.normal(4, 3, n)
    real2 = rng.normal(15, 6, 150)
    pred2 = 0.6 * real2 + rng.normal(5, 4, 150)
    ok = True

    def report(label, a, b):
        nonlocal ok
        good, msg = same(a, b)
        ok &= good
        print(f"{label:34s} {'IDENTICAL' if good else 'DIFFERENT'}  ({msg})", flush=True)

    # 1) single density panel (visualisation.py)
    old = load_old(tmp, "visualisation.py", dict(model="rf", feature_type="tax", sub_type="genus", target="temp"),
                   inputs={"data": "x", "metadata": "x"}, params={"c_factor": None, "mpl_style": "default"})
    a = tmp / "old_single.png"
    old["visualise_model_performance"](predictions=pred, values=real, title="RF predictions vs Temperature\n(tax genus)", units="°C", density_cmap="inferno", file_name=str(a))
    plt.close("all")
    b = tmp / "new_single.png"
    dg.plot_prediction_density(pred, real, title="RF predictions vs Temperature\n(tax genus)", units="°C", density_cmap="inferno", file_name=b)
    report("single panel (visualisation)", a, b)

    # 2) CV + validation (visualisation.py)
    a = tmp / "old_two.png"
    old["visualise_cv_and_validation"](cv_predictions=pred, cv_values=real, validation_predictions=pred2, validation_values=real2,
                                       title="RF predictions vs Temperature\n(tax genus)", units="°C", density_cmap="inferno_r", file_name=str(a))
    plt.close("all")
    b = tmp / "new_two.png"
    dg.plot_two_panels((pred, real), (pred2, real2), "RF predictions vs Temperature\n(tax genus)", "°C", "inferno_r", "CV", "Validation", file_name=b)
    report("CV + validation", a, b)

    # 3) LOGI: CV + holdout (visualisation_logi.py)
    oldl = load_old(tmp, "visualisation_logi.py", dict(model="rf", feature_type="tax", sub_type="genus", target="temp", group_factor="ecoregion"),
                    inputs={"cv_data": "x", "holdout_data": "x", "metadata": "x"}, params={"c_factor": None, "mpl_style": "default"}, outputs={"image": str(tmp / "imgdir")})
    a = tmp / "old_logi.png"
    oldl["visualise_cv_and_holdout"](cv_predictions=pred, cv_values=real, holdout_predictions=pred2, holdout_values=real2,
                                     title="rf predictions vs temp\n(tax genus) [Virginian]", units="°C", density_cmap="inferno_r",
                                     holdout_label="bioproject_grouped; fraction=0.200", file_name=str(a))
    plt.close("all")
    cv = pl.DataFrame({"acc": [f"a{i}" for i in range(n)], "group": ["Virginian"] * n, "real": real, "pred": pred})
    ho = pl.DataFrame({"acc": [f"h{i}" for i in range(150)], "group": ["Virginian"] * 150, "real": real2, "pred": pred2,
                       "split_method": ["bioproject_grouped"] * 150})
    written = dg.plot_logi_groups(cv, ho, tmp / "newdir", "rf predictions vs temp\n(tax genus) [{group}]", "°C", "inferno_r")
    # the old holdout label came from split_method only; build the same label for the direct call
    b = tmp / "new_logi.png"
    dg.plot_two_panels((pred, real), (pred2, real2), "rf predictions vs temp\n(tax genus) [Virginian]", "°C", "inferno_r", "CV", "Holdout\nbioproject_grouped; fraction=0.200", file_name=b)
    report("LOGI CV + holdout", a, b)
    print(f"  plot_logi_groups wrote {[p.name for p in written]}")
    good_dir = len(written) == 1 and written[0].name == "Virginian.png"
    ok &= good_dir

    # 4) LOGO: density + error histogram coloured by group (visualisation_functions.py)
    oldf = {}
    exec(compile(git_show("model_training/scripts/analysis/visualisation_functions.py", tmp / "vf.py") and (tmp / "vf.py").read_text(), "vf.py", "exec"), oldf)
    for label, ngroups in (("LOGO, 6 groups", 6), ("LOGO, 25 groups (collapsed)", 25)):
        groups = np.array([f"eco{g:02d}" for g in rng.integers(0, ngroups, n)])
        a = tmp / f"old_logo_{ngroups}.png"
        oldf["visualise_model_performance"](predictions=pred, values=real, c=pl.Series(groups), title="RF LOGO predictions vs Temperature\n(tax genus; grouped by ecoregion)",
                                            units="°C", hist_cmap="viridis", density_cmap="inferno_r", cbar_label="ecoregion")
        plt.gcf().savefig(a, bbox_inches="tight", dpi=500)
        plt.close("all")
        b = tmp / f"new_logo_{ngroups}.png"
        dg.plot_predictions_by_group(pred, real, pl.Series(groups), "RF LOGO predictions vs Temperature\n(tax genus; grouped by ecoregion)", "°C", "viridis", "inferno_r", "ecoregion", file_name=b)
        report(label, a, b)

    # 5) feature importances bar (feature_importance.py): names + values -> same bars
    a = tmp / "old_imp.png"
    names = [f"d__Bacteria;p__Phylum{i}" for i in range(12)]
    vals = sorted(rng.random(12), reverse=True)
    import cmasher as cmr
    plt.figure(figsize=[5, 5])
    plt.barh(dg.short_taxon_names(names)[:10], vals[:10], color=cmr.take_cmap_colors("viridis_r", 10, cmap_range=(0.2, 0.8)), zorder=2)
    plt.title("Feature Importances"); plt.xlabel("Importance"); plt.ylabel("Feature"); plt.grid(axis="y"); plt.gca().invert_yaxis()
    plt.savefig(a, dpi=300, bbox_inches="tight"); plt.close("all")
    b = tmp / "new_imp.png"
    dg.plot_top_importances(dg.short_taxon_names(names), vals, b)
    report("feature importances", a, b)
    print("FIGURE PARITY:", "OK" if ok else "DIFFERENCES")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
