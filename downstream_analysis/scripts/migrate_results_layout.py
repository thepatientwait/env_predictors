"""One-time move of existing results from the old layout to results/<analysis>/{tables,figures} (2026-10-30), so nothing is recomputed.

  python scripts/migrate_results_layout.py            # show what would move (dry run)
  python scripts/migrate_results_layout.py --apply    # move the files (modification times are kept; snakemake sees them as up to date)
  python scripts/migrate_results_layout.py --apply --reverse   # move them back

Run from downstream_analysis/. Plain python (needs pyyaml for the figure -> analysis map in config.yaml). Existing targets are never overwritten.
"""
import argparse
import os
import shutil
import sys

import yaml

CFG = yaml.safe_load(open("config.yaml"))["downstream_analysis"]
FIG_ANALYSIS = {name: analysis for analysis, names in CFG["figure_analysis"].items() for name in names}
R = "results"

TABLES = {  # old results/tables/<file> -> new directory
    **{f: "model_selection/tables" for f in ("inventory.csv", "test_metrics.csv", "cv_metrics.csv", "logo_metrics.csv", "model_scores.csv",
                                             "best_strategy.csv", "top_models.csv", "top_models_by_group.csv", "baselines.csv")},
    "conformal_coverage.csv": "conformal/tables", "conformal_bins.csv": "conformal/tables",
    **{f: "ogt/tables" for f in ("ogt_baselines.csv", "ogt_conformal.csv", "trait_correlations.csv")},
    "gridded_experiments.csv": "gridded/tables",
}


def plan():
    moves = []
    t = os.path.join(R, "tables")
    if os.path.isdir(t):
        for f in sorted(os.listdir(t)):
            if f == "publication":
                moves.append((os.path.join(t, f), os.path.join(R, "publication", "tables")))
            elif f in TABLES:
                moves.append((os.path.join(t, f), os.path.join(R, TABLES[f], f)))
            else:
                print(f"note: {os.path.join(t, f)} not in the mapping; left in place")
    for d in ("applicability", "ensemble", "group_models", "tail_models"):
        base = os.path.join(R, d)
        if os.path.isdir(base):
            for f in sorted(os.listdir(base)):
                if f not in ("tables", "figures"):
                    moves.append((os.path.join(base, f), os.path.join(base, "tables", f)))
    nb = os.path.join(R, "niche")
    if os.path.isdir(nb):
        for f in sorted(os.listdir(nb)):
            if f not in ("tables", "figures"):
                moves.append((os.path.join(nb, f), os.path.join(nb, "tables", f)))
    fb = os.path.join(R, "figures")
    if os.path.isdir(fb):
        for style in sorted(os.listdir(fb)):
            for f in sorted(os.listdir(os.path.join(fb, style))):
                name = f.rsplit(".", 1)[0]
                if name in FIG_ANALYSIS:
                    moves.append((os.path.join(fb, style, f), os.path.join(R, FIG_ANALYSIS[name], "figures", style, f)))
                else:
                    print(f"note: figure {style}/{f} not in figure_analysis; left in place")
    return moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    moves = plan() if not a.reverse else None
    if a.reverse:
        moves = [(dst, src) for src, dst in plan_forward_existing()]
    n = 0
    for src, dst in moves:
        if not os.path.exists(src):
            continue
        if os.path.exists(dst):
            print(f"skip (target exists): {dst}")
            continue
        print(f"{src} -> {dst}")
        if a.apply:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)       # same file system: a rename, modification time unchanged
        n += 1
    print(f"{n} items {'moved' if a.apply else 'would move (add --apply)'}")


def plan_forward_existing():
    """For --reverse: the forward moves computed from the NEW locations."""
    moves = []
    for f, d in TABLES.items():
        moves.append((os.path.join(R, "tables", f), os.path.join(R, d, f)))
    moves.append((os.path.join(R, "tables", "publication"), os.path.join(R, "publication", "tables")))
    for d in ("applicability", "ensemble", "group_models", "tail_models", "niche"):
        base = os.path.join(R, d, "tables")
        if os.path.isdir(base):
            for f in sorted(os.listdir(base)):
                moves.append((os.path.join(R, d, f), os.path.join(base, f)))
    for name, analysis in FIG_ANALYSIS.items():
        fd = os.path.join(R, analysis, "figures")
        if os.path.isdir(fd):
            for style in os.listdir(fd):
                for f in os.listdir(os.path.join(fd, style)):
                    if f.rsplit(".", 1)[0] == name:
                        moves.append((os.path.join(R, "figures", style, f), os.path.join(fd, style, f)))
    return moves


if __name__ == "__main__":
    sys.exit(main())
