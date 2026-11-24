"""Publication tables (CSV + LaTeX): model performance, ranking, dataset summary, LOGO by factor."""
import os

import polars as pl

from common.loaders import add_labels
from common.naming import DOMAIN_NAMES, DOMAIN_ORDER, FACTOR_LABELS, TARGET_LABELS, TARGET_UNITS
from common.tables import write_table
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

BEST = snakemake.input["best_strategy"]
SCORES = snakemake.input["scores"]
TEST = snakemake.input["test_metrics"]
LOGO = snakemake.input["logo_metrics"]
CONFORMAL = snakemake.input["conformal"]
METADATA = snakemake.input["metadata"]
OUT_DIR = snakemake.params["out_dir"]
TARGETS = list(snakemake.params["targets"])
SCORING = snakemake.params["scoring"]
FACTORS = list(snakemake.params["group_factors"])
PENALTY_ON = SCORING["feature_penalty"]["enabled"]

KEYS = ["feature_type", "sub_type", "target", "model"]


def fmt_ci(value, low, high):
    return f"{value:.2f} [{low:.2f}, {high:.2f}]"


def target_order(df):
    return df.with_columns(pl.col("target").replace_strict({t: i for i, t in enumerate(TARGETS)}).alias("_t")) \
             .sort("_t", "score", descending=[False, True]).drop("_t")


def model_performance():
    best = add_labels(pl.read_csv(BEST))
    test = pl.read_csv(TEST).select(KEYS + ["n", "mae", "rmse", "pcc"])
    df = target_order(best.join(test, on=KEYS, how="left"))
    out = df.select(
        pl.col("target").replace(TARGET_LABELS).alias("Target"),
        pl.col("feature_label").alias("Feature set"),
        pl.col("strategy").alias("Strategy"),
        pl.col("n_features").alias("Features"),
        pl.col("n").alias("n test"),
        pl.col("cv_r2").alias("Train CV R2"),
        pl.col("test_r2").alias("Test R2"),
        pl.col("test_r2_ci_low").alias("Test R2 CI low"),
        pl.col("test_r2_ci_high").alias("Test R2 CI high"),
        pl.col("mae").alias("MAE"),
        pl.col("rmse").alias("RMSE"),
        pl.col("pcc").alias("Pearson r"),
        pl.col("logo_r2").alias("LOGO R2"),
        pl.col("score").alias("Final score"),
    )
    tex = out.select(
        "Target", "Feature set", "Features", "n test", "Train CV R2",
        pl.struct(["Test R2", "Test R2 CI low", "Test R2 CI high"]).map_elements(
            lambda s: fmt_ci(s["Test R2"], s["Test R2 CI low"], s["Test R2 CI high"]), return_dtype=pl.Utf8).alias("Test R2 [95% CI]"),
        "MAE", "RMSE", "Pearson r", "LOGO R2", "Final score",
    )
    write_table(out, f"{OUT_DIR}/model_performance",
                "Held-out test and leave-one-group-out (LOGO) performance of the best model per feature set.",
                "tab:model_performance", digits=2, tex_df=tex)


def model_ranking():
    s = add_labels(pl.read_csv(SCORES))
    s = target_order(s)
    cols = [
        pl.col("target").replace(TARGET_LABELS).alias("Target"),
        pl.col("rank_within_target").alias("Rank"),
        pl.col("feature_label").alias("Feature set"),
        pl.col("strategy").alias("Strategy"),
        pl.col("model").alias("Model"),
        pl.col("n_features").alias("Features"),
        pl.col("cv_r2").alias("Train CV R2"),
        pl.col("test_r2").alias("Test R2"),
        pl.col("logo_r2").alias("LOGO R2"),
        pl.col("combined_r2").alias("Combined R2"),
    ]
    if PENALTY_ON:
        cols += [pl.col("feature_penalty").alias("Feature penalty"), pl.col("score").alias("Score")]
    write_table(s.select(cols), f"{OUT_DIR}/model_ranking",
                "All models ranked by the combined test and LOGO score within each target.",
                "tab:model_ranking", digits=2)


def dataset_summary():
    meta = pl.read_csv(METADATA, infer_schema_length=10000).with_columns(
        pl.col("domain").replace_strict(DOMAIN_NAMES, default="Ambiguous"))
    rows = []
    for t in TARGETS:
        lab = meta.filter(pl.col(f"label~{t}").is_not_null())
        v = lab[f"label~{t}"]
        part = lab[f"label~{t}_partition"]
        row = {
            "Target": TARGET_LABELS.get(t, t), "Unit": TARGET_UNITS.get(t, ""),
            "Labelled samples": lab.height,
            "Train": int((part == "train").sum()), "Test": int((part == "test").sum()),
        }
        for d in DOMAIN_ORDER:
            row[d] = int((lab["domain"] == d).sum())
        row.update({
            "Bioprojects": lab["bioproject"].n_unique(),
            "Ecoregions": lab["ecoregion"].drop_nulls().n_unique(),
            "Min": float(v.min()), "Median": float(v.median()), "Max": float(v.max()),
        })
        rows.append(row)
    write_table(pl.DataFrame(rows), f"{OUT_DIR}/dataset_summary",
                "Labelled samples per target, the train/test partition and the label distribution.",
                "tab:dataset_summary", digits=1)


def logo_by_factor():
    logo = add_labels(pl.read_csv(LOGO, schema_overrides={"comment": pl.Utf8}))
    test = pl.read_csv(TEST).select(KEYS + [pl.col("r2").alias("test_r2")])
    wide = logo.pivot(on="factor", index=KEYS + ["feature_label"], values="r2").join(test, on=KEYS, how="left")
    wide = wide.with_columns(pl.col("target").replace_strict({t: i for i, t in enumerate(TARGETS)}).alias("_t")) \
               .sort("_t", "test_r2", descending=[False, True]).drop("_t")
    out = wide.select(
        [pl.col("target").replace(TARGET_LABELS).alias("Target"), pl.col("feature_label").alias("Feature set"),
         pl.col("test_r2").alias("Test R2")]
        + [pl.col(f).alias(f"LOGO {FACTOR_LABELS.get(f, f)}") for f in FACTORS if f in wide.columns])
    write_table(out, f"{OUT_DIR}/logo_by_factor",
                "Leave-one-group-out R2 for each grouping factor next to the held-out test R2.",
                "tab:logo_by_factor", digits=2)


def conformal_coverage():
    cov = add_labels(pl.read_csv(CONFORMAL)).filter(pl.col("level") == 0.9)
    key = lambda cal, ev: cov.filter((pl.col("calibration") == cal) & (pl.col("evaluation") == ev))
    cols = ["feature_type", "sub_type", "target", "model"]
    out = None
    for name, (cal, ev) in {"CV->test": ("cv", "test"), "CV(domain)->test": ("cv_domain", "test"),
                            "CV->new bioproject": ("cv", "logo:bioproject"),
                            "LOBO->new bioproject": ("logo_loo:bioproject", "logo:bioproject")}.items():
        part = key(cal, ev).select(cols + ["feature_label", pl.col("coverage").alias(f"Coverage {name}"),
                                           pl.col("width").alias(f"Width {name}")])
        out = part if out is None else out.join(part.drop("feature_label"), on=cols, how="left")
    out = target_order(out.with_columns(pl.lit(0.0).alias("score"))).drop("score")
    out = out.select(pl.col("target").replace(TARGET_LABELS).alias("Target"), pl.col("feature_label").alias("Feature set"),
                     *[c for c in out.columns if c.startswith(("Coverage", "Width"))])
    write_table(out, f"{OUT_DIR}/conformal_coverage",
                "Coverage and width of 90\\% conformal intervals: calibrated on random-CV residuals, or on leave-one-bioproject-out (LOBO) residuals.",
                "tab:conformal_coverage", digits=2)


def gridded_experiments():
    path = snakemake.input.get("gridded", None)
    if not path:
        return
    df = add_labels(pl.read_csv(path))
    # one row per model: the gridded experiments run every model (rf and ridge) per feature set
    wide = df.pivot(on="experiment", index=["target", "feature_label", "model"], values="r2")
    out = wide.with_columns(pl.col("target").replace_strict({t: i for i, t in enumerate(TARGETS)}).alias("_t")) \
              .sort("_t", "measured_only", descending=[False, True]).drop("_t")
    out = out.select(pl.col("target").replace(TARGET_LABELS).alias("Target"), pl.col("feature_label").alias("Feature set"),
                     pl.col("model").alias("Model"),
                     *[pl.col(c).alias(f"R2 {c.replace('_', ' ')}") for c in ("measured_only", "measured_plus_gridded", "gridded_only") if c in wide.columns])
    write_table(out, f"{OUT_DIR}/gridded_experiments",
                "Test R2 on measured samples when training on measured, measured plus gridded, or gridded labels only.",
                "tab:gridded_experiments", digits=2)


def main():
    conformal_coverage()
    gridded_experiments()
    model_performance()
    model_ranking()
    dataset_summary()
    logo_by_factor()
    logger.info(f"wrote tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
