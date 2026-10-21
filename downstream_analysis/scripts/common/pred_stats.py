"""Statistics on predictions of the top models, shared by table and figure scripts."""
import numpy as np
import polars as pl
from scipy import stats

from common.naming import DOMAIN_ORDER, SOURCE_NAMES, TARGET_LABELS

MIN_N = 10


def with_source(df):
    return df.with_columns(pl.col("real_or_pred").replace(SOURCE_NAMES).alias("source"))


def summary_rows(df, targets):
    rows = []
    for target in targets:
        t = df.filter(pl.col("target") == target)
        for domain in ["All"] + DOMAIN_ORDER:
            sub = t if domain == "All" else t.filter(pl.col("domain") == domain)
            for src in ("Measured", "Predicted"):
                v = sub.filter(pl.col("source") == src)["value"].to_numpy()
                rows.append({"Target": TARGET_LABELS.get(target, target), "Domain": domain, "Source": src, "n": len(v),
                             "Mean": float(v.mean()) if len(v) else None,
                             "SD": float(v.std(ddof=1)) if len(v) > 1 else None,
                             "Median": float(np.median(v)) if len(v) else None})
    return rows


def latitude_rows(df, targets):
    df = df.with_columns(pl.col("latitude").abs().alias("abs_lat")).drop_nulls("abs_lat")
    rows = []
    for target in targets:
        t = df.filter(pl.col("target") == target)
        for domain in ["All"] + DOMAIN_ORDER:
            for src in ("Measured", "Predicted"):
                sub = t.filter(pl.col("source") == src)
                if domain != "All":
                    sub = sub.filter(pl.col("domain") == domain)
                row = {"Target": TARGET_LABELS.get(target, target), "Domain": domain, "Source": src, "n": sub.height,
                       "Spearman rho": None, "Spearman p": None, "Pearson r": None, "Pearson p": None}
                if sub.height >= MIN_N:
                    x, y = sub["abs_lat"].to_numpy(), sub["value"].to_numpy()
                    rho, p_rho = stats.spearmanr(x, y)
                    r, p_r = stats.pearsonr(x, y)
                    row.update({"Spearman rho": float(rho), "Spearman p": float(p_rho),
                                "Pearson r": float(r), "Pearson p": float(p_r)})
                rows.append(row)
    return rows


def yearly_means(df, min_year, min_n):
    return (df.drop_nulls("year").filter(pl.col("year") >= min_year)
              .group_by("target", "source", "year")
              .agg(pl.len().alias("n"), pl.col("value").mean().alias("mean"), pl.col("value").std().alias("sd"))
              .filter(pl.col("n") >= min_n)
              .with_columns((pl.col("sd") / pl.col("n").sqrt()).alias("sem"))
              .sort("target", "source", "year"))
