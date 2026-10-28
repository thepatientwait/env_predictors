"""Can the realised temperature range of a species be predicted from its genome?

Targets: realised q05 / q50 / q95 and the breadth (q95 - q05) of the sample temperatures of each well supported species
(headline variant of the niche analysis).
Predictors: species-level genome features (one genome per species string) in several sets.
Validation: family-grouped CV (a family never appears in both train and validation), compared with
  * taxonomy-only (mean of the nearest rank with training members: genus -> ... -> global),
  * the genome-predicted fundamental niche (ogt_pred, tmin_pred, tmax_pred) as the only predictors (linear fit), i.e. how much the
    fundamental niche alone explains of the realised one.
A model for every feature set is finally refitted on all supported species and predicts the realised range of every
species whose genome features are available (output used as input for other projects).
"""
import os

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])
CFG = snakemake.params["cfg"]
SETS = CFG["range_models"]["feature_sets"]
TARGETS = {"q05": "realised_q05", "q50": "realised_q50", "q95": "realised_q95", "breadth": "realised_breadth"}
FUND_COLS = ["ogt_pred", "tmin_pred", "tmax_pred"]
RANKS = ["genus", "family", "order", "class", "phylum"]
SEED = int(CFG["range_models"]["seed"])
THREADS = int(snakemake.threads)

niche = pl.read_csv(snakemake.input["niche"], infer_schema_length=10000)
smap = pl.read_csv(snakemake.input["species_map"])
tax = (niche.select("taxonomy", "supported", *FUND_COLS, *TARGETS.values(), "realised_n_samples", "realised_n_bioprojects")
       .join(smap, on="taxonomy", how="inner"))
for r, prefix in zip(["domain", "phylum", "class", "order", "family", "genus"], "dpcofg"):
    tax = tax.with_columns(pl.col("taxonomy").str.extract(rf"{prefix}__([^;]*)").alias(r))


MIN_PREV = float(CFG["range_models"].get("model_min_prevalence", 0.05))


def load(tables, accs):
    frames = []
    for path in tables:
        f = (pl.scan_csv(path, infer_schema_length=10000, schema_overrides={"acc": pl.Utf8}).filter(pl.col("acc").is_in(accs))
             .with_columns(pl.exclude("acc").cast(pl.Float32, strict=False)).collect())
        if f.width > 3000:      # annotation tables: drop rare columns (decided on these species only; no label involved)
            keep = [c for c in f.columns if c == "acc" or (f[c] > 0).mean() >= MIN_PREV]
            f = f.select(keep)
        frames.append(f)
    df = frames[0]
    for o in frames[1:]:
        df = df.join(o.drop(list((set(df.columns) & set(o.columns)) - {"acc"})), on="acc", how="inner")
    return df.sort("acc").with_columns(pl.exclude("acc").fill_null(0.0).fill_nan(0.0))


def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2)) / float(np.sum((y - y.mean()) ** 2))


def taxonomy_predict(train, test, col):
    pred = np.full(test.height, float(train[col].mean()))
    for rank in reversed(RANKS):
        m = train.drop_nulls(rank).group_by(rank).agg(pl.col(col).mean().alias("_m"))
        j = test.select(rank).join(m, on=rank, how="left")["_m"].to_numpy()
        pred = np.where(np.isfinite(j), j, pred)
    return pred


def forest(n_features):
    """Wide annotation tables (thousands of columns) use far fewer candidate features per split to stay tractable."""
    mf = 0.33 if n_features < 2000 else min(0.33, 300 / n_features)
    return RandomForestRegressor(n_estimators=int(CFG["range_models"]["n_estimators"]), max_features=mf, max_samples=0.5,
                                 min_samples_leaf=3, n_jobs=THREADS, random_state=SEED)


os.makedirs(os.path.dirname(snakemake.output["metrics"]), exist_ok=True)
sup = tax.filter(pl.col("supported")).drop_nulls(FUND_COLS + list(TARGETS.values()))
sup = sup.with_columns(pl.col("family").fill_null("NA"))
logger.info(f"{sup.height} supported species with genomes")
metrics, cv_rows, pred_all = [], [], {}

for set_name, tables in SETS.items():
    paths = [snakemake.params["table_paths"][t] for t in tables]
    feats = load(paths, sup["acc"].to_list())
    d = sup.join(feats, on="acc", how="inner").sort("acc")
    names = [c for c in feats.columns if c != "acc"]
    X = d.select(names).to_numpy()
    d = d.select([c for c in d.columns if c not in names])
    del feats
    fam = d["family"].to_numpy()
    FUND = d.select(FUND_COLS).to_numpy()
    folds = list(GroupKFold(int(CFG["range_models"]["cv_folds"])).split(d, groups=fam))
    logger.info(f"[{set_name}] {d.height} species x {len(names)} features")
    for tname, col in TARGETS.items():
        y = d[col].to_numpy()
        p = np.empty(len(y)); pt = np.empty(len(y)); po = np.empty(len(y))
        for tr, te in folds:
            p[te] = forest(len(names)).fit(X[tr], y[tr]).predict(X[te])
            pt[te] = taxonomy_predict(d[tr.tolist()], d[te.tolist()], col)
            po[te] = LinearRegression().fit(FUND[tr], y[tr]).predict(FUND[te])
        for model, pred in ((f"genome:{set_name}", p), ("taxonomy_only", pt), ("fundamental_niche_only", po)):
            metrics.append({"feature_set": set_name, "target": tname, "model": model, "n": len(y), "r2": r2(y, pred),
                            "mae": float(np.mean(np.abs(y - pred))), "n_features": len(names)})
        cv_rows.append(pl.DataFrame({"acc": d["acc"], "taxonomy": d["taxonomy"], "feature_set": set_name, "target": tname,
                                     "real": y, "pred": p, "pred_taxonomy": pt, "pred_fundamental": po}))
        pl.DataFrame(metrics).write_csv(snakemake.output["metrics"])      # keep finished work if a later set fails
        logger.info(f"[{set_name}] {tname}: R2 genome {r2(y, p):.3f} | taxonomy-only {r2(y, pt):.3f} | fundamental-niche-only {r2(y, po):.3f}")
    # refit on all supported species and predict every species with features
    if CFG["range_models"]["predict_all"] and set_name in CFG["range_models"]["predict_all_sets"]:
        everyone = tax.drop_nulls("acc")
        F = load(paths, everyone["acc"].to_list())
        out = F.select("acc")
        for tname, col in TARGETS.items():
            m = forest(len(names)).fit(X, d[col].to_numpy())
            out = out.with_columns(pl.Series(f"pred_{tname}", m.predict(F.select(names).to_numpy())))
        pred_all[set_name] = out.join(tax.select("acc", "taxonomy", "realised_n_samples", "supported"), on="acc", how="left")

pl.DataFrame(metrics).write_csv(snakemake.output["metrics"])
pl.concat(cv_rows).write_csv(snakemake.output["cv_predictions"])
if pred_all:
    name, df = next(iter(pred_all.items()))
    df.with_columns(pl.lit(name).alias("feature_set")).write_csv(snakemake.output["predicted_ranges"])
else:
    pl.DataFrame().write_csv(snakemake.output["predicted_ranges"])
