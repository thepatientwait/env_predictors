"""Community-mean genome traits vs environment: which traits track pH / oxygen, and do they do so in both domains?

For every sample-level feature of the given tables (abundance-weighted species means of genome traits)
the Spearman correlation with each measured label is computed within marine and terrestrial samples
separately. Signals that keep their sign and size in both domains are unlikely to be a domain artefact.
"""
import os

import numpy as np
import polars as pl
from scipy import stats

from common.wide_csv import read_wide_csv
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TARGETS = list(snakemake.params["targets"])
MIN_N = 40
meta = pl.read_csv(snakemake.input["metadata"], infer_schema_length=10000).select(
    "acc", "domain", *[f"label~{t}" for t in TARGETS])

rows = []
for path, name in zip(snakemake.input["tables"], snakemake.params["table_names"]):
    # only samples with at least one label are used, read row by row (see common/wide_csv.py for why)
    feats = [c for c in pl.read_csv(path, n_rows=0).columns if c not in meta.columns]
    labelled = set(meta.filter(pl.any_horizontal([pl.col(f"label~{t}").is_not_null() for t in TARGETS]))["acc"].to_list())
    df = read_wide_csv(path, feats, labelled, dtype=np.float64).join(meta, on="acc", how="inner")
    for domain in ("marine", "terrestrial"):
        d = df.filter(pl.col("domain") == domain)
        for t in TARGETS:
            sub = d.filter(pl.col(f"label~{t}").is_not_null())
            if sub.height < MIN_N:
                continue
            y = sub[f"label~{t}"].to_numpy()
            if np.std(y) == 0:
                continue
            for f in feats:
                x = sub[f].to_numpy()
                ok = np.isfinite(x)
                if ok.sum() < MIN_N or np.std(x[ok]) == 0:
                    continue
                rho, p = stats.spearmanr(x[ok], y[ok])
                rows.append({"table": name, "feature": f, "domain": domain, "target": t, "n": int(ok.sum()),
                             "rho": float(rho), "p": float(p)})
    logger.info(f"{name}: {len(feats)} features")
out = pl.DataFrame(rows)
os.makedirs(os.path.dirname(snakemake.output["correlations"]), exist_ok=True)
out.write_csv(snakemake.output["correlations"])
logger.info(f"{out.height} correlations")
