"""Applicability-domain summary: share of unlabelled samples per confidence class, by domain, and calibration diagnostics."""
import polars as pl

from common.naming import TARGET_LABELS
from common.tables import write_table
import os
from log_config import configure_logger  # redirects stdout/stderr to the rule's log file

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

rows = []
for target, scores, cal in zip(snakemake.params["targets"], snakemake.input["scores"], snakemake.input["calibration"]):
    d = pl.read_csv(scores).filter(~pl.col("labelled"))
    c = pl.read_csv(cal)
    base = {"Target": TARGET_LABELS.get(target, target), "Tolerance": float(c["tolerance"][0]),
            "Spearman(score, LOGO error)": float(c["spearman_knn"][0]), "Adversarial AUC": float(c["adv_auc"][0]),
            "Components": int(c["n_components"][0])}
    groups = [("all", d), ("marine", d.filter(pl.col("domain") == "marine")), ("terrestrial", d.filter(pl.col("domain") == "terrestrial")),
              ("both", d.filter(pl.col("domain") == "both"))]
    if d.filter(~pl.col("supported")).height:      # target with a support filter: "all" above is the negative control
        groups += [("supported only", d.filter(pl.col("supported"))), ("unsupported", d.filter(~pl.col("supported")))]
    for dom, sub in groups:
        if sub.height == 0:
            continue
        shares = {k: float((sub["domain_class"] == k).mean()) for k in ("confident", "borderline", "low", "out_of_domain")}
        rows.append({**base, "Domain": dom, "n unlabelled": sub.height,
                     "Confident": shares["confident"], "Borderline": shares["borderline"], "Low": shares["low"],
                     "Out of domain": shares["out_of_domain"], "Median half-width, by predicted value": float(sub["halfwidth_pred"].median()),
                     "Median half-width, by distance": float(sub["halfwidth_dist"].median())})
write_table(pl.DataFrame(rows), snakemake.params["stem"],
            "Applicability domain of the selected models for unlabelled samples: share of samples by confidence class "
            "(P(error within tolerance) from leave-one-bioproject-out calibration) and diagnostics.",
            "tab:applicability_summary", digits=2)
