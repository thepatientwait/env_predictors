"""Prediction-file -> metrics table with bootstrap CIs (shared by test and CV collection)."""
import polars as pl

from common.loaders import combo_frame, read_predictions
from common.stats import bootstrap_ci, regression_metrics

KEYS = ["feature_type", "sub_type", "target", "model"]


def prediction_metrics_table(combos, files, taxonomic, stats, on_row=None):
    """One row per combo: n, r2, mae, rmse, pcc and bootstrap CIs.

    `on_row(combo, row)` may inspect or extend each row (used for consistency checks).
    """
    rows = []
    for combo, path in zip(combos, files):
        preds = read_predictions(path)
        y, p = preds["real"].to_numpy(), preds["pred"].to_numpy()
        row = {**combo, **regression_metrics(y, p),
               **bootstrap_ci(y, p, stats["n_bootstrap"], stats["ci_level"], stats["seed"])}
        if on_row:
            on_row(combo, row)
        rows.append(row)
    return combo_frame(combos, taxonomic).join(pl.DataFrame(rows), on=KEYS, how="left")
