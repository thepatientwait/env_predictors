"""Validate every upstream file the downstream workflow reads and record what exists."""
import os

import polars as pl

from common.loaders import combo_frame, read_predictions
from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

TEST_RESULTS = list(snakemake.input["test_results"])
CV_RESULTS = list(snakemake.input["cv_results"])
TEST_METRICS = list(snakemake.input["test_metrics"])
TRAIN = list(snakemake.input["train"])
TEST_SEL = list(snakemake.input["test_sel"])
METADATA = snakemake.input["metadata"]
OUTPUT = snakemake.output["inventory"]
COMBOS = list(snakemake.params["combos"])
GROUP_FACTORS = list(snakemake.params["group_factors"])
TARGETS = list(snakemake.params["targets"])
TAXONOMIC = list(snakemake.params["taxonomic"])
LOGO_FILES = list(snakemake.input["logo_metrics"])

LOGO_COLUMNS = {"feature", "target", "model", "factor", "r2", "n_samples"}


def _require(path, df, columns):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


def _n_rows(path):
    return pl.scan_csv(path).select(pl.len()).collect().item()


def validate_metadata():
    meta = pl.read_csv(METADATA, infer_schema_length=10000)
    required = ["acc"] + GROUP_FACTORS
    for target in TARGETS:
        required += [f"label~{target}", f"label~{target}_partition"]
    _require(METADATA, meta, required)
    return set(meta["acc"].to_list())


def main():
    accs = validate_metadata()
    logger.info(f"metadata ok: {len(accs)} samples")

    rows = []
    for combo, results, cv, metrics, train, test in zip(COMBOS, TEST_RESULTS, CV_RESULTS, TEST_METRICS, TRAIN, TEST_SEL):
        preds = read_predictions(results)
        if preds.height == 0:
            raise ValueError(f"{results}: no prediction rows")
        unknown = set(preds["acc"].to_list()) - accs
        if unknown:
            raise ValueError(f"{results}: {len(unknown)} accessions absent from metadata")

        _require(metrics, pl.read_csv(metrics, n_rows=1), ["r2", "n_samples"])

        # the CV predictions must cover exactly the training samples
        cv_preds = read_predictions(cv)
        train_accs = set(pl.read_csv(train, columns=["acc"])["acc"].to_list())
        if set(cv_preds["acc"].to_list()) != train_accs:
            raise ValueError(f"{cv}: accessions differ from the training table {train}")

        train_header = pl.read_csv(train, n_rows=0).columns
        _require(train, pl.read_csv(train, n_rows=0), ["acc", "target"])
        rows.append({
            **combo,
            "n_test_predictions": preds.height,
            "n_cv_predictions": cv_preds.height,
            "n_train": _n_rows(train),
            "n_test": _n_rows(test),
            "n_features": len(train_header) - 2,   # minus acc and target
        })

    n_logo = 0
    for path in LOGO_FILES:
        df = pl.read_csv(path)
        _require(path, df, LOGO_COLUMNS)
        n_logo += 1
    logger.info(f"{len(TEST_RESULTS)} test result files and {n_logo} LOGO files validated")

    inventory = combo_frame(COMBOS, TAXONOMIC).join(
        pl.DataFrame(rows).select(
            "feature_type", "sub_type", "target", "model",
            "n_test_predictions", "n_cv_predictions", "n_train", "n_test", "n_features",
        ),
        on=["feature_type", "sub_type", "target", "model"], how="left",
    ).with_columns(pl.lit(len(GROUP_FACTORS)).alias("n_logo_factors"))

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    inventory.write_csv(OUTPUT)
    logger.info(f"wrote {OUTPUT} ({inventory.height} rows)")


if __name__ == "__main__":
    main()
