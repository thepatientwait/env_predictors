# init
# ----

import os
from pathlib import Path

import polars as pl

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger_name = f"{script_name}] [comparison_data"
logger = configure_logger(logger_name)

VALIDATION_METRIC_FILES = [str(path) for path in snakemake.input.validation_metrics]
LOGO_METRIC_FILES = [str(path) for path in snakemake.input.logo_metrics]

BEST_STRATEGY_CSV = str(snakemake.output.best_strategy_csv)
TOP_MODELS_CSV = str(snakemake.output.top_models_csv)


def parse_validation_metric_path(file_path: str) -> dict:
    path = Path(file_path)
    feature_type = path.parent.name

    stem = path.stem
    if stem.endswith('_metrics'):
        stem = stem[:-8]

    parts = stem.split('~')
    if len(parts) < 4:
        raise ValueError(f"Could not parse validation metric file: {file_path}")

    return {
        'feature_type': feature_type,
        'aggregate': parts[0],
        'weight': parts[1],
        'target': parts[2],
        'model': parts[3],
    }


def parse_logo_metric_path(file_path: str) -> dict:
    path = Path(file_path)
    feature_type = path.parent.name

    stem = path.stem
    if stem.endswith('~logo_metrics'):
        stem = stem[:-13]

    parts = stem.split('~')
    if len(parts) < 5:
        raise ValueError(f"Could not parse logo metric file: {file_path}")

    return {
        'feature_type': feature_type,
        'aggregate': parts[0],
        'weight': parts[1],
        'target': parts[2],
        'model': parts[3],
        'group_factor': parts[4],
    }


def load_test_scores(metric_files: list[str]) -> pl.DataFrame:
    rows = []
    for metric_file in metric_files:
        try:
            info = parse_validation_metric_path(metric_file)
            metrics_df = pl.read_csv(metric_file)
            if metrics_df.height == 0:
                continue

            rows.append({
                **info,
                'test_r2': float(metrics_df['r2'][0]),
            })
        except Exception as exc:
            logger.warning(f"Failed to parse validation metrics {metric_file}: {exc}")

    if not rows:
        return pl.DataFrame()

    return pl.DataFrame(rows)


def load_logo_scores(logo_files: list[str]) -> pl.DataFrame:
    rows = []
    for logo_file in logo_files:
        try:
            info = parse_logo_metric_path(logo_file)
            logo_df = pl.read_csv(logo_file)

            filtered = (
                logo_df
                .filter(
                    (pl.col('factor') != 'domain')
                    & ~((pl.col('factor') == 'organism') & (pl.col('target') == 'sra_oxy'))
                    & (pl.col('feature') != 'genome_features')
                )
            )
            if filtered.height == 0:
                continue

            rows.append({
                **info,
                'logo_r2': float(filtered['r2'].mean()),
            })
        except Exception as exc:
            logger.warning(f"Failed to parse logo metrics {logo_file}: {exc}")

    if not rows:
        return pl.DataFrame()

    return (
        pl.DataFrame(rows)
        .group_by(['feature_type', 'aggregate', 'weight', 'target', 'model'])
        .agg(pl.mean('logo_r2').alias('logo_r2'))
    )


def select_best_weight_agg(test_scores: pl.DataFrame, logo_scores: pl.DataFrame) -> pl.DataFrame:
    if test_scores.height == 0 or logo_scores.height == 0:
        return pl.DataFrame()

    combined = (
        test_scores
        .join(
            logo_scores,
            on=['feature_type', 'aggregate', 'weight', 'target', 'model'],
            how='inner'
        )
        .with_columns(((pl.col('test_r2') + pl.col('logo_r2')) / 2).alias('combined_r2'))
        .with_columns([
            pl.col('feature_type').alias('feature')
        ])
    )

    if combined.height == 0:
        return combined

    best = (
        combined
        .sort(
            by=['feature_type', 'target', 'model', 'combined_r2', 'test_r2', 'logo_r2', 'aggregate', 'weight'],
            descending=[False, False, False, True, True, True, False, False]
        )
        .group_by(['feature_type', 'target', 'model'])
        .agg([
            pl.first('feature').alias('feature'),
            pl.first('aggregate').alias('aggregate'),
            pl.first('weight').alias('weight'),
            pl.first('test_r2').alias('test_r2'),
            pl.first('logo_r2').alias('logo_r2'),
            pl.first('combined_r2').alias('combined_r2'),
        ])
    )

    return best


def select_top_models(best: pl.DataFrame) -> pl.DataFrame:
    if best.height == 0:
        return best

    return (
        best
        .filter(~pl.col('feature').str.contains('egg'))
        .sort(
            by=['target', 'combined_r2', 'test_r2', 'logo_r2', 'feature_type', 'model'],
            descending=[False, True, True, True, False, False]
        )
        .group_by('target')
        .agg([
            pl.first('feature_type').alias('feature_type'),
            pl.first('feature').alias('feature'),
            pl.first('model').alias('model'),
            pl.first('aggregate').alias('aggregate'),
            pl.first('weight').alias('weight'),
            pl.first('test_r2').alias('test_r2'),
            pl.first('logo_r2').alias('logo_r2'),
            pl.first('combined_r2').alias('combined_r2'),
        ])
        .sort('target')
    )


def main():
    logger.info('Generating style-independent model comparison endpoints...')

    os.makedirs(os.path.dirname(BEST_STRATEGY_CSV), exist_ok=True)

    test_scores = load_test_scores(VALIDATION_METRIC_FILES)
    logo_scores = load_logo_scores(LOGO_METRIC_FILES)

    best = select_best_weight_agg(test_scores, logo_scores)
    top = select_top_models(best)

    if best.height == 0:
        logger.warning('No best strategies found. Writing empty outputs.')
        pl.DataFrame().write_csv(BEST_STRATEGY_CSV)
        pl.DataFrame().write_csv(TOP_MODELS_CSV)
        return

    best.write_csv(BEST_STRATEGY_CSV)
    top.write_csv(TOP_MODELS_CSV)

    logger.info(f'Wrote {best.height} best-strategy rows to {BEST_STRATEGY_CSV}')
    logger.info(f'Wrote {top.height} top-model rows to {TOP_MODELS_CSV}')


if __name__ == '__main__':
    main()
