# init
# ----

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import cmasher as cmr
import matplotlib.cm as cm
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger_name = f"{script_name}] [comparison_figures"
logger = configure_logger(logger_name)

BEST_STRATEGY_CSV = str(snakemake.input.best_strategy_csv)
TOP_MODELS_CSV = str(snakemake.input.top_models_csv)
VALIDATION_RESULT_FILES = [str(path) for path in snakemake.input.validation_results]
VALIDATION_ANNOTATION_FILES = [str(path) for path in snakemake.input.validation_annotations]

STYLE_NAME = str(snakemake.params.style_name)
MPL_STYLE = str(snakemake.params.mpl_style)

COMPARISON_IMAGE = str(snakemake.output.comparison_image)
HEXBIN_IMAGE = str(snakemake.output.hexbin_image)
DISTRIBUTION_IMAGE = str(snakemake.output.distribution_image)

FIGSIZE_16_9 = (16, 9)


def apply_style() -> None:
    plt.style.use('default')
    mpl_style = os.path.expanduser(MPL_STYLE)
    if os.path.exists(mpl_style):
        plt.style.use(mpl_style)
    else:
        logger.warning(f"Style file not found: {mpl_style}. Using default matplotlib style.")


def ensure_output_dirs() -> None:
    for output in [COMPARISON_IMAGE, HEXBIN_IMAGE, DISTRIBUTION_IMAGE]:
        os.makedirs(os.path.dirname(output), exist_ok=True)


def parse_result_or_annotation_path(file_path: str, suffix: str) -> dict:
    path = Path(file_path)
    feature_type = path.parent.name

    stem = path.stem
    suffix_token = f"_{suffix}"
    if stem.endswith(suffix_token):
        stem = stem[:-len(suffix_token)]

    parts = stem.split('~')
    if len(parts) < 4:
        raise ValueError(f"Could not parse {suffix} file path: {file_path}")

    return {
        'feature_type': feature_type,
        'aggregate': parts[0],
        'weight': parts[1],
        'target': parts[2],
        'model': parts[3],
    }


def get_path_lookup(files: list[str], suffix: str) -> dict:
    lookup = {}
    for file_path in files:
        try:
            info = parse_result_or_annotation_path(file_path, suffix)
            key = (
                info['feature_type'],
                info['target'],
                info['model'],
                info['aggregate'],
                info['weight'],
            )
            lookup[key] = file_path
        except Exception as exc:
            logger.warning(f"Could not parse {suffix} file path {file_path}: {exc}")
    return lookup


def label_feature(feature: str) -> str:
    return feature.replace('_', ' ').title()


def get_hexbin_cmap():
    base_cmap = 'inferno' if STYLE_NAME == 'duo_tone' else 'inferno_r'
    return cmr.get_sub_cmap(base_cmap, 0.2, 1.0)


def create_selection_figure(best: pl.DataFrame, output_file: str) -> None:
    if best.height == 0:
        return

    rows = []
    for row in best.iter_rows(named=True):
        combo_name = f"{label_feature(row['feature'])} [{row['model']}]"
        rows.append({'target': row['target'], 'combo': combo_name, 'factor': 'test', 'r2': row['test_r2'], 'model': row['model']})
        rows.append({'target': row['target'], 'combo': combo_name, 'factor': 'logo', 'r2': row['logo_r2'], 'model': row['model']})
        rows.append({'target': row['target'], 'combo': combo_name, 'factor': 'final', 'r2': row['combined_r2'], 'model': row['model']})

    df = pl.DataFrame(rows)
    targets = df['target'].unique().sort().to_list()

    factor_colors = {'test': '#1f77b4', 'logo': '#ff7f0e', 'final': '#2ca02c'}
    model_markers = {'rf': 'o', 'gb': 'v'}

    fig, axes = plt.subplots(1, len(targets), figsize=FIGSIZE_16_9, sharey=True, constrained_layout=True)
    if len(targets) == 1:
        axes = [axes]

    for axis, target in zip(axes, targets):
        target_df = df.filter(pl.col('target') == target)

        order = (
            target_df
            .filter(pl.col('factor') == 'final')
            .sort('r2', descending=True)
            .select('combo')
            .to_series()
            .to_list()
        )

        for factor in ['test', 'logo', 'final']:
            for model in target_df['model'].unique().sort().to_list():
                filtered = target_df.filter((pl.col('factor') == factor) & (pl.col('model') == model))
                if filtered.height == 0:
                    continue

                x_vals = []
                y_vals = []
                for combo, score in zip(filtered['combo'].to_list(), filtered['r2'].to_list()):
                    if combo in order:
                        x_vals.append(order.index(combo))
                        y_vals.append(score)

                if not x_vals:
                    continue

                axis.scatter(
                    x_vals,
                    y_vals,
                    s=35,
                    marker=model_markers.get(model, 'o'),
                    color=factor_colors[factor],
                    alpha=0.65 if factor in ['test', 'logo'] else 0.9,
                    edgecolors=factor_colors[factor],
                    linewidths=1.5,
                )

        axis.set_title(target.replace('sra_', '').replace('geo_', '').title())
        axis.set_xticks(list(range(len(order))))
        axis.set_xticklabels(order, rotation=45, ha='right')
        axis.grid(alpha=0.3)

    axes[0].set_ylabel('R2')

    factor_handles = [
        Line2D([0], [0], marker='o', linestyle='None', color='w',
               markerfacecolor=factor_colors[f], markeredgecolor=factor_colors[f], markersize=10)
        for f in ['test', 'logo', 'final']
    ]
    factor_labels = ['Test', 'Logo', 'Final']

    model_handles = [
        Line2D([0], [0], marker=model_markers[m], linestyle='None', color='k', markersize=10)
        for m in ['rf', 'gb']
    ]
    model_labels = ['Random Forest', 'Gradient Boosting']

    legend_factor = fig.legend(
        factor_handles,
        factor_labels,
        title='Factor',
        loc='upper right',
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
    )
    legend_model = fig.legend(
        model_handles,
        model_labels,
        title='Model',
        loc='upper left',
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
    )
    fig.add_artist(legend_factor)
    fig.add_artist(legend_model)

    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _collect_hexbin_datasets(top_models: pl.DataFrame, result_lookup: dict) -> list[dict]:
    datasets = []
    for row in top_models.iter_rows(named=True):
        key = (
            row['feature_type'],
            row['target'],
            row['model'],
            row['aggregate'],
            row['weight'],
        )
        result_file = result_lookup.get(key)
        if result_file is None:
            datasets.append({'row': row, 'data': None})
            continue

        result_df = pl.read_csv(result_file)
        if result_df.height == 0:
            datasets.append({'row': row, 'data': None})
            continue

        y_true = result_df['real'].to_numpy()
        y_pred = result_df['pred'].to_numpy()
        datasets.append({'row': row, 'data': (y_true, y_pred)})

    return datasets


def create_hexbin_figure(top_models: pl.DataFrame, result_lookup: dict, output_file: str) -> None:
    if top_models.height == 0:
        return

    datasets = _collect_hexbin_datasets(top_models, result_lookup)
    fig, axes = plt.subplots(1, len(datasets), figsize=FIGSIZE_16_9, constrained_layout=True)
    if len(datasets) == 1:
        axes = [axes]

    all_min = None
    all_max = None
    hexbins = []
    cmap = get_hexbin_cmap()

    for axis, item in zip(axes, datasets):
        if item['data'] is None:
            axis.set_axis_off()
            continue

        y_true, y_pred = item['data']
        lower = min(np.min(y_true), np.min(y_pred))
        upper = max(np.max(y_true), np.max(y_pred))

        hb = axis.hexbin(
            y_true,
            y_pred,
            bins='log',
            zorder=3,
            gridsize=50,
            mincnt=1,
            linewidths=0.2,
            extent=(lower, upper, lower, upper),
            cmap=cmap,
        )
        axis.axline((0, 0), slope=1, color='#7272a1', linestyle='dashed')

        m, b = np.polyfit(y_true, y_pred, 1)
        axis.plot(y_true, m * np.array(y_true, dtype=np.float32) + b, color='red', alpha=0.75, zorder=2, linewidth=2)

        row = item['row']
        axis.set_title(f"{row['target']}\n{label_feature(row['feature'])} [{row['model']}]")
        axis.set_xlabel('Real')
        axis.set_ylabel('Predicted')

        values = hb.get_array()
        if len(values) > 0:
            current_min = float(np.nanmin(values))
            current_max = float(np.nanmax(values))
            all_min = current_min if all_min is None else min(all_min, current_min)
            all_max = current_max if all_max is None else max(all_max, current_max)

        hexbins.append(hb)

    if hexbins and all_min is not None and all_max is not None:
        norm = LogNorm(vmin=max(all_min, 1), vmax=all_max)
        for hb in hexbins:
            hb.set_norm(norm)

        scalar_mappable = cm.ScalarMappable(cmap=cmap, norm=norm)
        scalar_mappable.set_array([])
        cbar = fig.colorbar(scalar_mappable, ax=axes, orientation='vertical')
        cbar.set_label('Count (log_10)')

    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)


def create_distribution_figure(top_models: pl.DataFrame, annotation_lookup: dict, output_file: str) -> None:
    if top_models.height == 0:
        return

    rows = list(top_models.iter_rows(named=True))
    fig, axes = plt.subplots(1, len(rows), figsize=FIGSIZE_16_9, sharey=True, constrained_layout=True)
    if len(rows) == 1:
        axes = [axes]

    distribution_palette = {'Prediction': '#9467bd', 'Real': '#2ca02c'}

    for idx, (axis, row) in enumerate(zip(axes, rows)):
        key = (
            row['feature_type'],
            row['target'],
            row['model'],
            row['aggregate'],
            row['weight'],
        )
        annotation_file = annotation_lookup.get(key)
        if annotation_file is None:
            axis.set_axis_off()
            continue

        df = pl.read_csv(annotation_file)
        if df.height == 0:
            axis.set_axis_off()
            continue

        plot_df = (
            df
            .select(['value', 'real_or_pred'])
            .with_columns(
                pl.when(pl.col('real_or_pred') == 'real')
                .then(pl.lit('Real'))
                .otherwise(pl.lit('Prediction'))
                .alias('real_or_pred')
            )
        )

        sns.histplot(
            data=plot_df.to_pandas(),
            x='value',
            bins=20,
            hue='real_or_pred',
            hue_order=['Prediction', 'Real'],
            palette=distribution_palette,
            alpha=1,
            multiple='stack',
            ax=axis,
            legend=False,
        )

        axis.set_title(f"{row['target']}\n{label_feature(row['feature'])} [{row['model']}]")
        axis.set_xlabel('Value')
        axis.set_axisbelow(True)

    axes[0].set_ylabel('Count')

    distribution_handles = [
        Line2D([0], [0], marker='s', linestyle='None', color=distribution_palette[label], markersize=10)
        for label in ['Prediction', 'Real']
    ]
    fig.legend(
        distribution_handles,
        ['Prediction', 'Real'],
        title='Real or Prediction',
        loc='upper right',
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
    )

    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_empty_figures() -> None:
    fig, axis = plt.subplots(figsize=FIGSIZE_16_9)
    axis.text(0.5, 0.5, 'No data available', ha='center', va='center')
    axis.set_axis_off()
    fig.savefig(COMPARISON_IMAGE, dpi=300, bbox_inches='tight')
    fig.savefig(HEXBIN_IMAGE, dpi=300, bbox_inches='tight')
    fig.savefig(DISTRIBUTION_IMAGE, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    logger.info(f"Generating final comparison figures for style: {STYLE_NAME}")

    ensure_output_dirs()
    apply_style()

    best = pl.read_csv(BEST_STRATEGY_CSV) if os.path.exists(BEST_STRATEGY_CSV) else pl.DataFrame()
    top = pl.read_csv(TOP_MODELS_CSV) if os.path.exists(TOP_MODELS_CSV) else pl.DataFrame()

    if best.height == 0 or top.height == 0:
        logger.warning('Comparison endpoint CSVs are empty or missing. Writing placeholder figures.')
        save_empty_figures()
        return

    result_lookup = get_path_lookup(VALIDATION_RESULT_FILES, 'results')
    annotation_lookup = get_path_lookup(VALIDATION_ANNOTATION_FILES, 'annotations')

    create_selection_figure(best, COMPARISON_IMAGE)
    create_hexbin_figure(top, result_lookup, HEXBIN_IMAGE)
    create_distribution_figure(top, annotation_lookup, DISTRIBUTION_IMAGE)

    logger.info('Final comparison figures completed.')


if __name__ == '__main__':
    main()
