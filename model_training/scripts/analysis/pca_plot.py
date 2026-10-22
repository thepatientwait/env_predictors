import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
wildcards = str(snakemake.wildcards)
logger = configure_logger(f"{script_name}] [{wildcards}")

TRAIN = snakemake.input['train']
TEST = snakemake.input['test']
METADATA = snakemake.input['metadata']
FEATURE_TYPE = snakemake.wildcards['feature_type']
SUB_TYPE = snakemake.wildcards['sub_type']
TARGET = snakemake.wildcards['target']
GROUP_FACTORS = list(snakemake.params['group_factors'])
PCA_CFG = snakemake.params['pca_cfg']
MPL_STYLE = snakemake.params['mpl_style']
IMAGE = snakemake.output['image']

N_COMPONENTS = int(PCA_CFG.get('n_components', 2))
SCALE = bool(PCA_CFG.get('scale', True))
TOP_N = int(PCA_CFG.get('top_n_groups', 10))
LEGEND_MAX_LEVELS = int(PCA_CFG.get('legend_max_levels', 12))
OTHER_COLOR = PCA_CFG.get('other_color', 'lightgrey')
CLIP_PERCENTILE = PCA_CFG.get('clip_percentile', 0.5)  # None/0 disables axis clipping
NA_COLOR = 'dimgrey'
NA_LABEL = 'NA'
OTHER_LABEL = 'other'

TARGET_MAP = {
    'ph': 'pH',
    'oxy': 'Oxygen',
    'temp': 'Temperature',
}

plt.style.use(MPL_STYLE)


def load_data():
    """Load train/test selected-feature tables and attach group factors."""
    train = pl.read_csv(TRAIN).with_columns(pl.lit('train').alias('split'))
    test = pl.read_csv(TEST).with_columns(pl.lit('test').alias('split'))
    feature_cols = [c for c in train.columns if c not in ('target', 'acc', 'split')]
    logger.info(f'{len(feature_cols)} selected features, {train.height} train and {test.height} test samples')

    data = pl.concat([train, test.select(train.columns)], how='vertical_relaxed')

    metadata = pl.read_csv(METADATA, infer_schema_length=10000).select(
        ['acc'] + [pl.col(g).cast(pl.Utf8) for g in GROUP_FACTORS]
    )
    data = data.join(metadata, on='acc', how='left')
    return data, feature_cols


def run_pca(data, feature_cols):
    """Fit scaler + PCA on train only, project train and test."""
    X = data.select(feature_cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
    is_train = (data['split'] == 'train').to_numpy()

    n_components = min(N_COMPONENTS, X.shape[1], int(is_train.sum()))
    if n_components < 2:
        raise ValueError(
            f'Cannot plot a 2D PCA with {X.shape[1]} features and {int(is_train.sum())} train samples'
        )

    if SCALE:
        scaler = StandardScaler().fit(X[is_train])
        X = scaler.transform(X)

    pca = PCA(n_components=n_components).fit(X[is_train])
    coords = pca.transform(X)
    logger.info(f'Explained variance: {np.round(pca.explained_variance_ratio_ * 100, 2)}')
    return coords, pca.explained_variance_ratio_, is_train


def collapse_levels(values):
    """Keep the TOP_N most frequent levels, bucket the rest as 'other' and nulls as 'NA'.

    Returns (labels array, ordered list of coloured levels, n_levels, has_other, has_na).
    """
    series = pl.Series(values)
    non_null = series.drop_nulls()
    n_levels = non_null.n_unique()
    vc = non_null.value_counts(sort=True)
    level_col, count_col = vc.columns[0], vc.columns[1]
    # sort by count desc, then name for determinism
    vc = vc.sort([count_col, level_col], descending=[True, False])
    top_levels = vc[level_col].head(TOP_N).to_list()

    labels = np.array(
        [
            NA_LABEL if v is None else (v if v in top_levels else OTHER_LABEL)
            for v in series.to_list()
        ],
        dtype=object,
    )
    return labels, top_levels, n_levels, bool((labels == OTHER_LABEL).any()), bool((labels == NA_LABEL).any())


def get_colors(n):
    """Qualitative palette with no greys (reserved for 'other' / 'NA')."""
    tab10, tab20 = plt.get_cmap('tab10'), plt.get_cmap('tab20')
    palette = [tab10(i) for i in range(10) if i != 7]
    palette += [tab20(i) for i in range(1, 20, 2) if i != 15]
    return [palette[i % len(palette)] for i in range(n)]


def get_view_limits(coords):
    """Axis limits from pooled percentiles so a few outliers do not squash the plot.

    Returns (xlim, ylim, n_outside); limits are None when clipping is disabled.
    """
    if not CLIP_PERCENTILE:
        return None, None, 0
    lo, hi = CLIP_PERCENTILE, 100 - CLIP_PERCENTILE
    limits = []
    for i in range(2):
        a, b = np.percentile(coords[:, i], [lo, hi])
        pad = 0.1 * (b - a if b > a else 1.0)
        limits.append((a - pad, b + pad))
    xlim, ylim = limits
    outside = (
        (coords[:, 0] < xlim[0]) | (coords[:, 0] > xlim[1])
        | (coords[:, 1] < ylim[0]) | (coords[:, 1] > ylim[1])
    )
    return xlim, ylim, int(outside.sum())


def plot_factor(ax, coords, is_train, factor_values, factor_name, evr, xlim=None, ylim=None):
    labels, top_levels, n_levels, has_other, has_na = collapse_levels(factor_values)
    colors = dict(zip(top_levels, get_colors(len(top_levels))))

    # background groups first (NA, other), then coloured levels on top
    draw_order = []
    if has_na:
        draw_order.append((NA_LABEL, NA_COLOR))
    if has_other:
        draw_order.append((OTHER_LABEL, OTHER_COLOR))
    draw_order += [(lvl, colors[lvl]) for lvl in reversed(top_levels)]

    for level, color in draw_order:
        is_bg = level in (NA_LABEL, OTHER_LABEL)
        in_level = labels == level
        for mask, marker, edge in ((is_train, 'o', 'none'), (~is_train, '^', 'k')):
            sel = in_level & mask
            if not sel.any():
                continue
            ax.scatter(
                coords[sel, 0], coords[sel, 1],
                s=14 if marker == 'o' else 20,
                c=[color], marker=marker,
                alpha=0.5 if is_bg else 0.8,
                edgecolors=edge, linewidths=0.4,
                rasterized=True,
            )

    if xlim is not None:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    ax.set_xlabel(f'PC1 ({evr[0] * 100:.1f}%)')
    ax.set_ylabel(f'PC2 ({evr[1] * 100:.1f}%)')

    if n_levels > TOP_N:
        ax.set_title(f'{factor_name} ({n_levels} levels, top {TOP_N} shown)')
    else:
        ax.set_title(f'{factor_name} ({n_levels} levels)')

    n_legend = len(top_levels) + int(has_other) + int(has_na)
    if n_legend <= LEGEND_MAX_LEVELS:
        handles = [
            Line2D([0], [0], marker='o', linestyle='', markersize=5, color=colors[lvl], label=str(lvl))
            for lvl in top_levels
        ]
        if has_other:
            handles.append(Line2D([0], [0], marker='o', linestyle='', markersize=5,
                                  color=OTHER_COLOR, label=OTHER_LABEL))
        if has_na:
            handles.append(Line2D([0], [0], marker='o', linestyle='', markersize=5,
                                  color=NA_COLOR, label=NA_LABEL))
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
                  fontsize='x-small', frameon=False)
    else:
        logger.info(f'Omitting legend for {factor_name}: {n_legend} entries')


def main():
    logger.info('Loading data...')
    data, feature_cols = load_data()

    logger.info('Running PCA...')
    coords, evr, is_train = run_pca(data, feature_cols)

    xlim, ylim, n_outside = get_view_limits(coords)
    if n_outside:
        logger.info(f'{n_outside} outlying points fall outside the plotted axis limits')

    n = len(GROUP_FACTORS) + 1          # + one panel coloured by the label itself
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(7 * ncols, 5 * nrows),
        constrained_layout=True, squeeze=False,
    )
    flat_axes = axes.ravel()

    for ax, factor in zip(flat_axes, GROUP_FACTORS):
        logger.info(f'Plotting {factor}...')
        plot_factor(ax, coords, is_train, data[factor].to_list(), factor, evr, xlim, ylim)

    # label panel: the modelled value as a continuous colour map (clipped to the 1st-99th percentile)
    ax = flat_axes[len(GROUP_FACTORS)]
    y = data['target'].to_numpy().astype(float)
    lo, hi = np.percentile(y, [1, 99])
    order = np.argsort(y)                                   # high values drawn last
    for mask, marker, edge, size in ((is_train, 'o', 'none', 14), (~is_train, '^', 'k', 20)):
        idx = [i for i in order if mask[i]]
        sc = ax.scatter(coords[idx, 0], coords[idx, 1], c=y[idx], cmap='viridis', vmin=lo, vmax=hi, s=size,
                        marker=marker, edgecolors=edge, linewidths=0.4, alpha=0.85, rasterized=True)
    if xlim is not None:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    ax.set_xlabel(f'PC1 ({evr[0] * 100:.1f}%)')
    ax.set_ylabel(f'PC2 ({evr[1] * 100:.1f}%)')
    ax.set_title(f'label: {TARGET_MAP.get(TARGET, TARGET)}')
    fig.colorbar(sc, ax=ax, shrink=0.8, label=TARGET_MAP.get(TARGET, TARGET))

    for ax in flat_axes[n:]:
        ax.set_visible(False)

    # marker key for train vs test
    split_handles = [
        Line2D([0], [0], marker='o', linestyle='', markersize=5, color='grey', label='train'),
        Line2D([0], [0], marker='^', linestyle='', markersize=6, markerfacecolor='grey',
               markeredgecolor='k', label='test (projected)'),
    ]
    fig.legend(handles=split_handles, loc='outside lower center', ncol=2, frameon=False)

    target_name = TARGET_MAP.get(TARGET, TARGET)
    fig.suptitle(
        f'PCA of selected features: {FEATURE_TYPE} {SUB_TYPE}, {target_name}\n'
        f'({len(feature_cols)} features, {int(is_train.sum())} train / {int((~is_train).sum())} test samples)'
        + (f'\n{n_outside} outlying points outside the axis limits are not shown' if n_outside else '')
    )

    os.makedirs(os.path.dirname(IMAGE), exist_ok=True)
    fig.savefig(IMAGE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    logger.info(f'Saved {IMAGE}')


if __name__ == '__main__':
    main()
