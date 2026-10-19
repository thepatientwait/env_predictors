import os

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(script_name)

TOP_MODELS_CSV = str(snakemake.input.top_models)
OGT_TEMP_PAIRS_CSV = str(snakemake.input.ogt_temp_pairs)

TEST_LOGO_SCATTER_PNG = str(snakemake.output.test_logo_scatter)
OGT_TEMP_SCATTER_PNG = str(snakemake.output.ogt_temp_scatter)

MPL_STYLE = str(snakemake.params.mpl_style)


def _apply_style():
    plt.style.use("default")
    style_path = os.path.expanduser(MPL_STYLE)
    if os.path.exists(style_path):
        plt.style.use(style_path)


def _plot_test_vs_logo():
    df = pl.read_csv(TOP_MODELS_CSV)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    if df.height == 0:
        ax.text(0.5, 0.5, "No top model data available", ha="center", va="center")
        ax.set_axis_off()
    else:
        sns.scatterplot(
            data=df.to_pandas(),
            x="logo_r2",
            y="test_r2",
            hue="target",
            style="model",
            s=100,
            ax=ax,
        )
        low = min(df.select(pl.min("logo_r2")).item(), df.select(pl.min("test_r2")).item())
        high = max(df.select(pl.max("logo_r2")).item(), df.select(pl.max("test_r2")).item())
        pad = (high - low) * 0.05 if high > low else 0.05
        ax.plot([low - pad, high + pad], [low - pad, high + pad], linestyle="--", color="gray")
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel("LOGO R2")
        ax.set_ylabel("Test R2")
        ax.set_title("Top models: LOGO vs Test")

    os.makedirs(os.path.dirname(TEST_LOGO_SCATTER_PNG), exist_ok=True)
    fig.savefig(TEST_LOGO_SCATTER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_ogt_vs_temp():
    pairs = pl.read_csv(OGT_TEMP_PAIRS_CSV)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    if pairs.height == 0:
        ax.text(0.5, 0.5, "OGT pairs unavailable", ha="center", va="center")
        ax.set_axis_off()
    else:
        sns.regplot(
            data=pairs.to_pandas(),
            x="temp",
            y="ogt",
            scatter_kws={"s": 12, "alpha": 0.45},
            line_kws={"color": "crimson", "linewidth": 2},
            ax=ax,
        )
        corr = pairs.select(pl.corr("temp", "ogt")).item()
        ax.set_xlabel("Sample temperature")
        ax.set_ylabel("Predicted OGT")
        ax.set_title(f"OGT vs sample temperature (r={corr:.3f})" if corr is not None else "OGT vs sample temperature")

    os.makedirs(os.path.dirname(OGT_TEMP_SCATTER_PNG), exist_ok=True)
    fig.savefig(OGT_TEMP_SCATTER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    logger.info("Generating core downstream figures...")
    _apply_style()
    _plot_test_vs_logo()
    _plot_ogt_vs_temp()
    logger.info("Core figure generation complete")


if __name__ == "__main__":
    main()
