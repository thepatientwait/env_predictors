"""Matplotlib helpers: style, figure sizes, panel labels, saving, hexbin panels."""
import logging
import os
import string

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm

# fontTools (used for PDF/SVG font subsetting) logs thousands of INFO lines
for _name in ("fontTools", "matplotlib"):
    logging.getLogger(_name).setLevel(logging.WARNING)

MM = 1 / 25.4


def apply_style(style_path):
    plt.style.use("default")
    if style_path and os.path.exists(os.path.expanduser(style_path)):
        plt.style.use(os.path.expanduser(style_path))
    else:
        raise FileNotFoundError(f"matplotlib style not found: {style_path}")


def fig_width(vis_cfg, columns="double"):
    mm = vis_cfg["double_column_mm" if columns == "double" else "single_column_mm"]
    return mm * MM


def panel_labels(axes, start="A", **kwargs):
    """Bold lowercase-free panel letters in the top-left corner of each axis."""
    letters = string.ascii_uppercase
    first = letters.index(start)
    for i, ax in enumerate(np.ravel(axes)):
        if not ax.get_visible():
            continue
        ax.text(-0.05, 1.08, letters[first + i], transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom", ha="right", **kwargs)


def save_figure(fig, outputs, dpi=300):
    """Save one figure to every path in `outputs`; format is taken from the extension."""
    for path in outputs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fmt = os.path.splitext(path)[1].lstrip(".")
        fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def density_cmap():
    return ListedColormap(plt.get_cmap("inferno_r")(np.linspace(0.2, 1.0, 256)))


def hexbin_panel(ax, real, pred, units, gridsize=40, cmap=None):
    """Hexbin of measured vs predicted with 1:1 line, OLS fit and R2/MAE/n text.

    Returns the hexbin collection; callers should harmonise colour limits with
    `share_color_limits`.
    """
    from common.stats import regression_metrics

    real = np.asarray(real, dtype=float)
    pred = np.asarray(pred, dtype=float)
    both = np.concatenate([real, pred])
    pad = np.ptp(both) * 0.05
    lo, hi = both.min() - pad, both.max() + pad

    hb = ax.hexbin(real, pred, gridsize=gridsize, mincnt=1, linewidths=0.1,
                   extent=(lo, hi, lo, hi), cmap=cmap or density_cmap(),
                   norm=LogNorm(vmin=1), zorder=3)
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="#7272a1", zorder=2)
    slope, intercept = np.polyfit(real, pred, 1)
    xs = np.array([lo, hi])
    ax.plot(xs, slope * xs + intercept, color="#c0392b", lw=1.2, alpha=0.8, zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Measured ({units})")
    ax.set_ylabel(f"Predicted ({units})")

    m = regression_metrics(real, pred)
    ax.text(0.97, 0.03, f"$R^2$ = {m['r2']:.2f}\nMAE = {m['mae']:.2f}\n$n$ = {m['n']}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=6, zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    return hb


def share_color_limits(collections):
    """Give all hexbin collections the same (log) colour scale."""
    vmax = max(float(np.max(c.get_array())) for c in collections)
    for c in collections:
        c.set_norm(LogNorm(vmin=1, vmax=max(vmax, 2)))
    return LogNorm(vmin=1, vmax=max(vmax, 2))
