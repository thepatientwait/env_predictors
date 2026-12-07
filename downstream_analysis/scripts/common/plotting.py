"""Matplotlib helpers: style, figure sizes, panel labels, saving, hexbin panels."""
import logging
import os
import string

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm

# fontTools (used for PDF/SVG font subsetting) logs thousands of INFO lines
for _name in ("fontTools", "matplotlib"):
    logging.getLogger(_name).setLevel(logging.WARNING)

MM = 1 / 25.4

# Two themes share all plotting code. The matplotlib style file sets fonts/axes; this dict
# holds the colours that scripts choose themselves (so they stay legible on a dark canvas).
THEMES = {
    "print": dict(
        scale=1.0, fg="black", bg="white", muted="0.6", cmap="inferno_r", land="#e6e6e6",
        land_edge="#9a9a9a", ref_line="#7272a1", fit_line="#c0392b", remap={}),
    "duotone": dict(
        scale=1.7, fg="#bebeef", bg="#1d1d24", muted="#5b5b7b", cmap="inferno_r", land="#2c2c3a",
        land_edge="#5b5b7b", ref_line="#8686cb", fit_line="#fe7734",
        remap={"#0072B2": "#8686cb", "#E69F00": "#fe7734", "#009E73": "#bebeef", "#CC79A7": "#c8639f",
               "#D55E00": "#e0402a", "#8c564b": "#7272a1", "#56B4E9": "#a9a9e0", "#000000": "#bebeef"}),
}
THEME = dict(THEMES["print"], name="print")


def apply_style(style_path):
    """Apply a matplotlib style file and select the matching colour theme by file name."""
    path = os.path.expanduser(style_path or "")
    if not os.path.exists(path):
        raise FileNotFoundError(f"matplotlib style not found: {style_path}")
    plt.style.use("default")
    plt.style.use(path)
    name = "duotone" if "duotone" in os.path.basename(path) else "print"
    THEME.clear()
    THEME.update(THEMES[name], name=name)
    return name


def tc(color):
    """Theme-adjust a colour (identity for the print theme)."""
    return THEME["remap"].get(color, color) if isinstance(color, str) else color


def S(x):
    """Scale a font size / marker size / line width for the current theme."""
    return x * THEME["scale"]


def fig_width(vis_cfg, columns="double"):
    mm = vis_cfg["double_column_mm" if columns == "double" else "single_column_mm"]
    return mm * MM


def fig_height(vis_cfg, inches):
    """Heights are authored for the 180 mm print layout; scale them with the width."""
    return inches * vis_cfg["double_column_mm"] / 180.0


def panel_labels(axes, start="A", **kwargs):
    """Bold lowercase-free panel letters in the top-left corner of each axis."""
    letters = string.ascii_uppercase
    first = letters.index(start)

    def label(n):
        """A..Z, then AA, AB, ... (figures with more than 26 panels)."""
        return letters[n] if n < len(letters) else letters[n // len(letters) - 1] + letters[n % len(letters)]

    for i, ax in enumerate(np.ravel(axes)):
        if not ax.get_visible():
            continue
        ax.text(-0.05, 1.08, label(first + i), transform=ax.transAxes,
                fontsize=S(9), fontweight="bold", va="bottom", ha="right", **kwargs)


def save_figure(fig, outputs, dpi=300):
    """Save one figure to every path in `outputs`; format is taken from the extension."""
    for path in outputs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fmt = os.path.splitext(path)[1].lstrip(".")
        fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def density_cmap():
    """Use the same truncated inferno_r palette as the model-training density plots."""
    cmap = plt.get_cmap(THEME["cmap"])
    if THEME["name"] == "duotone":
        start = int(np.floor(0.2 * cmap.N))
        stop = int(np.ceil(0.8 * cmap.N))
        return ListedColormap(cmap(np.arange(start, stop)))
    return ListedColormap(cmap(np.linspace(0.2, 1.0, 256)))


def seq_cmap():
    """Sequential map for a measured value: viridis in print, violet through lavender to orange in duotone."""
    if THEME["name"] == "duotone":
        return LinearSegmentedColormap.from_list("duotone_seq", ["#8686cb", "#bebeef", "#fe7734"])
    return plt.get_cmap("viridis")


def background_cmap():
    """Light-to-dark density for the unlabelled background: greys in print, dim violet in duotone."""
    if THEME["name"] == "duotone":
        return LinearSegmentedColormap.from_list("duotone_bg", ["#2c2c3a", "#8686cb"])
    return plt.get_cmap("Greys")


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
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color=THEME["ref_line"], zorder=2)
    slope, intercept = np.polyfit(real, pred, 1)
    xs = np.array([lo, hi])
    ax.plot(xs, slope * xs + intercept, color=THEME["fit_line"], lw=1.2, alpha=0.8, zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Measured ({units})")
    ax.set_ylabel(f"Predicted ({units})")

    m = regression_metrics(real, pred)
    ax.text(0.97, 0.03, f"$R^2$ = {m['r2']:.2f}\nMAE = {m['mae']:.2f}\n$n$ = {m['n']}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=S(6), zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc=THEME["bg"], ec="none", alpha=0.75))
    return hb


def share_color_limits(collections):
    """Give all hexbin collections the same (log) colour scale."""
    vmax = max(float(np.max(c.get_array())) for c in collections)
    for c in collections:
        c.set_norm(LogNorm(vmin=1, vmax=max(vmax, 2)))
    return LogNorm(vmin=1, vmax=max(vmax, 2))
