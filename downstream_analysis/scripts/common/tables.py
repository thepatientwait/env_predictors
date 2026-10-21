"""Write tables as CSV and LaTeX (booktabs)."""
import os

import polars as pl

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}",
}


def latex_escape(text):
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def _format(value, digits):
    if value is None:
        return "--"
    if isinstance(value, float):
        return "--" if value != value else f"{value:.{digits}f}"
    return latex_escape(value)


def to_latex(df, caption, label, digits=3, column_format=None):
    cols = df.columns
    if column_format is None:
        column_format = "".join(
            "r" if dtype.is_numeric() else "l" for dtype in df.schema.values()
        )
    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        rf"\begin{{tabular}}{{{column_format}}}", r"\toprule",
        " & ".join(latex_escape(c).replace("R2", "$R^2$") for c in cols) + r" \\", r"\midrule",
    ]
    for row in df.iter_rows():
        lines.append(" & ".join(_format(v, digits) for v in row) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{{latex_escape(caption)}}}", rf"\label{{{label}}}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def write_table(df, stem, caption, label, digits=3, column_format=None, tex_df=None):
    """Write `<stem>.csv` (unrounded) and `<stem>.tex`.

    `tex_df` lets the LaTeX version use a presentation layout (e.g. "0.54 [0.44, 0.63]"
    strings) while the CSV keeps separate numeric columns.
    """
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    df.write_csv(f"{stem}.csv")
    with open(f"{stem}.tex", "w", encoding="utf-8") as handle:
        handle.write(to_latex(tex_df if tex_df is not None else df, caption, label, digits, column_format))
