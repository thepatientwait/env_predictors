"""
Row-by-row reader for very wide CSV tables (thousands of feature columns).

polars keeps a parse buffer per column, so the 14 GB, 8,611-column genome_spot table was OOM-killed at 125 GB when read eagerly and
at 30 GB when streamed. Reading it row by row only holds the rows that are kept.
"""
# imports
# -------
import csv

import numpy    as np
import polars   as pl


# functions
# ---------

def to_floats(
    values: list,
    dtype:  type,
    ) ->    np.ndarray:
    """Convert one row of strings to floats; empty or non-numeric cells become NaN."""

    try:
        return np.array([v if v != '' else 'nan' for v in values]).astype(dtype)
    except ValueError:
        # a stray non-numeric cell (e.g. 'NA') would fail the whole row, so fall back to one cell at a time
        floats = []
        for v in values:
            try:
                floats.append(float(v))
            except ValueError:
                floats.append(np.nan)
        return np.array(floats, dtype=dtype)


def read_wide_csv(
    path:           str,
    columns:        list,
    samples:        set,
    keep_samples:   bool = True,
    dtype:          type = np.float32,
    ) ->            pl.DataFrame:
    """Read `columns` for the rows whose `acc` is in `samples` (or not in it, with keep_samples=False)."""

    with open(path, newline='') as handle:
        reader      = csv.reader(handle)
        header      = next(reader)
        position    = {name: idx for idx, name in enumerate(header)}
        acc_idx     = position['acc']
        column_idx  = [position[c] for c in columns]

        accs = []
        rows = []
        for row in reader:
            if (row[acc_idx] in samples) != keep_samples:
                continue
            accs.append(row[acc_idx])
            rows.append(to_floats([row[i] for i in column_idx], dtype))

    matrix = np.vstack(rows) if rows else np.empty((0, len(columns)), dtype=dtype)

    return (
        pl
        .from_numpy(matrix, schema=columns, orient='row')
        .insert_column(0, pl.Series('acc', accs, dtype=pl.Utf8))
        )
