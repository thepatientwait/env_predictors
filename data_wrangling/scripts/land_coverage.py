"""
How well do our soil samples cover the temperatures of the whole land surface? Per soil level and 5 degC bin, compare the share of land
area with the share of samples (and of sampling sites) for four quantities: annual mean, hottest month, coldest month and annual range.

Land values are averaged over all downloaded ERA5-Land years; each sample keeps the value of its own sampling year (land_labels.csv).
"""
# imports
# -------
import polars   as pl
import netCDF4  as nc
import numpy    as np

import os

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
ERA5_FILES      = list(snakemake.input['era5'])
LAND_LABELS     = snakemake.params['land_labels']
OUTPUT          = snakemake.output['output']

# constants
# ---------
LEVELS          = [1, 2, 3, 4]

# the same 5 degC bins as the niche analysis, wide enough for polar winters and for annual ranges
BIN_EDGES       = np.arange(-70, 85, 5)

# column of land_labels.csv -> the same quantity in the gridded climatology
QUANTITIES      = {
    'annual_mean':      'annual_average',
    'hottest_month':    'max_month',
    'coldest_month':    'min_month',
    'annual_range':     'annual_range',
}

# land_labels.csv holds every terrestrial sample (also freshwater and hot springs), but a soil climatology only describes soil
SOIL_ORGANISMS  = 'soil|rhizosphere|peat|permafrost'

# Antarctica is a large, almost unsampled cold area, so shares are given with and without it
ANTARCTIC_LAT   = -60

# functions
# ---------

def land_climatology(
    paths:          list,
    level:          int,
    ) ->            tuple:
    """Average the yearly mean / max / min maps of one level over all years; returns latitudes and a dict of (lat, lon) arrays."""
    sums = {'annual_mean': 0.0, 'hottest_month': 0.0, 'coldest_month': 0.0}
    for path in paths:
        with nc.Dataset(path) as ds:
            latitudes = np.asarray(ds.variables['latitude'][:])
            for name, stat in (('annual_mean', 'mean'), ('hottest_month', 'max'), ('coldest_month', 'min')):
                sums[name] = sums[name] + np.ma.filled(ds.variables[f'stl{level}_{stat}'][:].astype(np.float64), np.nan)

    maps                 = {name: total / len(paths) for name, total in sums.items()}
    maps['annual_range'] = maps['hottest_month'] - maps['coldest_month']
    return latitudes, maps


def area_shares(
    values:         np.ndarray,
    latitudes:      np.ndarray,
    keep_rows:      np.ndarray,
    ) ->            np.ndarray:
    """Share of land area in each bin; a grid cell's area shrinks with the cosine of its latitude, and sea cells are NaN."""
    weights = np.repeat(np.cos(np.deg2rad(latitudes[keep_rows]))[:, None], values.shape[1], axis=1)
    land    = values[keep_rows]
    is_land = np.isfinite(land)
    area, _ = np.histogram(land[is_land], bins=BIN_EDGES, weights=weights[is_land])
    return area / area.sum()


def sample_counts(
    samples:        pl.DataFrame,
    column:         str,
    ) ->            tuple:
    """Number of samples and of distinct sampling sites (ERA5 grid cells) in each bin."""
    values   = samples.filter(pl.col(column).is_finite())
    sites    = values.unique(subset=['grid_lat', 'grid_lon'])
    n, _     = np.histogram(values[column].to_numpy(), bins=BIN_EDGES)
    n_site, _ = np.histogram(sites[column].to_numpy(), bins=BIN_EDGES)
    return n, n_site


def coverage_table(
    paths:          list,
    labels:         pl.DataFrame,
    ) ->            pl.DataFrame:
    """One row per level, region, quantity and bin."""
    rows = []
    for level in LEVELS:
        logger.info(f'Averaging level {level} over {len(paths)} years...')
        latitudes, maps = land_climatology(paths, level)
        at_level        = labels.filter(pl.col('depth_bin') == f'soil_temperature_level_{level}')

        for region, southern_limit in (('all_land', -90), ('without_antarctica', ANTARCTIC_LAT)):
            keep_rows = latitudes >= southern_limit
            samples   = at_level.filter(pl.col('grid_lat') >= southern_limit)

            for quantity, column in QUANTITIES.items():
                land_share = area_shares(maps[quantity], latitudes, keep_rows)
                n, n_site  = sample_counts(samples, column)
                for i in range(len(BIN_EDGES) - 1):
                    rows.append({
                        'level':            level,
                        'region':           region,
                        'quantity':         quantity,
                        'bin_low':          int(BIN_EDGES[i]),
                        'bin_high':         int(BIN_EDGES[i + 1]),
                        'land_share':       float(land_share[i]),
                        'sample_share':     float(n[i] / max(n.sum(), 1)),
                        'site_share':       float(n_site[i] / max(n_site.sum(), 1)),
                        'n_samples':        int(n[i]),
                        'n_sites':          int(n_site[i]),
                    })

    return pl.DataFrame(rows)


def main():
    logger.info('Loading land sample labels...')
    labels = (
        pl.read_csv(LAND_LABELS, infer_schema_length=10000)
        .filter(pl.col('organism').str.contains(SOIL_ORGANISMS))
        .with_columns((pl.col('max_month') - pl.col('min_month')).alias('annual_range'))
        .fill_nan(None)
    )

    table = coverage_table(ERA5_FILES, labels)
    table.write_csv(OUTPUT)
    logger.info(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main()
