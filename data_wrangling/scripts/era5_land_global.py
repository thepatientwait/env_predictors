"""
Download one year of global ERA5-Land monthly soil temperature (all four levels) and keep only the yearly mean, hottest-month and
coldest-month maps per level, so the raw download can be deleted. Used to compare the temperatures of our land samples with the whole
land surface (what the samples cover, what they miss).
"""
# imports
# -------
import netCDF4  as nc
import numpy    as np

import cdsapi
import os
import tempfile

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger      = configure_logger(logger_name)

# snakefile parameters
# --------------------
YEAR            = int(snakemake.wildcards['year'])
OUTPUT          = snakemake.output['output']

# constants
# ---------
# ERA5-Land layers: 0-7, 7-28, 28-100 and 100-289 cm, the same levels land_annotations.py uses for the per-sample values
LEVELS          = [1, 2, 3, 4]

# the file must hold exactly one value per month, or the min / max below would not be a monthly extreme
N_MONTHS        = 12

KELVIN          = 273.15

# functions
# ---------

def download_year(
    year:       int,
    path:       str,
    ) ->        None:
    """Download all months and levels of one year for the whole globe (no 'area', unlike land_annotations.py)."""
    cdsapi.Client(quiet=True, progress=False).retrieve(
        'reanalysis-era5-land-monthly-means',
        {
            'product_type':     'monthly_averaged_reanalysis',
            'variable':         [f'soil_temperature_level_{level}' for level in LEVELS],
            'year':             year,
            'month':            [f'{month:02d}' for month in range(1, N_MONTHS + 1)],
            'data_format':      'netcdf',
            'download_format':  'unarchived',
            'time':             '00:00',
        },
        path)


def summarise_year(
    raw_path:       str,
    output_path:    str,
    ) ->            None:
    """Write the yearly mean, hottest month and coldest month of every level, in degrees C, with masked (sea) cells as NaN."""
    with nc.Dataset(raw_path) as raw, nc.Dataset(output_path, 'w') as out:
        out.createDimension('latitude',  raw.variables['latitude'].size)
        out.createDimension('longitude', raw.variables['longitude'].size)
        for name in ('latitude', 'longitude'):
            out.createVariable(name, 'f4', (name,))[:] = raw.variables[name][:]

        for level in LEVELS:
            monthly = raw.variables[f'stl{level}'][:] - KELVIN
            if monthly.shape[0] != N_MONTHS:
                raise ValueError(f'stl{level} has {monthly.shape[0]} time steps, expected {N_MONTHS}')
            for stat, values in (('mean', monthly.mean(axis=0)), ('max', monthly.max(axis=0)), ('min', monthly.min(axis=0))):
                variable = out.createVariable(f'stl{level}_{stat}', 'f4', ('latitude', 'longitude'), zlib=True, fill_value=np.nan)
                variable[:] = np.ma.filled(values.astype(np.float32), np.nan)


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_path = os.path.join(tmp_dir, f'era5_land_{YEAR}.nc')
        logger.info(f'Downloading ERA5-Land soil temperature for {YEAR}...')
        download_year(YEAR, raw_path)
        logger.info('Summarising mean, hottest and coldest month...')
        summarise_year(raw_path, OUTPUT)
    logger.info(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main()
