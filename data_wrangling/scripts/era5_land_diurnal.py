"""
Download one year of global ERA5-Land soil temperature as the average day of every month (monthly means by hour of day) and keep the
typical daily swing (warmest hour minus coldest hour) per level: its mean over the 12 months and its largest month. The swing of a
single sampling day (land_annotations.py) is mostly weather; this is what a soil community normally experiences.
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
# 0-7 and 7-28 cm only: the daily swing has all but vanished below that, and each extra level adds 288 global fields per year
LEVELS          = [1, 2]
N_MONTHS        = 12
N_HOURS         = 24

# functions
# ---------

def download_year(
    year:       int,
    path:       str,
    ) ->        None:
    """Download the average day of every month of one year for the whole globe."""
    cdsapi.Client(quiet=True, progress=False).retrieve(
        'reanalysis-era5-land-monthly-means',
        {
            'product_type':     'monthly_averaged_reanalysis_by_hour_of_day',
            'variable':         [f'soil_temperature_level_{level}' for level in LEVELS],
            'year':             year,
            'month':            [f'{month:02d}' for month in range(1, N_MONTHS + 1)],
            'time':             [f'{hour:02d}:00' for hour in range(N_HOURS)],
            'data_format':      'netcdf',
            'download_format':  'unarchived',
        },
        path)


def month_steps(
    raw:        nc.Dataset,
    ) ->        list:
    """Positions of the 24 hours of each month on the time axis."""
    name  = 'valid_time' if 'valid_time' in raw.variables else 'time'
    time  = raw.variables[name]
    dates = nc.num2date(time[:], time.units)
    steps = [[i for i, date in enumerate(dates) if date.month == month] for month in range(1, N_MONTHS + 1)]
    if any(len(month) != N_HOURS for month in steps):
        raise ValueError(f'expected {N_HOURS} hours in each month, found {[len(month) for month in steps]}')
    return steps


def summarise_year(
    raw_path:       str,
    output_path:    str,
    ) ->            None:
    """Write the mean and largest monthly daily swing of every level in degrees C, with masked (sea) cells as NaN."""
    with nc.Dataset(raw_path) as raw, nc.Dataset(output_path, 'w') as out:
        out.createDimension('latitude',  raw.variables['latitude'].size)
        out.createDimension('longitude', raw.variables['longitude'].size)
        for name in ('latitude', 'longitude'):
            out.createVariable(name, 'f4', (name,))[:] = raw.variables[name][:]

        steps = month_steps(raw)
        for level in LEVELS:
            # one month at a time: all 288 global fields at once would need several GB per level
            swings = []
            for month in steps:
                day = raw.variables[f'stl{level}'][month]
                swings.append(np.ma.filled((day.max(axis=0) - day.min(axis=0)).astype(np.float32), np.nan))
            swings = np.stack(swings)

            for stat, values in (('mean', swings.mean(axis=0)), ('max', swings.max(axis=0))):
                variable = out.createVariable(f'stl{level}_diurnal_{stat}', 'f4', ('latitude', 'longitude'), zlib=True, fill_value=np.nan)
                variable[:] = values


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_path = os.path.join(tmp_dir, f'era5_land_diurnal_{YEAR}.nc')
        logger.info(f'Downloading ERA5-Land hour-of-day means for {YEAR}...')
        download_year(YEAR, raw_path)
        logger.info('Summarising the typical daily swing...')
        summarise_year(raw_path, OUTPUT)
    logger.info(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main()
