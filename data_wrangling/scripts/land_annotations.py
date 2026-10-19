"""
This script is used to annotate land samples with pH and temperature estimates.

"""
# imports
# -------
import polars   as pl
import netCDF4  as nc
import numpy    as np

import joblib
import contextlib
import rasterio
import rasterio.warp
import logging
import cdsapi
import concurrent.futures
import os
import sys
import warnings
import tempfile
from datetime import datetime, timezone

from joblib         import Parallel, delayed
from tqdm           import tqdm
from collections    import defaultdict

from typing     import List, Dict, Tuple, Any

from utils import CacheManager

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
METADATA                = snakemake.input['filtered_samples']

THREADS                 = snakemake.threads

OUTPUT                  = snakemake.output['output']

CACHE_DIR               = os.path.join(os.path.dirname(OUTPUT) or os.getcwd(), '.cache')
cache_manager           = CacheManager(logger=logger, cache_dir=CACHE_DIR)

# constants
# ---------

# Buffer (degrees) added around the min/max lat/lon of a batch so that
# boundary grid cells aren't dropped due to how the CDS API rounds/clips
# the requested area.
BBOX_BUFFER = 0.05

ANNUAL_SCHEMA = {
    'grid_lat':       pl.Float64,
    'grid_lon':       pl.Float64,
    'year':           pl.Int64,
    'month':          pl.Int64,
    'depth_bin':      pl.Utf8,
    'annual_average': pl.Float64,
    'sample_month':   pl.Float64,
    'min_month':      pl.Float64,
    'max_month':      pl.Float64,
}

DAILY_SCHEMA = {
    'grid_lat':      pl.Float64,
    'grid_lon':      pl.Float64,
    'year':          pl.Int64,
    'month':         pl.Int64,
    'day':           pl.Int64,
    'depth_bin':     pl.Utf8,
    'daily_average': pl.Float64,
    'daily_min':     pl.Float64,
    'daily_max':     pl.Float64,
}

# functions
# ---------

def get_soil_samples(
    metadata:   pl.DataFrame,
    ) ->        pl.DataFrame:
    """Filter the metadata to only include soil samples and convert the depth to cm."""

    return (
        metadata
        .filter(pl.col('domain') == 'terrestrial')
        .select(
            pl.col('acc'), 
            pl.col('latitude'), 
            pl.col('longitude'),
            pl.col('year'),
            pl.col('month'),
            pl.col('day'),
            pl.col('organism'),
            pl.when((pl.col('depth_m') < 2) & (pl.col('depth_m') >= 0.01))
              .then(pl.col('depth_m') * 100)
              .when(pl.col('depth_m') < 0.01)
              .then(pl.col('depth_m') * 1000)
              .otherwise(pl.col('depth_m'))
              .fill_null(0)
              .alias('depth_cm')    
            )
        .drop_nulls(subset=['latitude', 'longitude', 'depth_cm'])
        .unique()
        )

def bin_depths(
    soil_samples:   pl.DataFrame,
    bin_edges:      list,
    bin_labels:     list,
    ) ->            pl.DataFrame:
    """Bin the soil samples by depth."""

    return soil_samples.with_columns(
        pl.col('depth_cm')
        .fill_null(0)
        .cut(
            breaks=bin_edges,
            labels=bin_labels,
            left_closed=True
        )
        .cast(pl.Utf8)
        .alias('depth_bin')
    )


def query_olm_depth(
    samples_with_bins:  pl.DataFrame,
    depth_bin:          str,
    ) ->                pl.DataFrame:
    """Query the Open Land Maps for pH values at the given depth bin."""

    targets = samples_with_bins.filter(pl.col('depth_bin') == depth_bin)
    coords  = targets.select('longitude', 'latitude').to_numpy()
    acc     = targets['acc'].to_list()

    gdal_env = {
        'GDAL_HTTP_MAX_RETRY': '5',
        'GDAL_HTTP_RETRY_DELAY': '2',
        'VSI_CACHE': 'TRUE',
        'CPL_VSIL_CURL_ALLOWED_EXTENSIONS': 'tif',
        'GDAL_DISABLE_READDIR_ON_OPEN': 'EMPTY_DIR',
    }
    
    with rasterio.Env(**gdal_env):
        with rasterio.open(
            f'https://zenodo.org/records/2525664/files/sol_ph.h2o_usda.4c1a2a_m_250m_b{depth_bin}_1950..2017_v0.2.tif',
            num_threads=THREADS
            ) as source:
            # Convert the coordinates to the raster's CRS
            x_coords, y_coords = rasterio.warp.transform('EPSG:4326', source.crs, coords[:, 0], coords[:, 1])
            coords = np.array([x_coords, y_coords])

            # Sample the raster at the given coordinates
            ph_values = list(source.sample(coords.transpose(), 1))

    # Convert the sampled values to a DataFrame
    ph_from_map = (
        pl 
        .DataFrame(
            data={
                'acc'       : acc,
                'ph_olm'    : [val[0] for val in ph_values]},
            schema={
                'acc'       : pl.Utf8,
                'ph_olm'    : pl.Float64
            }) 
        .with_columns(
            pl.when(pl.col('ph_olm') == 255)
              .then(pl.lit(None).alias('ph_olm'))
              .otherwise(pl.col('ph_olm') / 10))
        )

    return ph_from_map

def query_open_land_maps(
    samples_with_bins:  pl.DataFrame,
    ) ->                pl.DataFrame:
    """Query the Open Land Maps for pH values for all depth bins."""

    depth_bins = samples_with_bins['depth_bin'].unique().to_list()

    results = []

    for depth_bin in tqdm(
            depth_bins,
            desc=f"[{logger_name}] Querying pH values from OLM", 
            position=tqdm._get_free_pos()):
        results.append(query_olm_depth(samples_with_bins, depth_bin))

    return pl.concat(results)


def _bbox(lats: List[float], lons: List[float]) -> List[float]:
    """Return a [north, west, south, east] CDS area covering all points, with a small buffer."""
    return [
        max(lats) + BBOX_BUFFER,
        min(lons) - BBOX_BUFFER,
        min(lats) - BBOX_BUFFER,
        max(lons) + BBOX_BUFFER,
    ]


@cache_manager.cache_results
def query_era5_land_annual_batch(
    year:           int,
    group_targets:  List[Dict[str, Any]],
    c:              cdsapi.Client,
    ) ->            pl.DataFrame:
    """
    Make a single ERA5-Land monthly-means query covering the bounding box of
    every (lat, lon) in `group_targets` and every depth bin needed for this
    year (fetched together as a list of variables in one request), then use
    `nc` to pull out the annual average, the requested sample month, and the
    min/max monthly temperatures for each individual point/month/depth.

    `group_targets` entries must have unique
    (grid_lat, grid_lon, month, depth_bin) combinations -- callers should
    de-duplicate before invoking this, since day doesn't affect the annual
    result and duplicate rows here would fan out on the later join.
    """
    lats    = [t['grid_lat'] for t in group_targets]
    lons    = [t['grid_lon'] for t in group_targets]
    depths  = sorted({t['depth_bin'] for t in group_targets})

    with tempfile.NamedTemporaryFile() as tmp_file:
        try:
            c.retrieve(
                'reanalysis-era5-land-monthly-means',
                {
                    'product_type': 'monthly_averaged_reanalysis',
                    'area': _bbox(lats, lons),
                    'variable': depths,
                    'year': year,
                    'month': [
                        '01', '02', '03',
                        '04', '05', '06',
                        '07', '08', '09',
                        '10', '11', '12',
                    ],
                    'data_format': 'netcdf',
                    'download_format': 'unarchived',
                    'time': '00:00',
                },
                tmp_file.name)

        except Exception as e:
            print(f"Failed to retrieve annual data for\n"
                  f"year:     {year}\n"
                  f"depths:   {depths}\n"
                  f"n_points: {len(group_targets)}")
            print(f"Exception: {e}")
            raise

        with nc.Dataset(tmp_file.name) as ds:
            grid_lats = ds.variables['latitude'][:]
            grid_lons = ds.variables['longitude'][:]

            rows = []
            n_masked = 0
            for t in group_targets:
                lat_idx  = int(np.argmin(np.abs(grid_lats - t['grid_lat'])))
                lon_idx  = int(np.argmin(np.abs(grid_lons - t['grid_lon'])))
                var_name = f"stl{t['depth_bin'][-1]}"

                # Pull only this point's 12-month time-series, not the whole
                # spatial grid, and convert masked (e.g. ocean/no-data) cells
                # to NaN up front so downstream float() calls never touch a
                # numpy.ma masked scalar -- that conversion raises a
                # UserWarning ("converting a masked element to nan"), which
                # main()'s warnings.simplefilter('error', UserWarning) turns
                # into a hard exception.
                raw   = ds.variables[var_name][:, lat_idx, lon_idx]
                point = np.ma.filled(raw.astype(np.float64), np.nan) - 273.15
                fully_masked = np.all(np.isnan(point))

                if fully_masked:
                    n_masked += 1

                rows.append({
                    'grid_lat':       t['grid_lat'],
                    'grid_lon':       t['grid_lon'],
                    'year':           year,
                    'month':          t['month'],
                    'depth_bin':      t['depth_bin'],
                    'annual_average': float(np.nanmean(point)) if not fully_masked else float('nan'),
                    'sample_month':   float(point[t['month'] - 1]),
                    'min_month':      float(np.nanmin(point)) if not fully_masked else float('nan'),
                    'max_month':      float(np.nanmax(point)) if not fully_masked else float('nan'),
                })

            if n_masked:
                print(f"[annual year={year}] {n_masked}/{len(group_targets)} points had "
                      f"no ERA5-Land coverage (fully masked, e.g. over water) -> NaN")

    return pl.DataFrame(data=rows, schema=ANNUAL_SCHEMA)


def _get_time_variable(ds: nc.Dataset):
    """Return the time coordinate variable from a CDS NetCDF file.

    Newer ERA5-Land downloads expose ``valid_time`` instead of ``time``.
    """
    for name in ('time', 'valid_time', 'forecast_reference_time'):
        if name in ds.variables:
            return ds.variables[name]
    raise KeyError(
        f"Could not find a time coordinate in ERA5-Land file; available variables: {list(ds.variables.keys())}"
    )


def _decode_times(time_var) -> List[Any]:
    """Decode the CDS time coordinate into Python datetime objects.

    Some newer files expose integer epoch-like values under ``valid_time``.
    When units are present, netCDF4 can decode them directly; otherwise we
    fall back to a UTC timestamp conversion.
    """
    units = getattr(time_var, 'units', None)
    calendar = getattr(time_var, 'calendar', 'standard')

    if units:
        return nc.num2date(time_var[:], units, calendar=calendar)

    return [datetime.fromtimestamp(int(v), tz=timezone.utc) for v in time_var[:]]


@cache_manager.cache_results
def query_era5_land_daily_batch(
    year:           int,
    month:          int,
    group_targets:  List[Dict[str, Any]],
    c:              cdsapi.Client,
    ) ->            pl.DataFrame:
    """
    Make a single ERA5-Land hourly query covering the bounding box of every
    (lat, lon), every day, and every depth bin needed for this (year, month)
    (days and variables both fetched together as lists in one request), then
    use `nc` to pull out the daily average and min/max temperature for each
    individual point/day/depth by matching the decoded time axis back to
    each requested day.

    `group_targets` entries must have unique
    (grid_lat, grid_lon, day, depth_bin) combinations.
    """
    lats    = [t['grid_lat'] for t in group_targets]
    lons    = [t['grid_lon'] for t in group_targets]
    days    = sorted({t['day'] for t in group_targets})
    depths  = sorted({t['depth_bin'] for t in group_targets})

    with tempfile.NamedTemporaryFile() as tmp_file:
        try:
            c.retrieve(
                'reanalysis-era5-land',
                {
                    'area': _bbox(lats, lons),
                    'variable': depths,
                    'year': year,
                    'month': f'{month:02d}',
                    'day': [f'{d:02d}' for d in days],
                    'data_format': 'netcdf',
                    'download_format': 'unarchived',
                    'time': [
                        '00:00', '01:00', '02:00',
                        '03:00', '04:00', '05:00',
                        '06:00', '07:00', '08:00',
                        '09:00', '10:00', '11:00',
                        '12:00', '13:00', '14:00',
                        '15:00', '16:00', '17:00',
                        '18:00', '19:00', '20:00',
                        '21:00', '22:00', '23:00',
                    ],
                },
                tmp_file.name)

        except Exception as e:
            print(f"Failed to retrieve daily data for\n"
                  f"year:     {year}\n"
                  f"month:    {month}\n"
                  f"days:     {days}\n"
                  f"depths:   {depths}\n"
                  f"n_points: {len(group_targets)}")
            print(f"Exception: {e}")
            raise

        with nc.Dataset(tmp_file.name) as ds:
            grid_lats = ds.variables['latitude'][:]
            grid_lons = ds.variables['longitude'][:]

            # Decode the time axis so each hourly step can be matched back to
            # the day it belongs to, regardless of how CDS orders the output.
            time_var = _get_time_variable(ds)
            times = _decode_times(time_var)
            day_masks = {d: np.array([getattr(t, 'day', None) == d for t in times]) for d in days}

            rows = []
            n_masked = 0
            for t in group_targets:
                lat_idx  = int(np.argmin(np.abs(grid_lats - t['grid_lat'])))
                lon_idx  = int(np.argmin(np.abs(grid_lons - t['grid_lon'])))
                var_name = f"stl{t['depth_bin'][-1]}"

                # Pull only this point/day's hourly time-series, and convert
                # masked (e.g. ocean/no-data) cells to NaN up front -- see
                # the annual function above for why this matters.
                raw        = ds.variables[var_name][day_masks[t['day']], lat_idx, lon_idx]
                day_values = np.ma.filled(raw.astype(np.float64), np.nan) - 273.15
                fully_masked = np.all(np.isnan(day_values))

                if fully_masked:
                    n_masked += 1

                rows.append({
                    'grid_lat':      t['grid_lat'],
                    'grid_lon':      t['grid_lon'],
                    'year':          year,
                    'month':         month,
                    'day':           t['day'],
                    'depth_bin':     t['depth_bin'],
                    'daily_average': float(np.nanmean(day_values)) if not fully_masked else float('nan'),
                    'daily_min':     float(np.nanmin(day_values)) if not fully_masked else float('nan'),
                    'daily_max':     float(np.nanmax(day_values)) if not fully_masked else float('nan'),
                })

            if n_masked:
                print(f"[daily year={year} month={month}] {n_masked}/{len(group_targets)} points had "
                      f"no ERA5-Land coverage (fully masked, e.g. over water) -> NaN")

    return pl.DataFrame(data=rows, schema=DAILY_SCHEMA)


def parse_era5_land_queries(
    samples_with_bins: pl.DataFrame,
    c: cdsapi.Client = None,
    ) -> pl.DataFrame:
    """
    Query the ERA5-Land dataset for the given samples, batching requests so
    that only one API call is made per year for annual data and one per
    (year, month) for daily data -- each covering the bounding box of every
    point needed and every depth bin/day needed, parsed back out with `nc`.

    Runs in two sequential concurrent passes: all annual queries first, then
    all daily queries, joining each set of results back onto the original
    rows once its pass completes.
    """

    df = samples_with_bins.drop_nulls().with_columns(
        pl.col("latitude").round(1).alias("grid_lat"),
        pl.col("longitude").round(1).alias("grid_lon"),
    )

    # Group by unique grid coordinates and dates to deduplicate queries
    query_cols = ["grid_lat", "grid_lon", "year", "month", "day", "depth_bin"]
    unique_targets = df.select(query_cols).unique().to_dicts()

    # Annual: one query per year. day doesn't affect the annual result, so
    # (lat, lon, month, depth) is de-duplicated within each year to avoid
    # duplicate join keys / row fan-out later.
    annual_keys: Dict[int, set] = defaultdict(set)
    # Daily: one query per (year, month). (lat, lon, day, depth) is already
    # unique within a group because `unique_targets` is unique across all
    # six query_cols.
    daily_keys: Dict[Tuple[int, int], set] = defaultdict(set)

    for t in unique_targets:
        annual_keys[t['year']].add((t['grid_lat'], t['grid_lon'], t['month'], t['depth_bin']))
        daily_keys[(t['year'], t['month'])].add((t['grid_lat'], t['grid_lon'], t['day'], t['depth_bin']))

    annual_groups = {
        year: [{'grid_lat': la, 'grid_lon': lo, 'month': mo, 'depth_bin': db} for (la, lo, mo, db) in combos]
        for year, combos in annual_keys.items()
    }
    daily_groups = {
        key: [{'grid_lat': la, 'grid_lon': lo, 'day': d, 'depth_bin': db} for (la, lo, d, db) in combos]
        for key, combos in daily_keys.items()
    }

    # --- pass 1: annual queries, concurrent --------------------------------
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        tasks = {
            executor.submit(query_era5_land_annual_batch, year, targets, c): year
            for year, targets in annual_groups.items()
        }
        annual_results = []
        for future in tqdm(
            concurrent.futures.as_completed(tasks),
            total=len(tasks),
            desc=f"[{logger_name}] Querying ERA5-Land annual data",
            position=tqdm._get_free_pos(),
        ):
            key = tasks[future]
            try:
                annual_results.append(future.result())
            except Exception as e:
                print(f"Annual query failed for year={key}: {e}")

    annual_df = pl.concat(annual_results) if annual_results else pl.DataFrame(schema=ANNUAL_SCHEMA)

    # --- pass 2: daily queries, concurrent ----------------------------------
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        tasks = {
            executor.submit(query_era5_land_daily_batch, year, month, targets, c): (year, month)
            for (year, month), targets in daily_groups.items()
        }
        daily_results = []
        for future in tqdm(
            concurrent.futures.as_completed(tasks),
            total=len(tasks),
            desc=f"[{logger_name}] Querying ERA5-Land daily data",
            position=tqdm._get_free_pos(),
        ):
            key = tasks[future]
            try:
                daily_results.append(future.result())
            except Exception as e:
                print(f"Daily query failed for (year, month)={key}: {e}")

    daily_df = pl.concat(daily_results) if daily_results else pl.DataFrame(schema=DAILY_SCHEMA)

    # --- join each result set back onto the original rows, sequentially ----
    result = df.join(
        annual_df,
        on=["grid_lat", "grid_lon", "year", "month", "depth_bin"],
        how="left",
    )
    result = result.join(
        daily_df,
        on=["grid_lat", "grid_lon", "year", "month", "day", "depth_bin"],
        how="left",
    )

    return result


def main():
    warnings.simplefilter('error', UserWarning)

    logger.info(f"Getting soil samples...")
    samples         = pl.read_csv(METADATA)
    soil_samples    = get_soil_samples(samples)

    logger.info(f"Found {len(soil_samples)} soil samples...")

    ph_checkpoint = os.path.join(os.path.dirname(OUTPUT), "soil_ph_annotations.csv")
    temp_checkpoint = os.path.join(os.path.dirname(OUTPUT), "soil_temp_annotations.csv")

    if os.path.exists(ph_checkpoint):
        logger.info(f"Loading soil pH annotations from checkpoint {ph_checkpoint}...")
        soil_ph = pl.read_csv(ph_checkpoint)
    else:
        logger.info(f"Querying Open Land Maps for pH values...")
        bin_edges           = [10, 30, 60, 100, 200]
        bin_labels          = ['0..0cm', '10..10cm', '30..30cm', '60..60cm', '100..100cm', '200..200cm']
        samples_with_bins   = bin_depths(soil_samples, bin_edges, bin_labels)
        soil_ph             = query_open_land_maps(samples_with_bins)

        soil_ph.write_csv(ph_checkpoint)

    if os.path.exists(temp_checkpoint):
        logger.info(f"Loading soil temperature annotations from checkpoint {temp_checkpoint}...")
        soil_temp = pl.read_csv(temp_checkpoint)
    else:
        logger.info(f"Querying ERA5-Land for soil temperature values...")
        c                   = cdsapi.Client(quiet=True, progress=False)
        bin_edges           = [7, 28, 100]
        bin_labels          = [f"soil_temperature_level_{idx+1}" for idx in range(len(bin_edges) + 1)]
        samples_with_bins   = bin_depths(soil_samples, bin_edges, bin_labels)
        soil_temp           = parse_era5_land_queries(samples_with_bins, c)

        soil_temp.write_csv(temp_checkpoint)


    logger.info(f"Combining annotations...")
    soil_annotations = (
        soil_ph
        .join(soil_temp, on='acc', how='full', coalesce=True)
        )

    logger.info(f"Writing annotations to {OUTPUT}...")
    soil_annotations.fill_nan(None).write_csv(OUTPUT)

    os.remove(ph_checkpoint)
    os.remove(temp_checkpoint)

    logger.info(f"Done!")


if __name__ == '__main__':
    main()