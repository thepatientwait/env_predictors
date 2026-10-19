"""
This script is used to extract the pH, dissolved oxygen and temperature values
    from .nc files and add them to the data.csv file.
The .nc files are sourced from:
    NOAA World Ocean Atlas 2018
        (https://www.nodc.noaa.gov/OC5/woa18/woa18data.html)
        [dissolved oxygen and temperature];
    GLODAPv2.2022
        (https://www.glodap.info/)
        [pH].
Additional datasets used to adjust the outputs are:
    Ocean Acidification Modelling
        (https://essd.copernicus.org/articles/13/777/2021/);

MEMORY NOTE (see accompanying explanation):
    The original version of this script built three dense
    (41 years x 13 months x ~33 depths x 180 lats x 360 lons) float64 arrays
    (~9 GB each, ~27 GB total) by physically repeating/tiling data along axes
    that don't actually vary (np.repeat / np.tile). This version keeps each
    component (base pH climatology, OA-model delta, mixed-layer mask) at its
    natural, much smaller size and only combines them at the specific sample
    coordinates that are actually needed, instead of on the full global grid.
"""

import polars       as pl
import netCDF4      as nc
import numpy        as np

from datetime   import datetime
from typing     import List, Tuple, Union

import os


# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
INPUT                   = snakemake.input['filtered_samples']
GLODAP_CRUISE           = snakemake.input['glodap_cruise']

WOA_DO                  = snakemake.input['woa_do']
WOA_TEMP                = snakemake.input['woa_temp']
GLODAP_PH               = snakemake.input['glodap_ph']

OA_MODEL                = snakemake.input['oa_model']
MLD_MASK                = snakemake.input['mld_mask']

OUTPUT                  = snakemake.output['output']
GLODAP_OUTPUT           = snakemake.output['glodap_output']

# functions
# ---------
def indexer(
    sample_value:       float,
    value_list:         List[float],
    return_index:       bool = True
    ) ->                int:
    """
    Returns closest index to sample_value if return_index is True,
        otherwise returns the closest value.

    If two numbers are equally close, return the smallest index or value.
    """
    if len(value_list) == 0:
        raise ValueError("value_list must have at least one element")
    if len(value_list) == 1:
        return 0 if return_index else value_list[0]

    value_array = np.array(value_list)
    closest_idx = np.abs(value_array - sample_value).argmin()

    return closest_idx if return_index else value_list[closest_idx]


def align_longitude(
    target_longitude:           np.array,
    data_to_align:              np.array,
    longitude_axis:             int = -1,
    return_reference:           bool = False
    ) ->                        Union[Tuple[np.array, np.array], np.array]:
    """
    Aligns the longitude values of one .nc array to a reference array.
    Returns the reference array and the aligned .nc array.
    This is specifically for the GLODAP data which offsets the longitude values.
    """
    reference_longitude = np.arange(-179.5, 180.5, 1)

    if len(reference_longitude) != len(target_longitude):
        raise ValueError("The length of the longitude lists must be equal")

    offset = np.where(reference_longitude == target_longitude[0])[0][0]
    aligned_data = np.roll(data_to_align, offset, axis=longitude_axis)

    if return_reference:
        return reference_longitude, aligned_data
    else:
        return aligned_data


def closest_non_nan(
    matrix:             np.array,
    non_nan_indices:    np.array,
    pos:                Tuple,
    max_distance:       float,
    ) ->                float:
    """
    Find the closest non-NaN value in `matrix` to position `pos`.
    `matrix` should already be sliced down to the same number of dims
        as `pos` (e.g. pass a (depth, lat, lon) slice with a 3-tuple pos,
        or a (lat, lon) slice with a 2-tuple pos).
    `non_nan_indices` must be the non-NaN index array for that same matrix.
    """
    distances = np.linalg.norm(non_nan_indices - np.array(pos), axis=1)
    min_distance_index = np.argmin(distances)

    if distances[min_distance_index] > max_distance:
        return np.nan

    return matrix[tuple(non_nan_indices[min_distance_index])]


def map_nc_data_to_samples(
    df:         pl.DataFrame,
    dict:       dict
    ) ->        pl.DataFrame:
    """
    Returns a DataFrame with the labels for the given .nc array.
    The .nc array is assumed to be a monthly file
        and should be formatted with these dimensions:
            [time, depth, lat, lon]

    Axes that don't actually vary (e.g. a climatology's time axis, or a
    depth axis for a 2D field) should be left as size-1 dimensions rather
    than physically repeated -- `indexer` returns index 0 for any
    single-element list, so a size-1 axis is looked up correctly for free
    via broadcasting, at zero extra memory cost.
    """
    nc_array    = dict['data']
    label_type  = dict['label']
    lat_list    = dict['lat']
    lon_list    = dict['lon']
    depth_list  = dict['depth']
    year_list   = dict['years']

    lat_indices   = {
        lat  : indexer(lat, lat_list) for lat in df['latitude'].unique()}
    lon_indices   = {
        lon  : indexer(lon, lon_list) for lon in df['longitude'].unique()}
    depth_indices = {
        depth: indexer(depth, depth_list) for depth in df['depth_m'].unique()}
    year_indices  = {
        year : indexer(year, year_list) for year in df['year'].unique()}

    INDICES = pl.struct([
        pl.col('year').replace(year_indices, default=None).alias('year'),
        pl.col('month').cast(pl.Int32()).alias('month'),
        pl.col('depth_m').replace(depth_indices, default=None).alias('depth'),
        pl.col('latitude').replace(lat_indices, default=None).alias('lat'),
        pl.col('longitude').replace(lon_indices, default=None).alias('lon')
        ])

    MAPPED_VALUES = (
        INDICES
        .map_elements(
            lambda x: nc_array[
                x['year'],
                x['month'],
                x['depth'],
                x['lat'],
                x['lon']],
            return_dtype=pl.Float64,
        )
        )

    NON_NAN_INDICES = np.argwhere(~np.isnan(nc_array[0, 0, :, :, :]))

    CLOSEST_VALUES = (
        pl.col('indices')
        .map_elements(
            lambda x: closest_non_nan(
                nc_array[x['year'], x['month'], :, :, :],
                NON_NAN_INDICES,
                (x['depth'], x['lat'], x['lon']),
                max_distance=np.inf),
            return_dtype=pl.Float64,
        )
        )

    labels = (
        df
        .fill_null(0)
        .with_columns(MAPPED_VALUES.alias('exact'))
        )

    nan_indices = (
        labels
        .filter(pl.col('exact').is_nan())
        .select(INDICES.alias('indices'))
        .unique()
        .with_columns(
            CLOSEST_VALUES.alias('closest'),
            pl.col('indices').cast(pl.Utf8()))
        )

    labels = (
        labels
        .fill_nan(None)
        .with_columns(INDICES.cast(pl.Utf8()).alias('indices'))
        .join(nan_indices, on='indices', how='left')
        .select(
            pl.col('acc'),
            pl.coalesce(['exact', 'closest'])
              .alias(label_type))
        )

    return labels


def parse_woa_climatology(
    woa_dir:    str,
    var_name:   str
    ) ->        dict:
    """
    Reads a .nc file and returns the data array and the dimension lists.
    These files are monthly climatologies,
        so the data array dimensions are [months, depth, lat, lon].
    A mock year dimension is added (2002, the middle of the OA-model era)
        so the array shape matches the generic [year, month, depth, lat, lon]
        layout that map_nc_data_to_samples expects.
    """
    YEAR = 2002

    annual = nc.Dataset(f'{woa_dir}/jan.nc')
    lat_list = annual.variables['lat'][:]
    lon_list = annual.variables['lon'][:]
    depth_list = annual.variables['depth'][:]
    year_list = [YEAR]

    months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
              'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

    data_arrays = [
        nc.Dataset(f'{woa_dir}/{month}.nc')
          .variables[var_name][:]
          .filled(np.nan)
        for month in months]

    monthly_nc_array = np.concatenate(data_arrays, axis=0)
    monthly_nc_array = np.expand_dims(monthly_nc_array, axis=0)
    monthly_nc_array = np.concatenate(
        (monthly_nc_array.mean(axis=1, keepdims=True), monthly_nc_array), axis=1)

    output_dict = {
        'data'  : monthly_nc_array,
        'lat'   : lat_list,
        'lon'   : lon_list,
        'depth' : depth_list,
        'years' : year_list
        }

    return output_dict


def parse_oa_model(
    oa_model_file:  str
    ) ->            dict:
    '''
    Reading in and wrangling the ocean acidification model.
    Normalizing the data to 2002 because the GLODAP product is also.

    NOTE: unlike the original version, this does NOT expand the array
    across a depth axis. The raw OA-model delta doesn't vary with depth --
    depth-dependence is applied later, via the mixed-layer mask, at the
    point where a sample is actually looked up. That avoids materializing
    a (year, month, depth, lat, lon) array (~9 GB) when a
    (year, month, lat, lon) array (~275 MB) carries the same information.

    Outputs a dict with 'data' shaped [year, month, lat, lon].

    Source: https://essd.copernicus.org/articles/13/777/2021/
    '''
    NUM_YEARS  = 41
    NUM_MONTHS = 13
    NUM_LATS   = 180
    NUM_LONS   = 360

    oa_model = nc.Dataset(oa_model_file)

    oa_model_data = oa_model.variables['ph_total'][:].filled(np.nan)
    oa_model_data = oa_model_data.reshape((NUM_YEARS, -1, NUM_LATS, NUM_LONS))
    oa_model_data = np.concatenate(
        (oa_model_data.mean(axis=1, keepdims=True), oa_model_data), axis=1)

    dt2002 = datetime(year=2002, month=1, day=15)
    time_index = nc.date2index(dt2002, oa_model.variables['time'])
    ind2002 = int(time_index / NUM_MONTHS)

    baseline = oa_model_data[ind2002:ind2002 + 1, :, :, :]  # keep dims, broadcast (no tile)
    normalized_oa_model = oa_model_data - baseline

    return {
        'data': normalized_oa_model,   # [year, month, lat, lon]
        'years': list(range(1982, 1982 + NUM_YEARS)),
    }


def parse_glodap(
    glodap_file:    str,
    var_name:       str
    ) ->            dict:
    """
    Reads the GLODAP pH climatology. This does NOT expand the array across
    year/month -- the base pH field is constant over time (only the OA-model
    delta varies by year), so it's kept as a plain (depth, lat, lon) array
    and combined with the delta only at sample lookup time.
    """
    glodap     = nc.Dataset(glodap_file)
    lat_list   = glodap.variables['lat'][:]
    lon_list   = glodap.variables['lon'][:]
    depth_list = glodap.variables['Depth'][:]

    data_array = glodap.variables[var_name][:].filled(np.nan)

    lon_list, aligned_array = align_longitude(
        lon_list, data_array, return_reference=True)

    output_dict = {
        'data'  : aligned_array,  # [depth, lat, lon]
        'lat'   : lat_list,
        'lon'   : lon_list,
        'depth' : depth_list,
        }

    return output_dict


def create_mixed_layer_mask(
    depth_list:                         List[float],
    mixed_layer_depth_file:             str,
    deep_ocean_reduction_factor:        float = 0.4
    ) ->                                np.array:
    """
    Creates a mask for the mixed layer in the ocean data, used to reduce
    the impact of ocean acidification on deep ocean layers.

    NOTE: unlike the original version, this does NOT tile the mask across
    41 years -- the mixed-layer climatology is constant across years, so
    the mask is kept as [month, depth, lat, lon] (~220 MB) instead of
    [year, month, depth, lat, lon] (~9 GB), and is broadcast against the
    year axis at sample lookup time instead.

    Returns array shaped [month, depth, lat, lon].
    """
    mixed_layer_depth = parse_woa_climatology(mixed_layer_depth_file, 'M_an')
    mld_array = np.nan_to_num(np.squeeze(mixed_layer_depth['data']))  # [month, lat, lon]

    total_ocean = len(depth_list)
    precomputed_point_masks = np.tri(total_ocean)
    precomputed_point_masks = np.where(
        precomputed_point_masks == 0,
        deep_ocean_reduction_factor,
        precomputed_point_masks)

    mld_index_array = np.searchsorted(depth_list, mld_array, side='left')
    mld_index_array = np.clip(mld_index_array, 0, len(depth_list) - 1)

    # gather rows -> [month, lat, lon, depth]
    mixed_layer_mask_temp = precomputed_point_masks[mld_index_array]
    # -> [month, depth, lat, lon]
    mixed_layer_mask = np.moveaxis(mixed_layer_mask_temp, 3, 1)

    return mixed_layer_mask


def map_ph_to_samples(
    df:             pl.DataFrame,
    base_ph:        dict,
    oa_model:       dict,
    mixed_mask:     np.array,
    mask_months:    List[int],
    ) ->            pl.DataFrame:
    """
    Combines base pH climatology + (OA-model delta * mixed-layer mask) at
    the specific sample coordinates only, instead of building the full
    (year, month, depth, lat, lon) grid up front. This is the key memory
    fix: each of base_ph['data'] (~14 MB), oa_model['data'] (~275 MB), and
    mixed_mask (~220 MB) stays small; only a handful of scalars per sample
    row are ever combined.
    """
    lat_list, lon_list, depth_list = base_ph['lat'], base_ph['lon'], base_ph['depth']
    year_list = oa_model['years']

    lat_indices   = {v: indexer(v, lat_list)   for v in df['latitude'].unique()}
    lon_indices   = {v: indexer(v, lon_list)   for v in df['longitude'].unique()}
    depth_indices = {v: indexer(v, depth_list) for v in df['depth_m'].unique()}
    year_indices  = {v: indexer(v, year_list)  for v in df['year'].unique()}
    month_indices = {v: indexer(v, mask_months) for v in df['month'].unique()}

    df = (
        df
        .fill_null(0)
        .with_columns(
            pl.col('latitude').replace(lat_indices, default=None).alias('_lat'),
            pl.col('longitude').replace(lon_indices, default=None).alias('_lon'),
            pl.col('depth_m').replace(depth_indices, default=None).alias('_depth'),
            pl.col('year').replace(year_indices, default=None).alias('_year'),
            pl.col('month').replace(month_indices, default=None).alias('_month'),
        )
        )

    lat_idx   = df['_lat'].to_numpy()
    lon_idx   = df['_lon'].to_numpy()
    depth_idx = df['_depth'].to_numpy()
    year_idx  = df['_year'].to_numpy()
    month_idx = df['_month'].to_numpy()

    base_vals  = base_ph['data'][depth_idx, lat_idx, lon_idx]
    delta_vals = oa_model['data'][year_idx, month_idx, lat_idx, lon_idx]
    mask_vals  = mixed_mask[month_idx, depth_idx, lat_idx, lon_idx]

    exact = base_vals + delta_vals * mask_vals

    # fallback for NaNs coming from the base pH climatology (land / no data)
    base_non_nan_idx = np.argwhere(~np.isnan(base_ph['data']))
    nan_rows = np.argwhere(np.isnan(exact)).ravel()

    if len(nan_rows) > 0:
        closest_base = np.array([
            closest_non_nan(
                base_ph['data'], base_non_nan_idx,
                (depth_idx[i], lat_idx[i], lon_idx[i]),
                max_distance=np.inf)
            for i in nan_rows
        ])
        exact[nan_rows] = closest_base + delta_vals[nan_rows] * mask_vals[nan_rows]

    return pl.DataFrame({
        'acc'   : df['acc'],
        'geo_ph': exact,
    })


def main():
    logger.info("Let's begin...")

    logger.info('Reading in the microbiome sample metadata...')
    data = (
        pl
        .read_csv(INPUT)
        .filter(pl.col('domain') == 'marine')
        )

    validation_df = (
        pl
        .read_csv(GLODAP_CRUISE)
        .filter(
            (pl.col('phts25p0')     != -9999.0)
        &   (pl.col('temperature')  != -9999.0)
        &   (pl.col('oxygen')       != -9999.0))
        .sample(n=1000)  # just to prevent long run times, comment out for full run
        )

    logger.info('Reading in the oxygen data...')
    do            = parse_woa_climatology(WOA_DO, 'o_an')
    do['label']   = 'geo_oxy'

    logger.info('Reading in the temperature data...')
    temp          = parse_woa_climatology(WOA_TEMP, 't_an')
    temp['label'] = 'geo_temp'

    logger.info('Reading in the pH data...')
    base_ph = parse_glodap(GLODAP_PH, 'pHts25p0')

    logger.info('Reading in the ocean acidification model...')
    oa_model = parse_oa_model(OA_MODEL)

    logger.info('Building the mixed layer mask...')
    mask_months = list(range(13))  # matches the 13-month axis (annual mean + 12 months)
    mld_mask = create_mixed_layer_mask(base_ph['depth'], MLD_MASK)

    logger.info('Mapping the data to the samples...')
    do['labels']   = map_nc_data_to_samples(data.fill_null(0), do)
    temp['labels'] = map_nc_data_to_samples(data.fill_null(0), temp)
    ph_labels      = map_ph_to_samples(data.fill_null(0), base_ph, oa_model, mld_mask, mask_months)

    logger.info('Mapping the data for the validation set...')
    do['validation']   = map_nc_data_to_samples(validation_df.fill_null(0), do)
    temp['validation'] = map_nc_data_to_samples(validation_df.fill_null(0), temp)
    ph_validation       = map_ph_to_samples(validation_df.fill_null(0), base_ph, oa_model, mld_mask, mask_months)

    logger.info('Writing the data to a csv file...')
    data = (
        data
        .join(ph_labels,       on='acc', how='left')
        .join(do['labels'],    on='acc', how='left')
        .join(temp['labels'],  on='acc', how='left')
        .filter(
            ~pl.all_horizontal(
                pl.col('geo_ph').is_nan(),
                pl.col('geo_oxy').is_nan(),
                pl.col('geo_temp').is_nan()))
        )

    data.write_csv(OUTPUT)
    validation_df.write_csv(GLODAP_OUTPUT)

    logger.info('Done!')

if __name__ == '__main__':
    main()