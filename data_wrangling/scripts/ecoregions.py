# init
# ----
import polars       as pl
import geopandas    as gpd
import pandas       as pd

import requests
import zipfile
import tempfile
import os

from io             import BytesIO
from typing         import List

# logging init
# ------------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)

# snakefile parameters
# --------------------
INPUT                   = snakemake.input['input']

TERRESTRIAL_ECOREGIONS  = snakemake.params['terrestrial_ecoregions']
MARINE_ECOREGIONS       = snakemake.params['marine_ecoregions']

OUTPUT                  = snakemake.output['output']

# fucntions
# ---------

def download_data(
    url:    str
    ) ->    pl.DataFrame:
    
    response = requests.get(url)
    assert response.status_code == 200, f"Failed to get file: {response.content}"

    return BytesIO(response.content)


def load_shape_data(
    data:   BytesIO
    ) ->    gpd.GeoDataFrame:

    # Create a temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Extract the zip file to the temporary directory
        with zipfile.ZipFile(data) as z:
            z.extractall(path=tmpdir)

        # Walk through the temporary directory and its subdirectories
        for dirpath, dirnames, filenames in os.walk(tmpdir):
            # Find the .shp file and read it into a GeoDataFrame
            for filename in filenames:
                if filename.endswith('.shp'):
                    gdf = gpd.read_file(os.path.join(dirpath, filename))
                    return gdf


def load_ecoregions(
    url:          str, 
    columns:            List[str], 
    new_column_names:   dict, 
    domain:             str
    ) ->                gpd.GeoDataFrame:
    """Loads ecoregions from a shapefile and returns a GeoDataFrame."""
    
    ecoregions = (
        load_shape_data(download_data(url))
        [columns]
        .rename(columns=new_column_names)
        .set_crs(epsg=4326)
        )

    ecoregions['domain'] = domain

    return ecoregions


def annotate_ecoregions(
    points:         pd.DataFrame, 
    ecoregions:     gpd.GeoDataFrame, 
    domain:         str
    ) ->            pd.DataFrame:
    """Annotates the points with ecoregions."""

    # annotate the points
    points = (
        points[points['domain'] == domain]
        .drop(['domain'], axis=1)
        )

    result_within = (
        gpd
        .sjoin(
            points, 
            ecoregions, 
            how='inner', predicate='within')
        )

    # annotate the points that are not within an ecoregion
    # this is to deal with edge cases that are being mislabeled as marine and vise versa
    points_missed = (
        points[~points['acc'].isin(result_within['acc'])]
        .to_crs('epsg:3857')
        )

    result_nearest = (
        gpd
        .sjoin_nearest(
            points_missed[points_missed.is_valid], 
            ecoregions.to_crs('epsg:3857'), 
            how='inner', max_distance=50000)
        .to_crs('epsg:4326')
        )

    return (
        pd
        .concat([result_within, result_nearest])
        .drop(['index_right', 'domain', 'latitude', 'longitude', 'geometry'], axis=1)
        )

# main
# ----
def main():
    """Main function for the ecoregions module."""
    
    # load the data
    # -------------
    logger.info('Loading the filtered samples...')

    filtered_samples = (
        pl
        .read_csv(INPUT)
        )

    logger.info('Loading the ecoregions...')
    terrestrial_ecoregions = load_ecoregions(
        TERRESTRIAL_ECOREGIONS,
        ['ECO_NAME', 'BIOME_NAME', 'REALM', 'geometry'],
        {'ECO_NAME': 'ecoregion', 'BIOME_NAME': 'biome', 'REALM': 'realm'},
        'terrestrial'
    )

    marine_ecoregions = load_ecoregions(
        MARINE_ECOREGIONS,
        ['ECOREGION', 'BIOME', 'REALM', 'PROVINC', 'geometry'],
        {'ECOREGION': 'ecoregion', 'BIOME': 'biome', 'REALM': 'realm'},
        'marine'
    )

    # extra wrangling for marine ecoregions
    marine_ecoregions['ecoregion'] = \
        marine_ecoregions['ecoregion'].fillna(marine_ecoregions['PROVINC'])
    marine_ecoregions = marine_ecoregions.drop(columns=['PROVINC'], axis=1)

    # convert samples to geographic points
    # ------------------------------------
    logger.info('Converting the samples to geographic points...')
    points = \
        gpd \
        .GeoDataFrame(
            filtered_samples.to_pandas(), 
            geometry=gpd.points_from_xy(
                filtered_samples['longitude'], 
                filtered_samples['latitude'])) \
        .set_crs(epsg=4326)

    # annotate the ecoregions
    # -----------------------
    logger.info('Annotating the ecoregions...')
    result_terrestrial = annotate_ecoregions(
        points, 
        terrestrial_ecoregions, 
        'terrestrial')

    result_marine = annotate_ecoregions(
        points, 
        marine_ecoregions, 
        'marine')

    result_both = annotate_ecoregions(
        points, 
        pd.concat([marine_ecoregions, terrestrial_ecoregions]), 
        'both')

    # write the results
    # -----------------
    logger.info('Writing the results...')
    ecoregions = (
        pl 
        .from_pandas(
            pd.concat([result_terrestrial, result_marine, result_both])) 
        .unique(subset='acc', keep='none')
        .select('acc', 'ecoregion', 'biome', 'realm')
        )

    ecoregions.write_csv(OUTPUT)

    logger.info('Done!')


if __name__ == '__main__':
    main()