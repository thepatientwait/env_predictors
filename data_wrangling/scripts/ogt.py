# init
# ----
import polars               as pl
import os

from sklearn.ensemble   import RandomForestRegressor

# logging
# -------
from log_config import configure_logger

logger_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(logger_name)


# snakefile parameters
# --------------------
FILTERED_SAMPLES        = snakemake.input['filtered_samples']
OGT                     = snakemake.input['ogt']
GTDB_FAA                = snakemake.input['faa']
GTDB_BAC                = snakemake.input['bac']
GTDB_ARC                = snakemake.input['arc']
AA_COUNTS               = snakemake.input['aa_counts']

OUTPUT_OGT              = snakemake.output['output']
OUTPUT_OGT_FEATURES     = snakemake.output['ogt_features']


def get_genomic_features(
    gtdb_bac:   str, 
    gtdb_arc:   str
    ) ->        pl.DataFrame:
    """Get genomic features from GTDB metadata."""

    gtdb_meta = (
        pl.concat([
            pl.read_csv(
                gtdb_bac, 
                infer_schema_length=100000,
                separator='\t',
                null_values=['none']),
            pl.read_csv(
                gtdb_arc,
                infer_schema_length=100000,
                separator='\t',
                null_values=['none'])],
            how='vertical_relaxed')
        .filter(pl.col('accession') == pl.col('gtdb_genome_representative'))
        .select(
            pl.col('accession')
              .str.split('.')
              .list.get(0)
              .alias('acc'),
            pl.col('gtdb_taxonomy')
              .str.replace(' ', '')
              .alias('tax'),
            pl.col('gc_percentage'),
            pl.col('genome_size'),
            pl.col('coding_bases'),
            pl.col('protein_count'),
            pl.col('coding_density'),
            pl.col('trna_aa_count'),
            pl.col('trna_count'),
            pl.col('trna_selenocysteine_count'),
            pl.col('ssu_count'),
            pl.col('lsu_5s_count'),
            pl.col('lsu_23s_count')
            )
        .unique()
        )

    return gtdb_meta

def get_known_ogt(
    ogt:    str
    ) ->    pl.DataFrame:
    """Get known optimal growth temperatures."""

    ogt = (
        pl
        .read_excel(
            ogt,
            read_csv_options={"infer_schema_length": None})
        .rename({
            'GTDB accession': 'acc',
            'Tmin (oC)'     : 'min',
            'Topt (oC)'     : 'ogt',
            'Tmax (oC)'     : 'max'
            })
        .select([
            pl.col('acc').str.split('.').list.get(0).alias('acc'),
            pl.col('ogt'),
            pl.col('min').alias('growth_min'),
            pl.col('max').alias('growth_max')
            ])
        )

    return ogt

def get_ogt_preds(
    features:   pl.DataFrame, 
    known_ogt:  pl.DataFrame
    ) ->        pl.DataFrame:
    """Predict optimal growth temperature."""

    # split into train and test sets
    train       = features.join(known_ogt, on='acc', how='inner')
    test        = features.join(known_ogt, on='acc', how='anti')

    predictions = {'acc': test['acc']}
    real        = {'acc': train['acc']}

    target_list = ['ogt', 'growth_min', 'growth_max']

    for target in target_list:
        # create train and test sets for each target
        X_train = train.drop(target_list + ['acc']).to_numpy()
        y_train = train[target].to_numpy()
        X_test  = test.drop('acc').to_numpy()

        # fit model
        model   = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # predict
        predictions[target] = model.predict(X_test)
        real[target]        = y_train

    # create dataframes
    predictions_df  = pl.DataFrame(predictions).fill_nan(None)
    real_df         = pl.DataFrame(real).fill_nan(None)

    return pl.concat([predictions_df, real_df], how='vertical_relaxed')


def main():

    logger.info("Getting amino acid counts...")
    aa_count_per_species    = pl.read_csv(AA_COUNTS)

    logger.info('Getting genomic features...')
    genomic_features        = get_genomic_features(GTDB_BAC, GTDB_ARC)

    logger.info('Getting known OGT...')
    known_ogt               = get_known_ogt(OGT)

    logger.info('Merging features...')
    all_features = (
        aa_count_per_species
        .join(genomic_features, on='acc', how='inner')
        .drop('tax')
        )

    logger.info('Predicting OGT...')
    predictions             = get_ogt_preds(all_features, known_ogt)

    logger.info('Saving outputs...')
    predictions.write_csv(OUTPUT_OGT)
    all_features.write_csv(OUTPUT_OGT_FEATURES)


if __name__ == '__main__':
    main()
