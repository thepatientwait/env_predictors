"""Recovered hot springs must still pass the read quality and study title filters; only the dominated sample filter is skipped."""
import os
import runpy
import sys
import tempfile
import types

import polars as pl

SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'scripts')
sys.path.insert(0, SCRIPTS)


def load_script(
    log_dir:    str,
    ) ->        dict:
    """The script's functions, with a stand-in for the snakemake object."""
    keys      = ['attr', 'meta', 'root', 'relabund', 'study_titles', 'organism_encodings', 'biome', 'latlon', 'dates', 'depth']
    snakemake = types.SimpleNamespace(input={key: '' for key in keys},
                                      output={'filtered_samples': '', 'filtered_relabund': '', 'filtered_relabund_spp': ''},
                                      params={'mbp_cutoff': 1, 'cov_cutoff': 1, 'dominated_cutoff': 0.99,
                                              'logfile': os.path.join(log_dir, 'x.log')},
                                      log=[], resources={})
    return runpy.run_path(os.path.join(SCRIPTS, 'ecological_samples.py'), init_globals={'snakemake': snakemake}, run_name='not_main')


def test_recover_hot_springs():
    with tempfile.TemporaryDirectory() as tmp:
        biome  = os.path.join(tmp, 'biomes.csv')
        titles = os.path.join(tmp, 'titles.csv')
        pl.DataFrame({'acc':      ['dominated', 'low_quality', 'sorted', 'soil_dominated'],
                      'organism': ['hot springs metagenome'] * 3 + ['soil metagenome']}).write_csv(biome)
        pl.DataFrame({'acc':         ['dominated', 'low_quality', 'sorted', 'soil_dominated'],
                      'study_title': ['Spring mat', 'Spring mat', 'Sorted cells from a spring', 'Soil'],
                      'abstract':    ['x', 'x', 'x', 'x']}).write_csv(titles)

        passed  = pl.DataFrame({'acc': ['other']})
        quality = pl.DataFrame({'acc': ['other', 'dominated', 'sorted', 'soil_dominated']})
        result  = load_script(tmp)['recover_hot_springs'](passed, quality, biome, titles)

    assert sorted(result['acc']) == ['dominated', 'other']


if __name__ == '__main__':
    test_recover_hot_springs()
    print('ok')
