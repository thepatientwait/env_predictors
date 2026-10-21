# workflows/species_features.smk
import sys
import polars as pl
from pathlib import Path

_DW_ROOT = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(_DW_ROOT.parent))
from helpers import pixi_env


def env(name):
    return pixi_env(_DW_ROOT, name, config.get("pixi_envs_dir"), check=False)


# Get parameters from main workflow
BATCH_ID = config['batch_id']
FEATURE_TYPES = config['feature_types']  # List of feature types
GENOME_BATCH = config['genome_batch']
CDS_BATCH = config['cds_batch'] 
PROTEIN_BATCH = config['protein_batch']
DOMAIN_MAP = config['domain_map']
DOMAIN_MAP = pl.DataFrame(DOMAIN_MAP)
OUTPUT_DIR = Path(config['output_dir'])

# Resources from main workflow
BASE_MEM_MB = config.get('base_mem_mb', 500)
BASE_RUNTIME = config.get('base_runtime', '1h')
TOTAL_ATTEMPTS = config.get('total_attempts', 3)

def get_mem_mb(base_mem_mb):
    def _get_mem_mb(wildcards, attempt): 
        if attempt == TOTAL_ATTEMPTS:
            return base_mem_mb
        return base_mem_mb * (2 ** (attempt - 1))
    return _get_mem_mb

def get_runtime(base_runtime='12h'):
    def _get_runtime(wildcards, attempt):
        if attempt == TOTAL_ATTEMPTS:
            return '1h'
        time = int(''.join([char for char in base_runtime if char.isdigit()]))
        unit = ''.join([char for char in base_runtime if not char.isdigit()])
        return f'{int(time * attempt)}{unit}'
    return _get_runtime

def get_domain(wildcards):
    return DOMAIN_MAP.filter(pl.col('acc') == wildcards.globdb_acc).select(pl.col('domain')).item()

rule all:
    input:
        expand(OUTPUT_DIR / '{feature_type}' / f'batch_{BATCH_ID}.csv',
               feature_type=FEATURE_TYPES)

# species-wise feature generation rules
# -------------------------------------
# TODO: change this to generate the eggnog species featureset from the output files
#       then it will get pssed to the sample_wise_features rule
# generating eggnog feature sets
# rule eggnog:
#     input:
#         filtered_samples        = ALL_SAMPLES,
#         eggnog                  = EGGNOG,
#         relabund                = RELABUND,
#         gtdb                    = GTDB
#     output:
#         output                  = SPECIES_EGGNOG
#     script:
#         "scripts/eggnog.py"

# # generating kegg feature sets
# rule kegg:
#     input:
#         filtered_samples        = ALL_SAMPLES,
#         kegg                    = KEGG,
#         kegg_modules            = KEGG_MODULES,
#         kegg_pathways           = KEGG_PATHWAYS,
#         relabund                = RELABUND,
#         gtdb                    = GTDB
#     output:
#         ko_output               = SAMPLE_KEGG,
#         module_output           = SAMPLE_KEGG_MODLUES,
#         pathway_output          = SAMPLE_KEGG_PATHWAYS
#     script:
#         "scripts/kegg.py"


rule species_nucleotide_features:
    input:
        full_fna            = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        coding_fna          = lambda wildcards: CDS_BATCH[wildcards.globdb_acc],
    params:
        domain              = lambda wildcards: get_domain(wildcards),
    output:
        species_output      = OUTPUT_DIR / 'individual' / 'nucleotide' / '{globdb_acc}.csv'
    wildcard_constraints:
        globdb_acc="[^/]+"
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 5),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 4
    retries: 3
    group: "nucleotide_features"
    conda:
        env("genomes")
    script:
        "../scripts/species_nucleotide_features.py"

rule genome_spot_features:
    input:
        full_fna            = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        coding_faa          = lambda wildcards: PROTEIN_BATCH[wildcards.globdb_acc],
    output:
        species_output      = OUTPUT_DIR / 'individual' / 'genome_spot' / '{globdb_acc}.csv'
    wildcard_constraints:
        globdb_acc="[^/]+"
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 1
    retries: 3
    group: "genome_spot_features"
    conda:
        env("genomes")
    script:
        "../scripts/genome_spot_features.py"

rule concat_batch_features:
    input:
        species_files = lambda wildcards: expand(OUTPUT_DIR / 'individual' / wildcards.feature_type / '{acc}.csv',
                                                acc=GENOME_BATCH.keys())
    resources:
        mem_mb = get_mem_mb(8000),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 1
    retries: 3
    output:
        batch_output = OUTPUT_DIR / '{feature_type}' / f'batch_{BATCH_ID}.csv'
    wildcard_constraints:
        feature_type="nucleotide|genome_spot"
    conda:
        env("genomes")
    script:
        "../scripts/concat_batch_features.py"
