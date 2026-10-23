# workflows/species_features.smk
#
# Species-wise (per-genome) features for ONE batch of genomes. It is launched once per batch by
# the `run_species_feature_batches` rule of the main snakefile, which writes the batch config
# (batch_id, genome/cds/protein paths, domains, output_dir, ...) as JSON.
#
# Expensive external tools get their own per-genome rules and their raw outputs are consolidated
# per batch, so changing the (cheap) counting code never reruns tRNAscan-SE / barrnap:
#
#   trnascan  (per genome) --\
#   barrnap   (per genome) ---> consolidate_rna (per batch) --> nucleotide_counts (per batch)
#   genome_spot_features (per genome) --> concat_genome_spot --\
#   protein_kmers (per batch) -------------------------------> merge_genome_spot (per batch)
import sys
from pathlib import Path

_DW_ROOT = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(_DW_ROOT.parent))
from helpers import pixi_env


def env(name):
    return pixi_env(_DW_ROOT, name, config.get("pixi_envs_dir"), check=False)


# Get parameters from main workflow
BATCH_ID = config['batch_id']
FEATURE_TYPES = config['feature_types']          # subset of: nucleotide, genome_spot
GENOME_BATCH = config['genome_batch']
CDS_BATCH = config['cds_batch']
PROTEIN_BATCH = config['protein_batch']
DOMAIN_MAP = config['domain_map']                # {acc: domain}, this batch only
OUTPUT_DIR = Path(config['output_dir'])
ACCS = list(GENOME_BATCH)

# Resources from main workflow
BASE_MEM_MB = config.get('base_mem_mb', 500)
BASE_RUNTIME = config.get('base_runtime', '1h')
TOTAL_ATTEMPTS = config.get('total_attempts', 3)
COUNT_THREADS = config.get('count_threads', 8)
CHUNK_SIZE = int(config.get('chunk_size', 25))
PER_GENOME_RUNTIME = config.get('per_genome_runtime', '15m')

# Per-genome tool jobs are grouped in chunks of CHUNK_SIZE genomes that run one after another in a single cluster job
# (one conda activation and one queue slot per chunk instead of per genome). Sequential execution comes from chaining:
# genome i of a chunk takes the output of genome i-1 as an (unused) input, so the chunk is one connected component of
# its group, i.e. one group job, whose layers are single jobs (threads = 1, memory = the largest job, runtime = the sum).
# snakemake_mqsub converts the requested minutes to WHOLE hours (int(min/60)), so a chunk asking for < 60 min would get
# walltime 0 and be killed at once. Chunks are therefore at least MIN_CHUNK genomes (a short tail is merged into the
# previous chunk) and per_genome_runtime * MIN_CHUNK must be >= 60 min.
MIN_CHUNK = 4


def _chunk_starts(n, size):
    starts = list(range(0, n, size))
    if len(starts) > 1 and n - starts[-1] < MIN_CHUNK:
        starts.pop()
    return set(starts)


_STARTS = _chunk_starts(len(ACCS), CHUNK_SIZE)
PREV_ACC = {acc: ACCS[i - 1] for i, acc in enumerate(ACCS) if i not in _STARTS}

def after_previous(subdir, suffix):
    def _input(wildcards):
        prev = PREV_ACC.get(wildcards.globdb_acc)
        return [str(OUTPUT_DIR / 'individual' / subdir / f'{prev}{suffix}')] if prev else []
    return _input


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


def barrnap_kingdom(wildcards):
    # GlobDB also has 'Unclassified'; default to bacteria
    key = DOMAIN_MAP.get(wildcards.globdb_acc, 'bac')[:3].lower()
    return key if key in ('bac', 'arc') else 'bac'


def batch_files(feature_type):
    return OUTPUT_DIR / feature_type / f'batch_{BATCH_ID}.csv'


wildcard_constraints:
    globdb_acc = "[^/]+"


rule all:
    input:
        [batch_files(ft) for ft in FEATURE_TYPES]


# RNA tools: one job per genome, raw output kept only until it is consolidated
# ------------------------------------------------------------------------
rule trnascan:
    input:
        fna = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        order = after_previous('trnascan', '.fa'),
    output:
        fasta = temp(OUTPUT_DIR / 'individual' / 'trnascan' / '{globdb_acc}.fa'),
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 2),
        runtime = get_runtime(PER_GENOME_RUNTIME)
    threads: 1
    retries: 3
    group: "trnascan"
    log:
        f'logs/species_features/batch_{BATCH_ID}/trnascan/{{globdb_acc}}.log'
    conda:
        env("rna-tools")
    shell:
        """
        exec > {log} 2>&1
        tmp=$(mktemp -d)
        zcat -f {input.fna} > $tmp/genome.fna
        tRNAscan-SE -qGQ $tmp/genome.fna -a {output.fasta}
        touch {output.fasta}
        rm -rf $tmp
        """


rule barrnap:
    input:
        fna = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        order = after_previous('barrnap', '.fa'),
    output:
        fasta = temp(OUTPUT_DIR / 'individual' / 'barrnap' / '{globdb_acc}.fa'),
    params:
        kingdom = barrnap_kingdom,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 6),
        runtime = get_runtime(PER_GENOME_RUNTIME)
    threads: 1
    retries: 3
    group: "barrnap"
    log:
        f'logs/species_features/batch_{BATCH_ID}/barrnap/{{globdb_acc}}.log'
    conda:
        env("rna-tools")
    shell:
        """
        exec > {log} 2>&1
        zcat -f {input.fna} | sed 's/[K,M,R,S,W,Y]/N/g; s/^[ACGT][ACGT][ACGT][ACGT]/GATC/' \
            | barrnap -q -k {params.kingdom} -o {output.fasta} /dev/stdin > /dev/null
        touch {output.fasta}
        """


rule consolidate_rna:
    input:
        files = lambda wildcards: [OUTPUT_DIR / 'individual' / wildcards.tool / f'{acc}.fa' for acc in ACCS],
    output:
        consolidated = OUTPUT_DIR / 'rna' / '{tool}' / f'batch_{BATCH_ID}.fa.gz',
    params:
        accs = ACCS,
    wildcard_constraints:
        tool = "trnascan|barrnap"
    resources:
        mem_mb = get_mem_mb(2000),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 1
    retries: 3
    log:
        f'logs/species_features/batch_{BATCH_ID}/consolidate_rna/{{tool}}.log'
    conda:
        env("genomes")
    script:
        "../scripts/consolidate_rna.py"


# nucleotide features (cheap counting, reads the consolidated tool outputs)
# -------------------------------------------------------------------------
rule nucleotide_counts:
    input:
        full_fna   = [GENOME_BATCH[a] for a in ACCS],
        coding_fna = [CDS_BATCH[a] for a in ACCS],
        trna       = OUTPUT_DIR / 'rna' / 'trnascan' / f'batch_{BATCH_ID}.fa.gz',
        rrna       = OUTPUT_DIR / 'rna' / 'barrnap' / f'batch_{BATCH_ID}.fa.gz',
    output:
        batch_output = OUTPUT_DIR / 'nucleotide' / f'batch_{BATCH_ID}.csv'
    params:
        accs = ACCS,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 4),
        runtime = get_runtime(BASE_RUNTIME)
    threads: COUNT_THREADS
    retries: 3
    log:
        f'logs/species_features/batch_{BATCH_ID}/nucleotide_counts.log'
    conda:
        env("genomes")
    script:
        "../scripts/nucleotide_counts.py"


# genome_spot features: GenomeSPOT table (per genome) + protein 2-/3-mers (per batch)
# ----------------------------------------------------------------------------------
rule genome_spot_features:
    input:
        full_fna = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        coding_faa = lambda wildcards: PROTEIN_BATCH[wildcards.globdb_acc],
        order = after_previous('genome_spot', '.csv'),
    output:
        species_output = OUTPUT_DIR / 'individual' / 'genome_spot' / '{globdb_acc}.csv'
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 4),
        runtime = get_runtime(PER_GENOME_RUNTIME)
    threads: 1
    retries: 3
    group: "genome_spot_features"
    log:
        f'logs/species_features/batch_{BATCH_ID}/genome_spot_features/{{globdb_acc}}.log'
    conda:
        env("genomes")
    script:
        "../scripts/genome_spot_features.py"


rule concat_genome_spot:
    input:
        species_files = lambda wildcards: [OUTPUT_DIR / 'individual' / 'genome_spot' / f'{acc}.csv' for acc in ACCS],
    output:
        batch_output = OUTPUT_DIR / 'genome_spot_base' / f'batch_{BATCH_ID}.csv'
    resources:
        mem_mb = get_mem_mb(8000),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 1
    retries: 3
    log:
        f'logs/species_features/batch_{BATCH_ID}/concat_genome_spot.log'
    conda:
        env("genomes")
    script:
        "../scripts/concat_batch_features.py"


rule protein_kmers:
    input:
        proteins = [PROTEIN_BATCH[a] for a in ACCS],
    output:
        batch_output = OUTPUT_DIR / 'protein_kmer' / f'batch_{BATCH_ID}.csv'
    params:
        accs = ACCS,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 4),
        runtime = get_runtime(BASE_RUNTIME)
    threads: COUNT_THREADS
    retries: 3
    log:
        f'logs/species_features/batch_{BATCH_ID}/protein_kmers.log'
    conda:
        env("genomes")
    script:
        "../scripts/protein_kmers.py"


rule merge_genome_spot:
    input:
        base = OUTPUT_DIR / 'genome_spot_base' / f'batch_{BATCH_ID}.csv',
        protein_kmer = OUTPUT_DIR / 'protein_kmer' / f'batch_{BATCH_ID}.csv',
    output:
        batch_output = OUTPUT_DIR / 'genome_spot' / f'batch_{BATCH_ID}.csv'
    resources:
        mem_mb = get_mem_mb(8000),
        runtime = get_runtime(BASE_RUNTIME)
    threads: 1
    retries: 3
    log:
        f'logs/species_features/batch_{BATCH_ID}/merge_genome_spot.log'
    conda:
        env("genomes")
    script:
        "../scripts/merge_genome_spot.py"
