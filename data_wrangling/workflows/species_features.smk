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
# protein_kmers builds one dict row per genome (8,400 columns): measured ~2.3 MB per genome in the parent process, so ~13 GB for
# 5,000 genomes (the old 2 GB request was killed at 7 GB). Retries double it.
PROTEIN_KMERS_MEM_MB = int(config.get('protein_kmers_mem_mb', 20000))
# nucleotide_counts peaked at ~1.3 GB for 5,000 genomes (the old 2 GB request was floored to 1 GB by mqsub and killed attempt 1)
NUCLEOTIDE_COUNTS_MEM_MB = int(config.get('nucleotide_counts_mem_mb', 8000))
PER_GENOME_RUNTIME = config.get('per_genome_runtime', '40m')

# One snakemake group job per genome: barrnap -> tRNAscan-SE -> GenomeSPOT run one after another in a single cluster job
# (1 CPU, memory = the largest of the three, runtime = their sum). The order comes from chaining each rule on the previous
# rule's output (an input that is not otherwise used). Each rule keeps its own conda environment.
# snakemake_mqsub converts the requested minutes to WHOLE hours (int(min/60)); a job asking for < 60 min gets walltime 0
# and is killed at once, so 3 x per_genome_runtime must be >= 60 min.
#
# All three rules write to ONE log per genome (logs/species_features/batch_<id>/<acc>.log). It is not a `log:` file because
# snakemake deletes declared log files at the start of every attempt, which would erase earlier attempts: attempt 1 of the
# first rule (barrnap) truncates the file, everything else appends, each section starts with a header line.
TOTAL_RETRIES = TOTAL_ATTEMPTS - 1


def genome_log(wildcards):
    return str(Path('logs') / 'species_features' / f'batch_{BATCH_ID}' / f'{wildcards.globdb_acc}.log')


def get_mem_mb(base_mem_mb):
    def _get_mem_mb(wildcards, attempt):
        return base_mem_mb * (2 ** (attempt - 1))
    return _get_mem_mb


def get_runtime(base_runtime='12h'):
    def _get_runtime(wildcards, attempt):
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


# Per-genome tools: one group job per genome (barrnap -> tRNAscan-SE -> GenomeSPOT), see the header comment above
# ---------------------------------------------------------------------------------------------------------------
rule barrnap:
    input:
        fna = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
    output:
        fasta = temp(OUTPUT_DIR / 'individual' / 'barrnap' / '{globdb_acc}.fa'),
    params:
        kingdom = barrnap_kingdom,
        logfile = genome_log,
        log_first = True,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 6),
        runtime = get_runtime(PER_GENOME_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
    group: "genome"
    conda:
        env("rna-tools")
    shell:
        """
        mkdir -p $(dirname {params.logfile})
        if [ {resources.attempt_no} -eq 1 ]; then : > {params.logfile}; fi
        exec >> {params.logfile} 2>&1
        echo "=== barrnap, attempt {resources.attempt_no}, $(date '+%F %T') ==="
        # barrnap writes "barrnap.bed" into its working directory; concurrent jobs sharing one directory overwrite each other's
        # file and fail in bedtools getfasta, so every job works in its own temporary directory (all paths here are absolute)
        work=$(mktemp -d)
        cd $work
        zcat -f {input.fna} | sed 's/[K,M,R,S,W,Y]/N/g; s/^[ACGT][ACGT][ACGT][ACGT]/GATC/' \
            | barrnap -q -k {params.kingdom} -o {output.fasta} /dev/stdin > /dev/null
        touch {output.fasta}
        cd /
        rm -rf $work
        """


rule trnascan:
    input:
        fna = lambda wildcards: GENOME_BATCH[wildcards.globdb_acc],
        order = OUTPUT_DIR / 'individual' / 'barrnap' / '{globdb_acc}.fa',      # run after barrnap (same group job)
    output:
        fasta = temp(OUTPUT_DIR / 'individual' / 'trnascan' / '{globdb_acc}.fa'),
    params:
        logfile = genome_log,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 2),
        runtime = get_runtime(PER_GENOME_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
    group: "genome"
    conda:
        env("rna-tools")
    shell:
        """
        exec >> {params.logfile} 2>&1
        echo "=== trnascan, attempt {resources.attempt_no}, $(date '+%F %T') ==="
        tmp=$(mktemp -d)
        zcat -f {input.fna} > $tmp/genome.fna
        tRNAscan-SE -qGQ $tmp/genome.fna -a {output.fasta}
        touch {output.fasta}
        rm -rf $tmp
        """


rule consolidate_rna:
    input:
        files = lambda wildcards: [OUTPUT_DIR / 'individual' / wildcards.tool / f'{acc}.fa' for acc in ACCS],
    output:
        consolidated = OUTPUT_DIR / 'rna' / '{tool}' / f'batch_{BATCH_ID}.fa.gz',
    params:
        logfile = f'logs/species_features/batch_{BATCH_ID}/consolidate_rna/{{tool}}.log',
        accs = ACCS,
    wildcard_constraints:
        tool = "trnascan|barrnap"
    resources:
        mem_mb = get_mem_mb(2000),
        runtime = get_runtime(BASE_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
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
        logfile = f'logs/species_features/batch_{BATCH_ID}/nucleotide_counts.log',
        accs = ACCS,
    resources:
        mem_mb = get_mem_mb(NUCLEOTIDE_COUNTS_MEM_MB),
        runtime = get_runtime(BASE_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: COUNT_THREADS
    retries: TOTAL_RETRIES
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
        order = OUTPUT_DIR / 'individual' / 'trnascan' / '{globdb_acc}.fa',     # run after tRNAscan-SE (same group job)
    output:
        species_output = OUTPUT_DIR / 'individual' / 'genome_spot' / '{globdb_acc}.csv'
    params:
        logfile = genome_log,
        log_first = False,
    resources:
        mem_mb = get_mem_mb(BASE_MEM_MB * 4),
        runtime = get_runtime(PER_GENOME_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
    group: "genome"
    conda:
        env("genomes")
    script:
        "../scripts/genome_spot_features.py"


rule concat_genome_spot:
    input:
        species_files = lambda wildcards: [OUTPUT_DIR / 'individual' / 'genome_spot' / f'{acc}.csv' for acc in ACCS],
    output:
        batch_output = OUTPUT_DIR / 'genome_spot_base' / f'batch_{BATCH_ID}.csv'
    params:
        logfile = f'logs/species_features/batch_{BATCH_ID}/concat_genome_spot.log',
    resources:
        mem_mb = get_mem_mb(8000),
        runtime = get_runtime(BASE_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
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
        logfile = f'logs/species_features/batch_{BATCH_ID}/protein_kmers.log',
        accs = ACCS,
    resources:
        mem_mb = get_mem_mb(PROTEIN_KMERS_MEM_MB),
        runtime = get_runtime(BASE_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: COUNT_THREADS
    retries: TOTAL_RETRIES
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
    params:
        logfile = f'logs/species_features/batch_{BATCH_ID}/merge_genome_spot.log',
    resources:
        mem_mb = get_mem_mb(8000),
        runtime = get_runtime(BASE_RUNTIME),
        attempt_no = lambda wildcards, attempt: attempt,
    threads: 1
    retries: TOTAL_RETRIES
    conda:
        env("genomes")
    script:
        "../scripts/merge_genome_spot.py"
