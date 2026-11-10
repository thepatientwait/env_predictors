# Running the workflows: layout, options, logs, species batches

Moved from `docs/analysis_steps.md` (section 0) on 2026-10-30. Agents: never launch real runs (see `AGENTS.md`).

| workflow | job |
| --- | --- |
| `data_wrangling` | filter samples, build species-wise and sample-wise feature tables, labels, train/test partitions |
| `model_training` | feature selection (Boruta), tuned random forests, leave-one-group-out (LOGO/LOGI), species-level temperature models, gridded-label experiments |
| `downstream_analysis` | model comparison, uncertainty (conformal, applicability domain), predictions for unlabelled samples, niche analysis, publication figures (print + duotone) and LaTeX tables |

Run from inside a workflow directory with `pixi run --frozen snakemake -c8` (alias `snk`). Each rule group has its
own pixi environment (`pixi.toml`); see the top-level README.

## Run options: named rules and `--config` switches

Snakemake builds what you ask for. `rule all` is what you get with no target. Anything else is opt-in:

* **`species_test_batch`** (data_wrangling). It is a rule that is *not* in `rule all`; it only runs when you name it:
  `snakemake species_test_batch`. It takes the first `runtime.species_subworkflow.test_genomes` (5) genomes of batch 0,
  writes a batch config JSON, and launches the nested species-feature workflow on just those genomes, writing to
  `outputs/test_features/`. It exercises the whole chain (tRNAscan-SE, barrnap, k-mer counting, GenomeSPOT, merge) in
  minutes, so problems show up before the 62 real batches (`run_species_feature_batches`) are launched.
* **`test_subset`** (all three workflows) is the one switch for quick end-to-end tests. Off (default) = the full
  experiment: every target (`ph`, `temp`, `oxy`) and every feature type x aggregation x weighting (and every
  taxonomic rank) found on disk. On = only the combinations pinned in `paths.shared.yaml: shared.test_subset`
  (targets plus one sub-type per feature type). Enable it with `snakemake --config test_subset=true` in
  `data_wrangling` (builds only the pinned feature tables), `model_training` and `downstream_analysis`
  (models, metrics and figures for the pinned combinations), or set `shared.test_subset.enabled: true` to make it
  permanent. Use the same setting in all three, otherwise downstream looks for models that were not trained.
* Boolean analysis switches in `downstream_analysis/config.yaml`: `workflow.gridded`, `workflow.ogt`, `workflow.niche`
  (each needs the corresponding `model_training` outputs).

## Logs

Every rule names a log file in `params: logfile=...` (`logs/<rule>/<wildcards>.log`, or `logs/<rule>.log`) rather than `log:`,
because snakemake deletes declared log files at the start of every attempt. Stdout and stderr (python `logging`, `print`,
subprocess output, tracebacks) go into it: `script:` rules via `scripts/log_config.py` (`configure_logger` redirects fd 1/2),
shell rules with `exec >> file`. **Attempt 1 overwrites the file (a fresh run replaces the old log); retries append**, each
section starting with `=== rule, attempt N, time ===`. The attempt number is the resource `attempt_no`
(`default-resources: attempt_no=attempt` in each `profiles/default`).

Species workflow: one log per genome, `logs/species_features/batch_<id>/<acc>.log`, shared by barrnap, tRNAscan-SE and GenomeSPOT
(barrnap truncates it on attempt 1, the others append); the batch-level rules have one log each. Local dispatchers
(`run_species_feature_batches`, `species_test_batch`) use a plain `log:` file rewritten per run. Raw PBS output stays in
`~/qsub_logs`; a job killed by OOM or walltime leaves little in the rule log, so look there too.

**Retries:** resources grow with every attempt (`helpers.get_mem_mb/get_runtime/get_threads`: memory doubles, runtime and threads
scale with the attempt number) - there is no reduced "graceful" last attempt. Snakemake's `retries` counts retries, so
attempts = retries + 1 (`retries: TOTAL_ATTEMPTS - 1`). A failure re-runs the whole job (for species batches: all three tools of
that genome).

## Species-feature batches: dispatch, chunks and monitoring

`serpent run_species_feature_batches ...` (or `species_test_batch` for 5 genomes) starts one local **dispatcher** per batch
(`scripts/dispatch_batch.py`). Each dispatcher builds its batch config from the parquet manifest, runs the nested
snakemake quietly (full output in `logs/run_species_feature_batches/<batch>.log`), prints one line when it starts and one
when it ends, and writes `logs/dispatch/<batch>.json` (progress per rule, failed jobs, retries, peak memory of the nested
snakemake). It forwards Ctrl-C/kill to the nested run.

* **Limit:** `species_subworkflow.dispatch_slots` (5) is registered as the resource `dispatch_slot`; every dispatcher uses
  one slot and one CPU, so at most 5 run at once (head node: 8 GB).
* **Monitor:** `python scripts/monitor.py` (separate terminal; q quits and the dispatchers keep running) is a curses table in
  the style of `mqwatch`: one row per batch (state R/D/F/?, time, done/total per tool, retries, peak MB, percent done),
  a dashed rule and a centred summary line at the bottom (running, done, failed, peak, ETA), colours, and keys `a` (hide/show finished) and `f` (failed only).
  Columns drop when the terminal is narrow. Only this process draws, so concurrent batches cannot clash. Without a terminal
  it prints a line per change; `--once` prints the table once.
* **One cluster job per genome:** barrnap, tRNAscan-SE and GenomeSPOT are chained (each takes the previous rule's output as an
  unused input) in one snakemake group (`--group-components genome=1`), so each genome is one cluster job that runs the three
  tools one after another: 1 CPU, memory = the largest of the three, runtime = their sum. Every rule keeps its own conda
  environment. `per_genome_runtime` (40m) is the budget of each tool; `snakemake_mqsub` rounds the job's minutes DOWN to whole
  hours (0 h = killed at once), so keep 3 x it >= 60 min.
* **A failed batch keeps its tables:** the dispatch rules' declared outputs are small markers (`batches/done/batch_<id>.done`,
  `test_features/test.done`, touched only after the nested run succeeds), not the batch tables. Snakemake deletes the outputs of a
  failed job, so with the tables as outputs a batch failing at its last step lost everything it had written. The concat rule depends
  on the markers and reads the tables via `params`. To redo a batch whose markers are missing, rerun its command: finished
  per-genome outputs are kept and only the missing steps run.
* **Batch-level memory** (`species_subworkflow` in `config.yaml`, first attempt, doubled on each retry): `protein_kmers_mem_mb` 20000 and
  `nucleotide_counts_mem_mb` 8000, both measured on a 5,000-genome batch (about 13 GB and 1.3 GB peak). Scale them with `batch_size`.
* **Parquet table:** `species_parquet` writes `species_v2/parquet/<type>/batch_<id>.parquet` (Float64, union of columns, same fill rule as the
  concatenation; about 25 s and 3 GB per genome_spot batch, 62 batches, about 20 GB in all). `sample_wise_features` reads it because polars
  needs about 1.9 MB per row for the genome_spot CSV (measured 2026-11-09: 10.7 GB at 5,000 rows, 20 GB at 10,000), which no job size covers.
  While the table does not exist yet (same run), `sample_wise_features` takes `expected_columns` / `expected_gb` from the config for its request.
* **Concatenation:** `concat_all_species_features` takes the union of columns over batches. For the `nucleotide` table a column missing
  from a batch (a tRNA anticodon or rRNA subunit none of its genomes has) is filled with 0, as inside a batch; other tables keep null.
* **barrnap** writes `barrnap.bed` into its working directory, so concurrent jobs in one directory overwrote each other's file
  (`bedtools getfasta` errors, recovered by retries). Each barrnap job now runs in its own `mktemp -d` directory.
* **Memory:** the snakefile no longer holds three dicts of 306k paths. `outputs/features/species_v2/manifest.parquet`
  (acc, batch, domain, genome/cds/protein path) is built at parse time when missing or stale (patterns, labels file or
  batch size changed; first build globs 306k files, about 6 min) and each dispatcher reads only its own rows.
  Parsing now takes about 1 s and 95 MB.
