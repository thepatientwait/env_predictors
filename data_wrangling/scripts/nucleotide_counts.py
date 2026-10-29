"""Nucleotide features of a batch of genomes (cheap; the RNA tools ran in earlier rules).

Per genome: gDNA k-mers (1, 2, canonical 4), cDNA k-mers (1, 2, 4) and in-frame codons, tRNA/rRNA
sequence k-mers (1, 2) plus anticodon / subunit counts parsed from the consolidated tool outputs.
"""
import faulthandler
import os
import re
import signal
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import polars as pl

from kmers import dna_features, read_fasta
from log_config import configure_logger
from rna_batch import read_consolidated

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

# A batch normally takes 5-10 min. Attempts of this rule have hung for the whole walltime (1-3 h) with the CPU work long finished,
# so a stall is detected here instead of by PBS: if no genome completes for STALL_MINUTES, or the final table is not written within
# STALL_MINUTES, the stack of every process is written to the log and the attempt fails at once (snakemake then retries it).
STALL_SECONDS = 60 * float(os.environ.get("NUCLEOTIDE_COUNTS_STALL_MINUTES", 20))
PROGRESS_EVERY = 500

TRNA_ITEM = re.compile(r"\((\w+)\)")            # anticodon, e.g. 'Ala (TGC) 72 bp'
RRNA_ITEM = re.compile(r"^\s*(.*?)\s*::")       # barrnap product, e.g. '16S_rRNA::contig:1-1500(+)'


def rna_features(records, prefix, pattern, item_name):
    feats = dna_features([seq for _, seq in records], prefix, ks=(1, 2))
    items = {}
    for header, _ in records:
        m = pattern.search(header)
        if m:
            items[m.group(1)] = items.get(m.group(1), 0) + 1
    feats.update({f"{prefix}_{item_name}_{k}": v for k, v in items.items()})
    feats[f"total_{prefix}_{item_name}_count"] = sum(items.values())
    return feats


def _worker_init():
    """Let the parent ask a worker for its stack (SIGUSR1) when the pool stalls; the trace goes to the job log (stderr)."""
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)


def genome_row(args):
    acc, full_fna, cds_fna, trna, rrna = args
    t0 = time.time()
    row = {"acc": acc}
    row.update(rna_features(trna, "tRNA", TRNA_ITEM, "anticodon"))
    row.update(rna_features(rrna, "rRNA", RRNA_ITEM, "subunit"))
    t1 = time.time()
    row.update(dna_features((s for _, s in read_fasta(full_fna)), "gDNA", canonical_k=(4,)))
    t2 = time.time()
    row.update(dna_features((s for _, s in read_fasta(cds_fna)), "cDNA", ks=(1, 2, 4), codons=True))
    t3 = time.time()
    return row, (t1 - t0, t2 - t1, t3 - t2)


def abort_stalled(pool, pending, done, total, jobs):
    """Log where everything is stuck, then end the attempt."""
    logger.error(f"STALL: no genome finished for {STALL_SECONDS / 60:.0f} min ({done}/{total} done, {len(pending)} running or queued)")
    logger.error("pending (first 5): " + ", ".join(jobs[i][0] for i in sorted(pending.values())[:5]))
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)         # parent
    try:
        for proc in list(pool._processes.values()):                        # workers: stack of each, then kill
            os.kill(proc.pid, signal.SIGUSR1)
        time.sleep(5)
        for proc in list(pool._processes.values()):
            proc.kill()
    except Exception as exc:                                               # private attribute; never mask the stall itself
        logger.error(f"could not signal the workers: {exc!r}")
    sys.stderr.flush()
    os._exit(1)


def main():
    t_start = time.time()
    accs = list(snakemake.params["accs"])
    full, cds = list(snakemake.input["full_fna"]), list(snakemake.input["coding_fna"])
    trna, rrna = read_consolidated(snakemake.input["trna"]), read_consolidated(snakemake.input["rrna"])
    missing = [a for a in accs if a not in trna or a not in rrna]
    if missing:
        raise ValueError(f"{len(missing)} genomes missing from the consolidated RNA files, e.g. {missing[:3]}")
    logger.info(f"{len(accs)} genomes; RNA tables read in {time.time() - t_start:.0f} s; {max(1, int(snakemake.threads))} workers, stall limit {STALL_SECONDS / 60:.0f} min")

    jobs = [(a, f, c, trna[a], rrna[a]) for a, f, c in zip(accs, full, cds)]
    threads = max(1, int(snakemake.threads))
    rows, stage = [None] * len(jobs), [0.0, 0.0, 0.0]
    slowest = []
    t_pool = time.time()
    with ProcessPoolExecutor(max_workers=threads, initializer=_worker_init) as pool:
        pending = {pool.submit(genome_row, j): i for i, j in enumerate(jobs)}
        done = 0
        while pending:
            finished, _ = wait(list(pending), timeout=STALL_SECONDS, return_when=FIRST_COMPLETED)
            if not finished:
                abort_stalled(pool, pending, done, len(jobs), jobs)
            for fut in finished:
                i = pending.pop(fut)
                rows[i], times = fut.result()
                done += 1
                for k in range(3):
                    stage[k] += times[k]
                slowest.append((sum(times), jobs[i][0]))
                if done % PROGRESS_EVERY == 0 or done == len(jobs):
                    el = time.time() - t_pool
                    logger.info(f"{done}/{len(jobs)} genomes in {el:.0f} s ({done / el:.1f}/s)")
    slowest.sort(reverse=True)
    logger.info(f"worker seconds: RNA k-mers {stage[0]:.0f}, genome k-mers {stage[1]:.0f}, CDS k-mers {stage[2]:.0f}; "
                f"slowest genomes: " + ", ".join(f"{a} {t:.1f}s" for t, a in slowest[:3]))

    out = snakemake.output["batch_output"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    faulthandler.dump_traceback_later(STALL_SECONDS, exit=True, file=sys.stderr)    # a hang while building / writing the table ends the attempt with a stack
    t0 = time.time()
    # tRNA anticodons / rRNA subunits are only listed for genomes that have them: absent = a count of 0, not missing
    table = pl.from_dicts(rows, infer_schema_length=None).with_columns(pl.exclude('acc').fill_null(0))
    logger.info(f"table built in {time.time() - t0:.0f} s: {table.height} x {table.width}")
    table.write_csv(out)
    faulthandler.cancel_dump_traceback_later()
    logger.info(f"wrote {out}: {len(rows)} genomes ({time.time() - t_start:.0f} s in total)")


if __name__ == "__main__":
    main()
