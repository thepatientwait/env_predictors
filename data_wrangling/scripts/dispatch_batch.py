"""Run ONE species-feature batch (a nested snakemake) quietly and report its progress.

Started by the local rules `run_species_feature_batches` / `species_test_batch`. Several of these run at once on the
head node, so this script never draws bars or refreshes the terminal. It

  * builds the batch config from the parquet manifest (only this batch's rows are read),
  * runs the nested snakemake with all of its output written to the batch log (overwritten on every run),
  * parses that output for progress and writes a small status JSON (atomically) that `batch_monitor.py` displays,
  * prints exactly one line when it starts and one when it ends (a failure line names the rules that errored),
  * forwards SIGINT/SIGTERM to the nested snakemake so nothing is orphaned.

Standard library only apart from polars (manifest reading).
"""
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

RE_STATS_ROW = re.compile(r"^(\S+)\s+(\d+)\s*$")
RE_FINISHED = re.compile(r"^\s*Finished jobid: \d+ \(Rule: (\S+)\)")
RE_ERROR = re.compile(r"^\s*Error in rule (\S+?):")
RE_RESTART = re.compile(r"^Trying to restart job")
RE_SUBMITTED = re.compile(r"^Submitted (group )?job")
RE_STEPS = re.compile(r"^(\d+) of (\d+) steps")
RE_DETAIL = re.compile(r"^\s+(message|external_jobid|jobid|log): (.*)$")


class Progress:
    """State machine over the lines of a nested snakemake run."""

    def __init__(self):
        self.total = {}
        self.done = {}
        self.errors = {}
        self.retries = 0
        self.submitted = 0
        self.steps = (0, 0)
        self._in_stats = False
        self.failures = []           # most recent failed jobs: rule, scheduler job id, message
        self._failure = None

    def feed(self, line):
        line = line.rstrip("\n")
        if line.startswith("Job stats:"):
            self._in_stats, self.total = True, {}
            return True
        if self._in_stats:
            m = RE_STATS_ROW.match(line)
            if m and m.group(1) not in ("job", "total"):
                self.total[m.group(1)] = int(m.group(2))
                return True
            if line.startswith("total") or not line.strip():
                self._in_stats = False
            return False
        if self._failure is not None:
            d = RE_DETAIL.match(line)
            if d:
                self._failure[d.group(1)] = d.group(2)[:200]
                return False
            self._failure = None
        m = RE_FINISHED.match(line)
        if m:
            self.done[m.group(1)] = self.done.get(m.group(1), 0) + 1
            return True
        m = RE_ERROR.match(line)
        if m:
            self.errors[m.group(1)] = self.errors.get(m.group(1), 0) + 1
            self._failure = {"rule": m.group(1)}
            self.failures.append(self._failure)
            del self.failures[:-20]
            return True
        if RE_RESTART.match(line):
            self.retries += 1
            return True
        if RE_SUBMITTED.match(line):
            self.submitted += 1
            return True
        m = RE_STEPS.match(line)
        if m:
            self.steps = (int(m.group(1)), int(m.group(2)))
            return True
        return False

    def snapshot(self):
        return {"per_rule": {r: [self.done.get(r, 0), n] for r, n in self.total.items()},
                "steps": list(self.steps), "errors": dict(self.errors), "retries": self.retries,
                "submitted": self.submitted, "failures": self.failures[-20:]}


def peak_rss_mb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def write_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def build_batch_config(args, settings):
    import polars as pl

    lf = pl.scan_parquet(settings["manifest"])
    if args.n_genomes:
        frame = lf.filter(pl.col("batch_id") == "0").head(args.n_genomes).collect()
    else:
        frame = lf.filter(pl.col("batch_id") == args.batch_id).collect()
    if frame.height == 0:
        sys.exit(f"batch {args.batch_id}: no genomes in {settings['manifest']}")
    accs = frame["acc"].to_list()
    config = {
        "batch_id": args.batch_id,
        "feature_types": settings["feature_types"],
        "genome_batch": dict(zip(accs, frame["genome"].to_list())),
        "cds_batch": dict(zip(accs, frame["cds"].to_list())),
        "protein_batch": dict(zip(accs, frame["protein"].to_list())),
        "domain_map": dict(zip(accs, frame["domain"].to_list())),
        "output_dir": settings["output_dir"],
        "base_mem_mb": settings["batch_base_mem_mb"],
        "base_runtime": settings["batch_base_runtime"],
        "per_genome_runtime": settings["per_genome_runtime"],
        "total_attempts": settings["total_attempts"],
        "count_threads": settings["count_threads"],
        "protein_kmers_mem_mb": settings["protein_kmers_mem_mb"],
        "nucleotide_counts_mem_mb": settings["nucleotide_counts_mem_mb"],
    }
    if settings.get("pixi_envs_dir"):
        config["pixi_envs_dir"] = settings["pixi_envs_dir"]
    out = Path(settings["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / f"config_batch_{args.batch_id}.json"
    config_file.write_text(json.dumps(config))
    return config_file, len(accs)


def nested_command(settings, config_file):
    # the three per-genome tools form one group job per genome (rules are chained in species_features.smk)
    cmd = [sys.executable, "-m", "snakemake",
           "--snakefile", settings["snakefile"], "--configfile", str(config_file),
           "-j", str(settings["jobs"]), "--keep-going",
           "--scheduler", "greedy", "--max-status-checks-per-second", "2",
           "--group-components", "genome=1"]
    if settings.get("profile"):
        profile = os.path.expanduser(settings["profile"])
        if os.sep in profile and not os.path.isdir(profile):
            sys.exit(f"snakemake profile directory not found: {profile}")
        cmd += ["--profile", profile]
    if settings.get("rerun_incomplete"):
        cmd.append("--rerun-incomplete")
    if settings.get("use_conda"):
        cmd += ["--software-deployment-method", "conda"]
    if settings.get("nolock"):
        cmd.append("--nolock")
    return cmd


def fmt_duration(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--log", required=True, help="file receiving the nested snakemake's full output")
    parser.add_argument("--settings", required=True, help="JSON with the run settings")
    parser.add_argument("--n-genomes", type=int, default=0, help="test mode: only the first N genomes of batch 0")
    args = parser.parse_args()
    settings = json.loads(args.settings)
    tag = f"[batch {args.batch_id}]"

    status_dir = Path(settings["status_dir"])
    status_dir.mkdir(parents=True, exist_ok=True)
    status_file = status_dir / f"{args.batch_id}.json"
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    config_file, n = build_batch_config(args, settings)
    progress = Progress()
    started = time.time()
    state = {"state": "running", "batch": args.batch_id, "n_genomes": n, "started": started,
             "log": args.log, "pid": os.getpid()}
    lock = threading.Lock()
    child = {"proc": None}

    peak = {"mb": None}

    def publish(final=False):
        with lock:
            seen = peak_rss_mb(child["proc"].pid) if child["proc"] else None
            if seen is not None:
                peak["mb"] = max(seen, peak["mb"] or 0)
            payload = {**state, **progress.snapshot(), "updated": time.time(), "peak_rss_mb": peak["mb"]}
            write_json_atomic(status_file, payload)

    publish()
    print(f"{tag} started: {n} genomes, log {args.log}", flush=True)

    proc = subprocess.Popen(nested_command(settings, config_file), cwd=settings["cwd"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    child["proc"] = proc

    def forward(signum, _frame):
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            pass
        state["state"] = "interrupted"

    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)

    stop = threading.Event()

    def heartbeat():
        while not stop.wait(5):
            publish()

    threading.Thread(target=heartbeat, daemon=True).start()

    last_write = 0.0
    with open(args.log, "w") as log:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            with lock:
                changed = progress.feed(line)
            if changed and time.time() - last_write > 1.0:
                publish()
                last_write = time.time()
    code = proc.wait()
    stop.set()

    state["state"] = "done" if code == 0 else ("interrupted" if state["state"] == "interrupted" else "failed")
    state["finished"] = time.time()
    state["exit_code"] = code
    publish(final=True)

    took = fmt_duration(state["finished"] - started)
    if code == 0:
        n_failed = sum(progress.errors.values())
        note = f" (recovered after {progress.retries} retries; {n_failed} job failures, see {args.log})" if progress.retries else ""
        print(f"{tag} done in {took}{note}", flush=True)
    else:
        failed = ", ".join(f"{r} x{c}" for r, c in progress.errors.items()) or "see log"
        print(f"{tag} {state['state'].upper()} after {took} (exit {code}; errors: {failed}); log: {args.log}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
