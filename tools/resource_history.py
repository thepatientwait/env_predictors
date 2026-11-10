#!/usr/bin/env python3
"""What did the cluster jobs really use? Requested vs used memory and walltime per rule, from ``~/qsub_logs``.

    resource_history.py collect OUT.tsv [--since 2025-12-01] [--workflow model_training ...] [--rule logo ...] [--skip genome]
    resource_history.py summary JOBS.tsv [--rule sample_wise_features] [--by feature_type,agg]

``collect`` reads the ``.OU`` / ``.ER`` file of every job directory ``<date>/<workflow>.<rule>.<jobid>-<n>/`` (written by ``mqsub
--segregated-log-files``): the PBS accounting block (``Resource_List`` = requested, ``resources_used`` = used, ``Exit_status``) and, from
the Snakemake lines in ``.ER``, the wildcards of the job. One row per job. ``summary`` groups the rows (default: by rule) and shows
how much was requested against what was used (median / 95th percentile / maximum of the successful jobs) and how many jobs failed
with which exit status, so a request can be set from evidence: peak of the successful jobs times a margin, not a guess.

Exit status: 0 ok; 1 the script failed (OOM inside Python is usually exit 1 with ``MemoryError`` or a killed process);
143 = SIGTERM, which PBS sends when the walltime or memory limit is hit; -29 = killed by PBS (memory limit exceeded).
"""
import argparse
import csv
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LOGS = Path(os.environ.get("QSUB_LOGS", Path.home() / "qsub_logs"))
COLUMNS = ["date", "workflow", "rule", "jobid", "wildcards", "req_mem_gb", "used_mem_gb", "req_wall_min", "used_wall_min", "req_cpus", "cput_min", "exit"]
JOB_DIR = re.compile(r"^(?P<workflow>[A-Za-z_0-9]+)\.(?P<rule>[A-Za-z_0-9]+)\.(?P<jobid>\d+)-\d+$")
SNAKEJOB_DIR = re.compile(r"^snakejob(?P<rule>[A-Za-z_0-9]+)\.(?P<jobid>\d+)\.sh-\d+$")         # unpatched snakemake_mqsub: no workflow in the name
WORKFLOW_IN_LOG = re.compile(r"Snakefile:\s*\S*/([A-Za-z_0-9]+)/snakefile")


def hms(text):
    """``HH:MM:SS`` (or ``DD:HH:MM:SS``) -> minutes, ``None`` if empty."""
    if not text:
        return None
    seconds = sum(int(p) * m for p, m in zip(reversed(text.split(":")), (1, 60, 3600, 86400)))
    return round(seconds / 60, 1)


def mem_gb(text):
    """``48gb`` / ``1234kb`` / ``500mb`` -> GB."""
    m = re.match(r"^(\d+(?:\.\d+)?)([kmgt]?)b$", (text or "").strip().lower())
    if not m:
        return None
    return round(float(m.group(1)) * {"k": 1 / 1048576, "m": 1 / 1024, "g": 1, "t": 1024, "": 1 / 1073741824}[m.group(2)], 2)


def field(text, name):
    m = re.search(rf"^{name}\s*:\s*(.*)$", text, re.M)
    return m.group(1).strip() if m else ""


def parse_job(ou_text, er_text=""):
    """Requested and used resources, exit status and wildcards of one job from its output files."""
    request = dict(kv.split("=", 1) for kv in field(ou_text, "Resource_List").split(",") if "=" in kv)
    used = dict(kv.split("=", 1) for kv in field(ou_text, "resources_used").split(",") if "=" in kv)
    wild = re.findall(r"wildcards:\s*(.*)", er_text) or re.findall(r"wildcards:\s*(.*)", ou_text)
    return {"req_mem_gb": mem_gb(request.get("mem")), "used_mem_gb": mem_gb(used.get("mem")),
            "req_wall_min": hms(request.get("walltime")), "used_wall_min": hms(used.get("walltime")),
            "req_cpus": request.get("ncpus", ""), "cput_min": hms(used.get("cput")), "exit": field(ou_text, "Exit_status"),
            "wildcards": (wild[-1].strip() if wild else "")}


def read_head(path, limit=60000):
    try:
        with open(path, "r", errors="replace") as handle:
            return handle.read(limit)
    except OSError:
        return ""


def collect(since="", workflows=(), rules=(), skip=("genome",), root=LOGS):
    rows = []
    for day in sorted(os.listdir(root)):
        if day < since or not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
            continue
        for name in os.listdir(root / day):
            m = JOB_DIR.match(name)
            old = None if m else SNAKEJOB_DIR.match(name)
            if not (m or old):
                continue
            rule = (m or old)["rule"]
            if rule in skip or (rules and rule not in rules):
                continue
            if m and workflows and m["workflow"] not in workflows:
                continue
            folder = root / day / name
            files = os.listdir(folder)
            ou = next((f for f in files if f.endswith(".OU")), None)
            er = next((f for f in files if f.endswith(".ER")), None)
            if not ou:
                continue
            er_text = read_head(folder / er) if er else ""
            workflow = m["workflow"] if m else (WORKFLOW_IN_LOG.search(er_text) or [None, ""])[1]
            if old and workflows and workflow not in workflows:
                continue
            row = parse_job(read_head(folder / ou), er_text)
            rows.append({"date": day, "workflow": workflow, "rule": rule, "jobid": (m or old)["jobid"], **row})
    return rows


def write_rows(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        out = []
        for r in csv.DictReader(handle, delimiter="\t"):
            for key in ("req_mem_gb", "used_mem_gb", "req_wall_min", "used_wall_min", "cput_min"):
                r[key] = float(r[key]) if r.get(key) not in (None, "") else None
            out.append(r)
        return out


def wildcard_value(wildcards, key):
    m = re.search(rf"(?:^|,\s*){key}=([^,]+)", wildcards or "")
    return m.group(1) if m else ""


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def summarise(rows, by=("rule",)):
    """``[{group..., jobs, ok, failed, req_mem_gb, used_p50, used_p95, used_max, req_wall_min, wall_p50, wall_p95, wall_max, over_mem, exits}]``."""
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] if k in r else wildcard_value(r["wildcards"], k) for k in by)
        groups[key].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        ok = [r for r in rs if r["exit"] == "0"]
        failed = [r for r in rs if r["exit"] not in ("0", "")]
        row = dict(zip(by, key))
        row.update({"jobs": len(rs), "ok": len(ok), "failed": len(failed),
                    "exits": " ".join(f"{e}:{n}" for e, n in sorted({e: sum(r['exit'] == e for r in failed) for e in {r['exit'] for r in failed}}.items()))})
        for label, field_used, field_req in (("mem", "used_mem_gb", "req_mem_gb"), ("wall", "used_wall_min", "req_wall_min")):
            used = [r[field_used] for r in ok if r[field_used] is not None]
            req = [r[field_req] for r in rs if r[field_req] is not None]
            if used:
                row.update({f"{label}_req_med": round(statistics.median(req), 1) if req else None, f"{label}_used_p50": round(statistics.median(used), 1),
                            f"{label}_used_p95": round(quantile(used, 0.95), 1), f"{label}_used_max": round(max(used), 1)})
                if req:
                    row[f"{label}_req_over_max"] = round(statistics.median(req) / max(max(used), 0.01), 1)
        out.append(row)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("out"); c.add_argument("--since", default="")
    c.add_argument("--workflow", nargs="*", default=[]); c.add_argument("--rule", nargs="*", default=[]); c.add_argument("--skip", nargs="*", default=["genome"])
    s = sub.add_parser("summary")
    s.add_argument("jobs"); s.add_argument("--rule", nargs="*", default=[]); s.add_argument("--by", default="rule")
    args = parser.parse_args(argv)
    if args.command == "collect":
        rows = collect(args.since, args.workflow, args.rule, args.skip)
        write_rows(rows, args.out)
        print(f"{len(rows)} jobs -> {args.out}")
    else:
        rows = [r for r in read_rows(args.jobs) if not args.rule or r["rule"] in args.rule]
        table = summarise(rows, tuple(args.by.split(",")))
        if not table:
            print("no jobs")
            return
        columns = list(table[0])
        print("\t".join(columns))
        for r in table:
            print("\t".join("" if r.get(k) is None else str(r.get(k, "")) for k in columns))


if __name__ == "__main__":
    main()
