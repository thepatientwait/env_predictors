"""Live overview of the species-feature batch dispatchers (one process, no coordination problems).

Reads the status files written by `dispatch_batch.py` (logs/dispatch/<batch>.json) and shows, for every running batch,
two lines (counts per rule + a short summary) and a progress bar, plus one overall bar of finished batches.
Only this process draws; the dispatchers never touch the terminal, so bars cannot fight each other.

    pixi run python scripts/batch_monitor.py              # live view, Ctrl-C to leave (dispatchers keep running)
    pixi run python scripts/batch_monitor.py --once       # print the current state once and exit
    pixi run python scripts/batch_monitor.py --total 62   # total number of batches (default: from the manifest)

When stdout is not a terminal it prints one plain line per change instead of redrawing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

SHORT = {"trnascan": "tRNA", "barrnap": "rRNA", "consolidate_rna": "rna", "nucleotide_counts": "nuc",
         "genome_spot_features": "spot", "concat_genome_spot": "cat", "protein_kmers": "prot",
         "merge_genome_spot": "merge", "all": None}
STALE_SECONDS = 60


def load_status(status_dir):
    rows = []
    for path in sorted(Path(status_dir).glob("*.json")):
        try:
            rows.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue          # being replaced; picked up on the next refresh
    return rows


def duration(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def describe(row, now):
    """(counts line, summary line, done, total) for one batch."""
    parts = []
    for rule, (done, total) in row.get("per_rule", {}).items():
        label = SHORT.get(rule, rule)
        if label:
            parts.append(f"{label} {done}/{total}")
    errors = sum(row.get("errors", {}).values())
    state = row.get("state", "?")
    age = now - row.get("updated", now)
    if state == "running" and age > STALE_SECONDS:
        state = "stalled?"
    mem = row.get("peak_rss_mb")
    summary = (f"{state} | {duration(now - row['started'])} | retries {row.get('retries', 0)} | "
               f"failed jobs {errors}" + (f" | peak {mem:.0f} MB" if mem else ""))
    steps = row.get("steps") or [0, 0]
    done = sum(d for r, (d, t) in row.get("per_rule", {}).items() if SHORT.get(r, 1) is not None)
    total = sum(t for r, (d, t) in row.get("per_rule", {}).items() if SHORT.get(r, 1) is not None)
    return "  ".join(parts) or "waiting for the job table", summary, done, total


def total_batches(_status_dir, given):
    if given:
        return given
    try:
        return len(json.loads(Path("outputs/features/species_v2/manifest.json").read_text())["batch_ids"])
    except Exception:
        return None


def plain_loop(args):
    last = {}
    while True:
        now = time.time()
        for row in load_status(args.status_dir):
            counts, summary, done, total = describe(row, now)
            line = f"batch {row['batch']}: {counts} | {summary}"
            key = (counts, row.get("state"))
            if last.get(row["batch"]) != key:
                last[row["batch"]] = key
                print(line, flush=True)
        if args.once:
            return
        time.sleep(args.interval)


def bar_loop(args):
    from tqdm import tqdm

    total_b = total_batches(args.status_dir, args.total)
    overall = tqdm(total=total_b, position=0, desc="batches done", unit="batch", leave=True, dynamic_ncols=True)
    slots = {}          # batch id -> (count text bar, tqdm bar)
    finished = set()

    def free_slot():
        used = {entry[0] for entry in slots.values()}
        pos = 1
        while pos in used:
            pos += 2
        return pos

    try:
        while True:
            now = time.time()
            rows = load_status(args.status_dir)
            for row in rows:
                b = row["batch"]
                counts, summary, done, total = describe(row, now)
                if row.get("state") in ("done", "failed", "interrupted"):
                    if b in slots:
                        for part in slots.pop(b)[1:]:
                            part.close()
                    if b not in finished:
                        finished.add(b)
                        overall.update(1 if row["state"] == "done" else 0)
                        tqdm.write(f"batch {b}: {summary}")
                    continue
                if b not in slots:
                    pos = free_slot()
                    bar = tqdm(total=max(total, 1), position=pos, unit="job", dynamic_ncols=True,
                               bar_format="{desc} {bar} {n_fmt}/{total_fmt}", leave=False)
                    text = tqdm(total=0, position=pos + 1, bar_format="{desc}", leave=False)
                    slots[b] = (pos, bar, text)
                pos, bar, text = slots[b]
                bar.total = max(total, 1)
                bar.n = done
                bar.set_description_str(f"batch {b:>3}")
                text.set_description_str(f"    {counts}  |  {summary}")
                bar.refresh()
                text.refresh()
            if args.once or (total_b and len(finished) >= total_b and not slots):
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        for entry in slots.values():
            for bar in entry[1:]:
                bar.close()
        overall.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status-dir", default="logs/dispatch")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between refreshes")
    parser.add_argument("--total", type=int, default=0, help="total number of batches for the overall bar")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if sys.stdout.isatty():
        try:
            import tqdm  # noqa: F401
        except ImportError:
            plain_loop(args)
        else:
            bar_loop(args)
    else:
        plain_loop(args)


if __name__ == "__main__":
    main()
