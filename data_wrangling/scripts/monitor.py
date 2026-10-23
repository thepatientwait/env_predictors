#!/usr/bin/env python3
"""Live overview of the species-feature batch dispatchers (curses, in the style of mqwatch).

Reads the status files written by `dispatch_batch.py` (logs/dispatch/<batch>.json) and shows one table row per batch plus
a summary footer. Only this process draws; the dispatchers never touch the terminal, so nothing clashes.

    python scripts/monitor.py            # live view; q quits (dispatchers keep running)
    python scripts/monitor.py --once     # print the table once and exit

Keys: q quit | a show/hide finished batches | f failed/stalled only
Without a terminal it prints one plain line per change instead.
"""
import argparse
import curses
import json
import sys
import time
from pathlib import Path

STALE_SECONDS = 60
# columns showing done/total of a rule: header -> rule name
RULE_COLS = [("tRNA", "trnascan"), ("rRNA", "barrnap"), ("spot", "genome_spot_features"),
             ("prot", "protein_kmers"), ("nuc", "nucleotide_counts")]
ORDER = {"R": 0, "?": 1, "F": 2, "D": 3}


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


def state_code(row, now):
    state = row.get("state")
    if state == "done":
        return "D"
    if state in ("failed", "interrupted"):
        return "F"
    if now - row.get("updated", now) > STALE_SECONDS:
        return "?"
    return "R"


def job_counts(row):
    """(done, total) over the real rules (the final 'all' target is not counted)."""
    per = {r: v for r, v in row.get("per_rule", {}).items() if r != "all"}
    return sum(v[0] for v in per.values()), sum(v[1] for v in per.values())


def build_rows(status_dir, now):
    rows = []
    for r in load_status(status_dir):
        code = state_code(r, now)
        done, total = job_counts(r)
        end = r.get("finished") or now
        per = r.get("per_rule", {})
        rows.append({
            "batch": str(r["batch"]), "code": code, "time": end - r["started"], "done": done, "total": total,
            "cols": {h: (f"{per[k][0]}/{per[k][1]}" if k in per else "-") for h, k in RULE_COLS},
            "errors": sum(r.get("errors", {}).values()), "retries": r.get("retries", 0),
            "peak": r.get("peak_rss_mb"), "n": r.get("n_genomes", 0),
        })
    rows.sort(key=lambda x: (ORDER[x["code"]], int(x["batch"]) if x["batch"].isdigit() else 1 << 30, x["batch"]))
    return rows


def bar(done, total, width):
    width = max(width, 6)
    frac = done / total if total else 0.0
    filled = int(round(frac * (width - 2)))
    return "[" + "#" * filled + "-" * (width - 2 - filled) + "]"


def summary(rows, total_batches):
    running = sum(r["code"] == "R" for r in rows)
    stalled = sum(r["code"] == "?" for r in rows)
    failed = sum(r["code"] == "F" for r in rows)
    done = [r for r in rows if r["code"] == "D"]
    peaks = [r["peak"] for r in rows if r["peak"]]
    all_total = total_batches or len(rows)
    parts = [f"{running} running", f"{len(done)}/{all_total} done", f"{failed} failed"]
    if stalled:
        parts.append(f"{stalled} stalled?")
    if peaks:
        parts.append(f"peak {max(peaks):.0f} MB")
    if done and all_total > len(done):
        mean = sum(r["time"] for r in done) / len(done)
        slots = max(running, 1)
        parts.append(f"ETA ~{duration(mean * (all_total - len(done)) / slots)}")
    return "   ".join(parts)


def format_table(rows, width, show_done=True, only_bad=False):
    """Return (header, rule, [(code, line)]) fitted to `width` (optional columns drop when narrow)."""
    shown = [r for r in rows if (show_done or r["code"] != "D") and (not only_bad or r["code"] in "F?")]
    cols = [h for h, _ in RULE_COLS]
    optional = ["nuc", "prot", "spot", "rRNA", "tRNA"]          # dropped in this order when narrow

    base = {"Batch": max([5] + [len(r["batch"]) for r in shown]), "S": 1, "Time": 7, "Err/Re": 6, "Peak": 6}
    min_bar = 8                      # "[" + 6 + "]"; plus " 100%" after the bar
    tail = ["Err/Re", "Peak"]        # last resort: dropped after the optional rule columns
    active = list(cols)

    def build_widths():
        w = dict(base)
        for h in active:
            w[h] = max([len(h)] + [len(r["cols"][h]) for r in shown])
        return {h: v for h, v in w.items() if h not in dropped}

    dropped = set()

    def used(w):
        return sum(w.values()) + 3 * len(w) + min_bar + 5       # separators incl. the one before the bar

    w = build_widths()
    while used(w) > width - 1 and (optional or tail):
        drop = optional.pop(0) if optional else tail.pop()
        if drop in active:
            active.remove(drop)
        else:
            dropped.add(drop)
        w = build_widths()
    prog_w = min(40, max(min_bar, width - 1 - (used(w) - min_bar)))
    heads = ["Batch", "S", "Time"] + active + [h for h in ("Err/Re", "Peak") if h in w]
    header = "   ".join(f"{h:<{w[h]}}" if h in ("Batch", "S") else f"{h:>{w[h]}}" for h in heads) + "   Progress"
    rule = "   ".join("-" * w[h] for h in heads) + "   " + "-" * (prog_w + 5)
    lines = []
    for r in shown:
        cells = [f"{r['batch']:<{w['Batch']}}", f"{r['code']:<1}", f"{duration(r['time']):>{w['Time']}}"]
        cells += [f"{r['cols'][h]:>{w[h]}}" for h in active]
        if "Err/Re" in w:
            cells.append(f"{str(r['errors']) + '/' + str(r['retries']):>{w['Err/Re']}}")
        if "Peak" in w:
            cells.append(f"{(format(r['peak'], '.0f') if r['peak'] else '-'):>{w['Peak']}}")
        pct = f"{100 * r['done'] / r['total']:3.0f}%" if r["total"] else "  0%"
        lines.append((r["code"], "   ".join(cells) + "   " + bar(r["done"], r["total"], prog_w) + " " + pct))
    return header, rule, lines


def total_batches(given):
    if given:
        return given
    try:
        return len(json.loads(Path("outputs/features/species_v2/manifest.json").read_text())["batch_ids"])
    except Exception:
        return None


def draw(stdscr, args, state, total_b):
    height, width = stdscr.getmaxyx()
    rows = build_rows(args.status_dir, time.time())
    stdscr.erase()

    def put(y, text, attr=0):
        if 0 <= y < height:
            try:
                stdscr.addstr(y, 0, text[:max(width - 1, 0)], attr)
            except curses.error:
                pass

    if not rows:
        put(0, f"No batch status files in {args.status_dir} yet.")
        stdscr.refresh()
        return
    header, rule, lines = format_table(rows, width, state["show_done"], state["only_bad"])
    put(0, header, curses.A_BOLD)
    put(1, rule)
    room = max(height - 5, 0)
    for i, (code, line) in enumerate(lines[:room]):
        put(2 + i, line, state["colors"].get(code, 0))
    hidden = len(lines) - room
    foot = summary(rows, total_b) + (f"   (+{hidden} more)" if hidden > 0 else "")
    put(height - 3, "-" * min(len(header), width - 1))
    put(height - 2, f"{foot:^{min(max(len(header), len(foot)), width - 1)}}", curses.A_BOLD)
    put(height - 1, "q quit  a finished on/off  f failed only", curses.A_DIM)
    stdscr.refresh()


def curses_main(stdscr, args):
    curses.curs_set(0)
    curses.use_default_colors()
    colors = {}
    if curses.has_colors():
        for i, (code, fg) in enumerate((("R", curses.COLOR_YELLOW), ("D", curses.COLOR_GREEN),
                                        ("F", curses.COLOR_RED), ("?", curses.COLOR_MAGENTA)), start=1):
            curses.init_pair(i, fg, -1)
            colors[code] = curses.color_pair(i)
    state = {"show_done": True, "only_bad": False, "colors": colors}
    total_b = total_batches(args.total)
    stdscr.timeout(200)          # getch blocks at most 200 ms so keys respond at once
    last = 0.0
    while True:
        if time.time() - last >= args.interval:
            draw(stdscr, args, state, total_b)
            last = time.time()
        key = stdscr.getch()
        if key in (ord("q"), 27):
            break
        if key == ord("a"):
            state["show_done"] = not state["show_done"]
            last = 0
        elif key == ord("f"):
            state["only_bad"] = not state["only_bad"]
            last = 0
        elif key == curses.KEY_RESIZE:
            last = 0


def plain(args, loop):
    total_b = total_batches(args.total)
    seen = {}
    while True:
        rows = build_rows(args.status_dir, time.time())
        for r in rows:
            key = (r["code"], r["done"], r["errors"])
            if seen.get(r["batch"]) != key:
                seen[r["batch"]] = key
                c = r["cols"]
                print(f"batch {r['batch']} {r['code']} {duration(r['time'])} "
                      + " ".join(f"{h} {c[h]}" for h, _ in RULE_COLS if c[h] != "-")
                      + f" | failed {r['errors']} retried {r['retries']}", flush=True)
        if not loop:
            if rows:
                print(summary(rows, total_b))
            return
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status-dir", default="logs/dispatch")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between redraws")
    parser.add_argument("--total", type=int, default=0, help="total number of batches (default: from the manifest)")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.once and sys.stdout.isatty():
        rows = build_rows(args.status_dir, time.time())
        width = 160
        header, rule, lines = format_table(rows, width)
        print("\n".join([header, rule] + [l for _, l in lines] + ["", summary(rows, total_batches(args.total))]))
    elif sys.stdout.isatty() and not args.once:
        try:
            curses.wrapper(curses_main, args)
        except KeyboardInterrupt:
            pass
    else:
        try:
            plain(args, loop=not args.once)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
