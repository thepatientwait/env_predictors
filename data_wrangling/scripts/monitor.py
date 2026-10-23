#!/usr/bin/env python3
"""Live overview of the species-feature batch dispatchers (curses, in the style of mqwatch).

Reads the status files written by `dispatch_batch.py` (logs/dispatch/<batch>.json) and shows one table row per batch plus
a summary footer. Only this process draws; the dispatchers never touch the terminal, so nothing clashes.

    python scripts/monitor.py            # live view; q quits (dispatchers keep running)
    python scripts/monitor.py --once     # print the table once and exit

Keys: q quit | a show/hide finished batches | f failed/stalled only (not shown on screen)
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


def summary(rows, total_batches):
    running = sum(r["code"] == "R" for r in rows)
    stalled = sum(r["code"] == "?" for r in rows)
    failed = sum(r["code"] == "F" for r in rows)
    done = [r for r in rows if r["code"] == "D"]
    peaks = [r["peak"] for r in rows if r["peak"]]
    all_total = total_batches or len(rows)
    parts = [f"{running}/{len(rows)} running", f"{len(done)}/{all_total} done"]
    if failed:
        parts.append(f"{failed} failed")
    if stalled:
        parts.append(f"{stalled} stalled?")
    if peaks:
        parts.append(f"peak {max(peaks):.0f} MB")
    if done and all_total > len(done):
        mean = sum(r["time"] for r in done) / len(done)
        parts.append(f"ETA ~{duration(mean * (all_total - len(done)) / max(running, 1))}")
    return "   ".join(parts)


def format_table(rows, width, show_done=True, only_bad=False):
    """mqwatch-style table: header, dashed rule, fixed-width columns separated by 3 spaces, first column left aligned.

    Returns (header, rule, [(code, line)]). Columns are dropped (nuc, prot, spot, rRNA, tRNA, Retry) until it fits `width`.
    """
    shown = [r for r in rows if (show_done or r["code"] != "D") and (not only_bad or r["code"] in "F?")]
    optional = ["nuc", "prot", "spot", "rRNA", "tRNA"]
    active = [h for h, _ in RULE_COLS]
    show_retry = True

    def build():
        cols = {"Batch": ("l", [r["batch"] for r in shown]), "S": ("r", [r["code"] for r in shown]),
                "Time": ("r", [duration(r["time"]) for r in shown])}
        for h in active:
            cols[h] = ("r", [r["cols"][h] for r in shown])
        if show_retry:
            cols["Retry"] = ("r", [str(r["retries"]) for r in shown])
            cols["Mem (MB)"] = ("r", [(format(r["peak"], ".0f") if r["peak"] else "-") for r in shown])
        cols["%"] = ("r", [f"{100 * r['done'] / r['total']:.0f}%" if r["total"] else "0%" for r in shown])
        widths = {h: max([len(h)] + [len(v) for v in vals]) for h, (_, vals) in cols.items()}
        return cols, widths

    cols, widths = build()
    while sum(widths.values()) + 3 * (len(widths) - 1) > width - 1 and (optional or show_retry):
        if optional:
            active.remove(optional.pop(0))
        else:
            show_retry = False
        cols, widths = build()
    names = list(cols)

    def fmt(h, text):
        return f"{text:<{widths[h]}}" if cols[h][0] == "l" else f"{text:>{widths[h]}}"

    sep = "   "
    header = sep.join(fmt(h, h) for h in names)
    rule = sep.join("-" * widths[h] for h in names)
    lines = []
    for i, r in enumerate(shown):
        lines.append((r["code"], sep.join(fmt(h, cols[h][1][i]) for h in names)))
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
        put(0, "No batch status files yet.")
        stdscr.refresh()
        return
    header, rule, lines = format_table(rows, width, state["show_done"], state["only_bad"])
    put(0, header)
    put(1, rule)
    row = 2
    for code, line in lines:
        if row >= height - 3:
            break
        put(row, line, state["colors"].get(code, 0))
        row += 1
    table_w = min(len(header), width - 1)
    foot = summary(rows, total_b)
    if len(lines) > row - 2:
        foot += f"   (+{len(lines) - (row - 2)} more)"
    put(height - 3, "-" * table_w)
    put(height - 2, f"{foot[:table_w]:^{table_w}}")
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
        header, rule, lines = format_table(rows, 160)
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
