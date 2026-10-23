"""Per-rule logging for Snakemake `script:` rules.

A rule names its log file in `params: logfile="logs/...log"` (not in `log:`: snakemake deletes declared log files at the
start of every attempt, which would erase the log of a failed attempt when the job is retried). When the script calls
`configure_logger`, stdout and stderr (fd 1 and 2, so `logging`, `print`, subprocess output and tracebacks alike) are
redirected into that file:

  * attempt 1 truncates it (a fresh run overwrites the previous run's log),
  * later attempts append, each starting with a `=== rule, attempt N, time ===` line.

Several rules may share one file (e.g. the per-genome log of the species workflow): the first rule sets `log_first=True`
(the default) and truncates on attempt 1, the others set `params: log_first=False` and always append.

The attempt number comes from the resource `attempt_no` (profiles/default sets `default-resources: attempt_no=attempt`);
without it every run counts as attempt 1.
"""
import logging
import os
import sys
import time

_REDIRECTED = False


def _destination(sm):
    """(path, truncate) for this job, or (None, False)."""
    params = getattr(sm, "params", None)
    shared = params.get("logfile") if params is not None and hasattr(params, "get") else None
    attempt = 1
    try:
        attempt = int(sm.resources.get("attempt_no", 1))
    except Exception:
        pass
    if shared:
        first = params.get("log_first", True) if hasattr(params, "get") else True
        return str(shared), bool(first) and attempt == 1
    return None, False


def redirect_to_snakemake_log():
    """Send fd 1 and 2 to the job's log (once per process)."""
    global _REDIRECTED
    sm = getattr(sys.modules.get("__main__"), "snakemake", None)
    if _REDIRECTED or sm is None:
        return
    path, truncate = _destination(sm)
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    fh = open(path, "w" if truncate else "a")
    os.dup2(fh.fileno(), 1)
    os.dup2(fh.fileno(), 2)
    fh.close()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass
    attempt = getattr(sm.resources, "get", lambda *_: 1)("attempt_no", 1)
    print(f"=== {getattr(sm, 'rule', '?')}, attempt {attempt}, {time.strftime('%F %T')} ===", flush=True)
    _REDIRECTED = True


def configure_logger(file_path=None):
    redirect_to_snakemake_log()
    if file_path is not None:
        logger_name = os.path.splitext(os.path.basename(file_path))[0]
    else:
        logger_name = __name__
    logger = logging.getLogger(logger_name)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stderr,
    )

    return logger
