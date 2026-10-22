"""Per-rule logging for Snakemake `script:` rules.

If this runs inside a script launched by Snakemake and the rule has a `log:` file, stdout and stderr (fd 1 and 2, so
`logging`, `print` and subprocess output alike) are redirected into that file. It is opened with mode "w", so every
(re)run of the job, including retries, overwrites the previous log. Without a log file nothing is redirected.
"""
import logging
import os
import sys

_REDIRECTED = False


def _snakemake_log_path():
    main = sys.modules.get("__main__")
    sm = getattr(main, "snakemake", None)
    try:
        return str(sm.log[0]) if sm is not None and len(sm.log) else None
    except Exception:
        return None


def redirect_to_snakemake_log():
    """Send fd 1 and 2 to the rule's log file (once per process)."""
    global _REDIRECTED
    path = _snakemake_log_path()
    if _REDIRECTED or path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    fh = open(path, "w")
    os.dup2(fh.fileno(), 1)
    os.dup2(fh.fileno(), 2)
    fh.close()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass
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
