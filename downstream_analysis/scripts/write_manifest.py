"""Run manifest: config snapshot, git commit, and checksums of inputs and outputs."""
import datetime as dt
import hashlib
import json
import os
import subprocess

from log_config import configure_logger

logger = configure_logger(os.path.splitext(os.path.basename(__file__))[0])

OUTPUT = snakemake.output["manifest"]
CONFIG = snakemake.params["config_snapshot"]
REPO = snakemake.params["repo_root"]


def file_info(path):
    path = os.fspath(path)
    if not os.path.exists(path):
        return {"path": path, "exists": False}
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = os.stat(path)
    return {
        "path": os.path.relpath(path, REPO) if path.startswith(REPO) else path,
        "exists": True,
        "size_bytes": stat.st_size,
        "modified_utc": dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(),
        "sha256": digest.hexdigest(),
    }


def git_state():
    def run(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=False).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main():
    manifest = {
        "workflow": "downstream_analysis",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": git_state(),
        "config": CONFIG,
        "inputs": {"upstream": [file_info(p) for p in snakemake.input["upstream"]]},
        "outputs": {
            "figures": [file_info(p) for p in snakemake.input["figures"]],
            "tables": [file_info(p) for p in snakemake.input["tables"]],
            "top_models": file_info(snakemake.input["top_models"]),
            "predictions": [file_info(p) for p in snakemake.input["predictions"]],
        },
    }
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)
    logger.info(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
