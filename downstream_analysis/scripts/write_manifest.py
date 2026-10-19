import hashlib
import json
import os
from datetime import datetime, timezone

from log_config import configure_logger

script_name = os.path.splitext(os.path.basename(__file__))[0]
logger = configure_logger(script_name)

MANIFEST_PATH = str(snakemake.output.manifest)
OGT_PATH = str(snakemake.params.ogt_path)


def _file_info(path):
    info = {
        "path": path,
        "exists": os.path.exists(path),
    }
    if not info["exists"]:
        return info

    info["size_bytes"] = os.path.getsize(path)
    info["modified_utc"] = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).isoformat()

    with open(path, "rb") as handle:
        info["sha256"] = hashlib.sha256(handle.read()).hexdigest()

    return info


def main():
    logger.info("Writing run manifest...")

    upstream_inputs = {
        "validated_marker": str(snakemake.input.marker),
        "ogt_predictions": OGT_PATH,
    }

    outputs = {
        "core_summary": str(snakemake.input.core_summary),
        "target_summary": str(snakemake.input.target_summary),
        "ogt_temp_summary": str(snakemake.input.ogt_temp_summary),
        "test_logo_scatter": str(snakemake.input.test_logo_scatter),
        "ogt_temp_scatter": str(snakemake.input.ogt_temp_scatter),
    }

    manifest = {
        "workflow": "downstream_analysis",
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "inputs": {key: _file_info(path) for key, path in upstream_inputs.items()},
        "outputs": {key: _file_info(path) for key, path in outputs.items()},
    }

    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    logger.info("Manifest written to %s", MANIFEST_PATH)


if __name__ == "__main__":
    main()
