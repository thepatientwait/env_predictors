import fnmatch
from pathlib import Path


def resolve_local_path(raw_path, local_root):
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (Path(local_root) / path).resolve()


def resolve_env_path(raw_path, env_root):
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (Path(env_root) / path).resolve()


def with_feature_root(path_pattern, feature_root):
    return path_pattern.replace("{feature_root}", Path(feature_root).as_posix())


# Retry resources grow with every attempt (memory doubles, runtime and threads scale with the attempt number); the last
# attempt is NOT a reduced "graceful" one. `total_attempts` is kept for the call signature only.
def get_mem_mb(base_mem_mb, total_attempts=None):
    def _get_mem_mb(wildcards, attempt):
        return base_mem_mb * (2 ** (attempt - 1))

    return _get_mem_mb


def get_runtime(base_runtime, total_attempts=None):
    def _get_runtime(wildcards, attempt):
        time = int("".join([char for char in base_runtime if char.isdigit()]))
        unit = "".join([char for char in base_runtime if not char.isdigit()])
        return f"{int(time * attempt)}{unit}"

    return _get_runtime


def get_threads(base_threads, total_attempts=None):
    def _get_threads(wildcards, attempt):
        return base_threads * attempt

    return _get_threads


def iter_string_values(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from iter_string_values(value)
    elif isinstance(node, list):
        for value in node:
            yield from iter_string_values(value)


def get_static_dir_for_pattern(path_pattern):
    is_dir_hint = path_pattern.endswith("/")
    path = Path(path_pattern)
    directory = path if is_dir_hint else path.parent

    while directory != directory.parent and any(
        ("{" in part or "}" in part or "*" in part) for part in directory.parts
    ):
        directory = directory.parent

    return directory


def _is_within_roots(path_obj, local_root, env_root=None):
    roots = [Path(local_root).resolve()]
    if env_root is not None:
        roots.append(Path(env_root).resolve())

    path_str = str(Path(path_obj).resolve())
    return any(path_str.startswith(str(root)) for root in roots)


def create_housekeeping_dirs(
    path_nodes,
    resolver,
    local_root,
    env_root=None,
    dir_nodes=None,
    extra_dirs=None,
    substitutions=None,
):
    substitutions = substitutions or {}
    dir_nodes = dir_nodes or []
    extra_dirs = extra_dirs or []

    dirs = set()

    for raw_dir in dir_nodes:
        resolved_dir = resolver(raw_dir)
        if _is_within_roots(resolved_dir, local_root, env_root):
            dirs.add(resolved_dir)

    for raw_path in iter_string_values(path_nodes):
        if raw_path.startswith("http://") or raw_path.startswith("https://"):
            continue

        rendered_path = raw_path
        for key, value in substitutions.items():
            rendered_path = rendered_path.replace("{" + key + "}", Path(value).as_posix())

        resolved_path = resolver(rendered_path)
        candidate_dir = get_static_dir_for_pattern(resolved_path.as_posix())

        if _is_within_roots(candidate_dir, local_root, env_root):
            dirs.add(candidate_dir)

    for extra_dir in extra_dirs:
        path_obj = Path(extra_dir)
        if _is_within_roots(path_obj, local_root, env_root):
            dirs.add(path_obj)

    for dir_path in sorted(dirs):
        dir_path.mkdir(parents=True, exist_ok=True)

    return dirs


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def get_test_subset(config):
    """The shared test-subset definition if it is switched on, else None.

    Switched on by `--config test_subset=true` or `shared.test_subset.enabled: true` (paths.shared.yaml).
    """
    sub = config.get("shared", {}).get("test_subset", {}) or {}
    enabled = _as_bool(config["test_subset"]) if "test_subset" in config else _as_bool(sub.get("enabled", False))
    return sub if enabled else None


# Sample-wise tables that older runs left on disk but that are no longer built (see data_wrangling/config.yaml, constants): presence_absence only
# wrote richness / total abundance, and a weighted median is just the weighted mean. A stale file must not be discovered and trained on just
# because it is still in the directory.
RETIRED_SUB_TYPES = (
    "presence_absence~*",
    "median~abundance",
    "median~sqrt_abundance",
)


def discover_feature_sets(features_root, selection="all", exclude=RETIRED_SUB_TYPES):
    """Return a deterministic, sorted list of (feature_type, sub_type) tuples.

    selection:
      "all"            every <features_root>/<feature_type>/<sub_type>.csv except the `exclude` patterns (fnmatch on the sub-type)
      {type: sub|[..]} only the listed sub-types of the listed feature types
    Missing files raise, so a typo in the config fails at parse time.
    """
    features_root = Path(features_root)
    found = sorted(
        (path.parent.name, path.stem)
        for path in features_root.glob("*/*.csv")
        if not any(fnmatch.fnmatchcase(path.stem, pattern) for pattern in exclude)
    )
    if selection in (None, "all"):
        return found

    wanted = []
    for feature_type, subs in selection.items():
        for sub_type in [subs] if isinstance(subs, str) else list(subs):
            wanted.append((feature_type, sub_type))
    missing = [w for w in wanted if w not in set(found)]
    if missing:
        raise ValueError(f"feature_sets not found under {features_root}: {missing}")
    return sorted(wanted)


def pixi_env(workflow_dir, name, envs_dir=None, check=True):
    """Absolute path of pixi environment `name` for use in a rule's `conda:` directive.

    Snakemake treats a directory path as an existing conda prefix and activates it
    without creating or modifying it. If the directory does not exist it silently falls
    back to treating the path as an environment *name*, which fails later with a cryptic
    "Environment names cannot contain path separators"; so with `check=True` a missing
    environment raises immediately with instructions.

    `envs_dir` overrides the default `<workflow_dir>/.pixi/envs` (e.g. when pixi's
    `detached-environments` is set).
    """
    base = Path(envs_dir) if envs_dir else Path(workflow_dir) / ".pixi" / "envs"
    path = (base / name).resolve()
    if check and not (path / "conda-meta").is_dir():
        raise FileNotFoundError(
            f"pixi environment '{name}' not found at {path}.\n"
            f"Run `pixi install --all` in {workflow_dir} first (needs network). If pixi keeps its "
            f"environments elsewhere, pass --config pixi_envs_dir=/path/to/envs. "
            f"Dry runs (-n) skip this check."
        )
    return path.as_posix()


def table_columns(path):
    """Number of columns of a CSV file (its header line); 0 when the file does not exist yet."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.readline().count(",") + 1
    except OSError:
        return 0


def training_resources(rule, feature_type, model, cfg, attempt=1, feature_table=None):
    """``(mem_mb, minutes)`` of one model-training job from what earlier jobs of the same rule and feature type needed.

    ``cfg`` is ``rule_resources.job_resources`` of model_training/config.yaml. ``cfg[rule]["by_feature_type"][feature_type]`` is ``{mem_gb, minutes}``,
    the measured peak memory / wall time of the successful jobs, either directly or per model (``{rf: {...}, ridge: {...}}``; a model without a
    measurement takes the largest measured one of that feature type; an unknown feature type takes ``default``). An entry that also has ``columns``
    (the width it was measured on) is extrapolated with ``cfg[rule]["extrapolate"]`` (``base_mb + mb x columns``, ``base_minutes + minutes x columns``)
    when ``feature_table`` has more than ``over`` times those columns. ``cfg["margin"]`` is applied to everything; memory doubles with every retry,
    the runtime grows with the attempt number, never above ``max_minutes`` for the last attempt.
    """
    spec = cfg[rule]
    by_type = spec["by_feature_type"]
    entry = by_type.get(feature_type, by_type["default"])
    if "mem_gb" not in entry:                                       # one entry per model
        entry = entry[model] if model in entry else max(entry.values(), key=lambda e: (e["minutes"], e["mem_gb"]))
    mem_mb, minutes = entry["mem_gb"] * 1024, entry["minutes"]
    extrapolate = spec.get("extrapolate")
    if extrapolate and entry.get("columns") and feature_table is not None:
        columns = table_columns(feature_table) - 1
        if columns > extrapolate["over"] * entry["columns"]:
            mem_mb = max(mem_mb, extrapolate["base_mb"] + columns * extrapolate["mb"])
            minutes = max(minutes, extrapolate["base_minutes"] + columns * extrapolate["minutes"])
    mem_mb = int(max(mem_mb * cfg["margin"], cfg["min_mb"])) * 2 ** (attempt - 1)
    minutes = int(min(max(minutes * cfg["margin"], cfg["min_minutes"]), cfg["max_minutes"] / attempt)) * attempt
    return mem_mb, minutes
