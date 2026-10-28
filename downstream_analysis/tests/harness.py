"""Run a snakemake `script:` file outside snakemake with a hand-made `snakemake` object (used by the niche smoke tests).

    from harness import run_script
    run_script("niche_samples.py", input={...}, output={...}, params={...}, wildcards={...})
"""
import os
import runpy
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")


class Named:
    """Mimics snakemake's Namedlist: index by name or position, iterate over the values."""

    def __init__(self, items=None):
        self._d = dict(items or {})

    def __getitem__(self, k):
        return self._d[k] if isinstance(k, str) else list(self._d.values())[k]

    def __iter__(self):
        return iter(self._d.values())

    def __len__(self):
        return len(self._d)

    def get(self, k, default=None):
        return self._d.get(k, default)

    def keys(self):
        return self._d.keys()

    def items(self):
        return self._d.items()

    def __getattr__(self, k):
        try:
            return self._d[k]
        except KeyError as e:
            raise AttributeError(k) from e


def run_script(name, input=None, output=None, params=None, wildcards=None, threads=1, resources=None):
    sm = type("SnakemakeStub", (), {})()
    sm.input, sm.output = Named(input), Named(output)
    sm.params, sm.wildcards = Named(params), Named(wildcards)
    sm.threads, sm.resources, sm.rule = threads, Named(resources), name
    sys.path.insert(0, SCRIPTS)
    sys.modules["__main__"].snakemake = sm
    try:
        return runpy.run_path(os.path.join(SCRIPTS, name), init_globals={"snakemake": sm}, run_name="__script__")
    finally:
        sys.path.remove(SCRIPTS)
