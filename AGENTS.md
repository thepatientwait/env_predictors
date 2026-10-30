# Agent instructions for env_predictors

Shared context for every coding-agent session in this repository. Read this file first; it is loaded automatically.

## Session protocol (mandatory)

Four living files in `docs/context/` carry state between sessions. They are versioned, so every session and every
machine sees the same context.

| file | holds | when you update it |
| --- | --- | --- |
| `docs/context/TODO.md` | single consolidated task list (priority, status, owner) | when you start, finish, add or drop a task |
| `docs/context/HISTORY.md` | dated log of what was done and why, newest first | after each commit or notable run/decision |
| `docs/context/ARCHITECTURE.md` | how the three workflows fit together, key files, data flow | when structure, paths or rules change |
| `docs/context/MEMORY.md` | gotchas, decisions, environment facts, things learned the hard way | when you learn something a future session would otherwise rediscover |

**At the start of a session:** read `docs/context/TODO.md`, the top of `HISTORY.md`, and `MEMORY.md`; read `ARCHITECTURE.md`
when touching workflow structure. Run `git status` and `git log --oneline -10` to see what changed since.
Seed the in-session todo list (todowrite) from `TODO.md`.

**During the session:** keep `TODO.md` the source of truth. The in-session todo list is a working copy; mirror status
changes back into `TODO.md` at natural checkpoints, not only at the end (sessions get cut off).

**Before finishing / before a commit that completes work:** update `TODO.md` and add a `HISTORY.md` entry, and put the
context-file edits in the same commit as the work (or a following `docs: context` commit). Do not leave them uncommitted.

Rules for the files: keep them short and current (prune done items from TODO into HISTORY; delete obsolete MEMORY entries),
use dates as `YYYY-MM-DD`, state facts verified in the repo or logs and mark guesses as such. Do not duplicate
`docs/analysis_steps.md` or the READMEs; link to them.

## Conventions

- Three Snakemake workflows run in order: `data_wrangling` -> `model_training` -> `downstream_analysis`. Run from inside
  the workflow directory. `test_subset` must be the same in all three (`--config test_subset=true`).
- Do NOT run snakemake (or `serpent`/`snk`) to launch real runs; the user starts and restarts workflow runs from their own shell. Only run it to test code: dry runs (`-n`), `--config test_subset=true` checks, or small smoke tests. Never launch a full or cluster-submitting run.
- Docs follow code: whenever you add or change a pipeline step, rule, config key, output or statistical method, update its analysis doc
  (`docs/analyses/<analysis>.md`, linked from `docs/analyses/overview.md`) or the relevant README in the SAME commit. New analyses get their
  own file under `docs/analyses/` and a line in the overview. Use the terms of `docs/terminology.md`; add new terms there.
- Only commit when asked; match the existing terse commit style; stage only intended files.
- The sandbox has no network and limited CPUs/RAM; submit heavy work with `mqsub` (see the global instructions).
- Notebooks, data and generated outputs are not versioned (`.gitignore`).
