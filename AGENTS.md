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
`docs/analyses/*.md` or the READMEs; link to them.

## Check the latest logs first (mandatory)

The context files go stale while the user runs workflows between sessions. Before you report status, plan work, or tell the user
what to run, read the newest logs; treat `MEMORY.md` / `TODO.md` status lines as claims to verify, not facts.

1. Snakemake: for each workflow, `ls -t <workflow>/.snakemake/log | head -3`, then `grep -E "steps \(|Error in rule" <log> | tail`
   and `tail -15 <log>` (finished? failed rule? how many steps done?). Do not `find`/`grep -r` over `data/`, `outputs/` or `results/` (they are huge and time out).
2. Rule logs: `<workflow>/logs/<rule>/*.log` (tracebacks; retries append). Cluster output: `ls ~/qsub_logs | tail`, then `~/qsub_logs/<date>/<workflow>.<rule>.*/*.ER`.
3. Species batches: `logs/dispatch/*.json` and `outputs/features/species_v2/` timestamps.
4. `qstat -u $USER` for jobs still running.
5. Compare with `docs/context/MEMORY.md` ('Run status') and fix whatever is outdated, with the date and the log you read, in the same session.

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
