# Design

Goal: `orchestrator "add a login page"` in any git repo, using a local model, with every change checked, committed and undoable. A first-time user must succeed without editing a config file.

## Flow
```
preflight -> plan -> user approves/edits -> new branch
  for each step:
     coder edits files -> did anything change? -> run checks -> reviewer reads diff
        ok      -> commit, next step
        not ok  -> retry with feedback (up to max_attempts), then ask the user: retry / skip / stop
-> summary: accept (merge) or discard
```

## Rules that must never be broken
1. Never lose user work. Refuse to start with uncommitted changes. Never touch the base branch until `accept`.
2. Never report success that did not happen. A run is `completed` only if every step passed or was explicitly skipped; skips are shown.
3. Real checks outrank the model. A failing check fails the step whatever the reviewer says. A reviewer objection with passing checks triggers retries, but when attempts run out the step passes *with the concern recorded and displayed*.
4. An unreadable review is "no opinion" (`Review.approved is None`), shown as such. It is never silently an approval.
5. Checks already failing before the run (baseline) do not block steps, but are reported.
6. No hang: every subprocess and HTTP call has a timeout; killing a subprocess kills its children. Ctrl-C pauses; `resume` continues.
7. Works on Windows: no shell-only tricks, UTF-8 everywhere with errors="replace", resolve executables with shutil.which, long prompts go through stdin, never argv.
8. Errors shown to users are `OrchestratorError` with a plain `message` and an actionable `hint`. No tracebacks.
9. The coder may only change files inside the repo, never `.git`, `.orchestrator`, our own settings, secret-looking files or existing ignored files (`protect.py`, `workspace/files.py`).
10. Nothing from the repo is executed before the user approves the plan. A repo's settings file cannot choose providers or allow shell access.
11. One active run per worktree, held by an OS lock. The run branch is checked before every attempt, commit and reset.

## Modules and owners (import only from `core.contracts` across modules, plus the constructors listed)
| Module | Provides |
| --- | --- |
| `core/contracts.py` | all shared types (already written; do not change) |
| `core/engine.py` | `Engine(config, workspace, store, planner, coder, reviewer, checker, ui)`; `.start(task)->Run`, `.resume(run)->Run` |
| `agents/planner.py` | `Planner(provider)`; `.plan(task, context)->list[Step]` |
| `agents/reviewer.py` | `Reviewer(provider)`; `.review(run, step, diff, checks)->Review` |
| `providers/` | `create_provider(role_cfg, config)->Provider`; Ollama and OpenAI-compatible over httpx |
| `coders/` | `create_coder(config, repo, provider)->(Coder, fallback or None)`; `OpenCodeCoder`, `BuiltinCoder` |
| `config.py` | `load_config(repo, overrides)->Config`, `write_default_config(path)` |
| `workspace/git.py` | `GitWorkspace(repo)` implementing `Workspace` |
| `workspace/checks.py` | `Checker(repo, commands, timeout)` implementing `CheckRunner`; auto-detects test commands |
| `workspace/context.py` | `build_context(repo)->str`, short repo map for the planner |
| `storage.py` | `JsonRunStore(repo)` implementing `RunStore`; `.orchestrator/runs/<id>.json` |
| `process.py` | `run_process(argv or shell string, cwd, timeout, stdin, env)->ProcResult`; kills the whole tree |
| `cli.py`, `ui.py` | Typer app and Rich UI |

## Commands
`orchestrator "task"` (same as `run`), `run`, `resume [id]`, `history`, `show [id]`, `accept [id]`, `discard [id]`, `doctor`, `init`. With no arguments it asks for the task. Flags on run: `--yes`, `--model`, `--check` (repeatable), `--coder`, `--max-attempts`, `--plan-only`.

## Coders
- `opencode`: `opencode run --format json -m <provider>/<model>`, prompt on stdin, provider injected with `OPENCODE_CONFIG_CONTENT` so no OpenCode setup is needed. Shell, web and external directories denied by default; the orchestrator runs checks itself. Verified facts: a wrong model exits 1; an unreachable model server makes OpenCode hang, so preflight and timeouts matter.
- `builtin`: needs only a model. It asks for whole-file blocks and search/replace blocks in a strict text format and applies them atomically. Small models often fail at OpenCode tool calling, so this is the reliable choice for them.
- `auto` (default): `opencode` if installed, otherwise `builtin`. If an OpenCode attempt changes nothing, the engine's next attempt uses the builtin coder.
