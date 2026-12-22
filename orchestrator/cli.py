"""The command line. Thin: argument handling here, wiring in `app`, output in `ui`."""

from __future__ import annotations

import difflib
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
from typer.core import TyperGroup

from orchestrator import __version__
from orchestrator import app as wiring
from orchestrator.core.contracts import OrchestratorError, Run, RunStatus
from orchestrator.protect import is_secret
from orchestrator.ui import ConsoleUI

COMMANDS = ("run", "resume", "history", "show", "accept", "discard", "doctor", "init")
_VALUE_OPTIONS = {"-m", "--model", "--check", "--coder", "--max-attempts", "-C", "--repo", "--into"}
_ROOT_FLAGS = {"--version", "--help"}
RESUMABLE = (RunStatus.PLANNED, RunStatus.RUNNING, RunStatus.PAUSED, RunStatus.FAILED)
FINISHED = (RunStatus.ACCEPTED, RunStatus.DISCARDED)


def _split(args: list[str]) -> tuple[list[str], int | None]:
    """Args without --debug, and the index of the first word that is not an option."""
    end = args.index("--") if "--" in args else len(args)
    args = [a for i, a in enumerate(args) if a != "--debug" or i > end]
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return args, index
        if not arg.startswith("-") or arg == "-":
            return args, index
        index += 2 if arg in _VALUE_OPTIONS else 1
    return args, None


def rewrite_argv(args: list[str]) -> list[str]:
    """Turn `orchestrator [options] "task"` into `orchestrator run [options] "task"`."""
    debug = ["--debug"] if "--debug" in args else []
    args, index = _split(args)
    if index is not None and args[index] in COMMANDS:
        return debug + [args[index], *args[:index], *args[index + 1 :]]
    if index is None and _ROOT_FLAGS & set(args):
        return debug + args
    return debug + ["run", *args]


def suggest_command(args: list[str]) -> str | None:
    """The command a lone mistyped word probably meant."""
    args, index = _split(args)
    if index is None or index != len(args) - 1 or args[index] in COMMANDS or " " in args[index]:
        return None
    matches = difflib.get_close_matches(args[index].lower(), COMMANDS, n=1, cutoff=0.75)
    return matches[0] if matches else None


class _Group(TyperGroup):
    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        meant = suggest_command(args)
        if meant:
            ctx.fail(
                f"Did you mean `orchestrator {meant}`? "
                "To use that word as a task, run: orchestrator run <word>"
            )
        return super().parse_args(ctx, rewrite_argv(args))


app = typer.Typer(
    cls=_Group,
    add_completion=False,
    pretty_exceptions_enable=False,
    help='Plan, build, check and commit coding tasks.  Example: orchestrator "add a login page"',
)

Repo = Annotated[Path | None, typer.Option("--repo", "-C", help="Project folder (default: here).")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Don't ask; accept the plan.")]
Model = Annotated[str | None, typer.Option("--model", "-m", help="Model to use for every role.")]
Checks = Annotated[
    list[str] | None, typer.Option("--check", help="Test command to run after each step (repeatable).")
]
NoChecks = Annotated[bool, typer.Option("--no-checks", help="Run no test commands.")]
NoReview = Annotated[bool, typer.Option("--no-review", help="Skip the model review.")]
CoderName = Annotated[str | None, typer.Option("--coder", help="auto, opencode or builtin.")]
MaxAttempts = Annotated[int | None, typer.Option("--max-attempts", min=1, help="Tries per step.")]
Into = Annotated[
    str | None, typer.Option("--into", help="Branch to end up on, if the original was renamed or deleted.")
]
RunId = Annotated[str | None, typer.Argument(help="Run id or the start of one (default: latest).")]


def _version(value: bool) -> None:
    if value:
        typer.echo(f"orchestrator {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    ctx: typer.Context,
    debug: Annotated[bool, typer.Option("--debug", help="Show full error details.")] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    ctx.obj = {"debug": debug}


@contextmanager
def _guard(ctx: typer.Context, ui: ConsoleUI, interrupted: Any = None) -> Iterator[None]:
    """Turn expected problems into a short message instead of a traceback."""
    debug = bool(ctx.obj and ctx.obj.get("debug"))
    try:
        yield
    except (typer.Exit, typer.Abort):
        raise
    except KeyboardInterrupt:
        ui.close()
        ui.say()
        ui.say(interrupted() if interrupted else "Stopped.", "yellow")
        raise typer.Exit(130) from None
    except EOFError:
        ui.close()
        ui.say("\nNo input, so nothing more was done.", "yellow")
        raise typer.Exit(1) from None
    except OrchestratorError as error:
        ui.error(error)
        if debug:
            raise
        raise typer.Exit(1) from None
    except Exception as error:
        ui.close()
        if debug:
            raise
        ui.error(
            OrchestratorError(
                f"Something unexpected went wrong: {type(error).__name__}: {error}",
                "run the same command again with --debug to see the details",
            )
        )
        raise typer.Exit(1) from None
    finally:
        ui.close()


def _make_ui(yes: bool = False) -> ConsoleUI:
    return ConsoleUI(yes=yes, interactive=wiring.is_interactive())


def _overrides(
    model: str | None,
    coder: str | None,
    checks: list[str] | None,
    no_checks: bool,
    no_review: bool,
    max_attempts: int | None,
) -> dict[str, Any]:
    if no_checks and checks:
        raise OrchestratorError("--check and --no-checks contradict each other.", "use only one of them")
    values: dict[str, Any] = {"model": model, "coder": coder, "max_attempts": max_attempts}
    values["checks"] = [] if no_checks else (checks or None)
    values["review"] = False if no_review else None
    return {key: value for key, value in values.items() if value is not None}


def _ensure_repo(start: Path, ui: ConsoleUI) -> Path:
    """Find the repository, offering to set one up. --yes never counts as consent for this."""
    state = wiring.repo_state(start)
    if state == "ready":
        return wiring.find_repo(start)
    problem = "This folder is not a git repository." if state == "no-git" else "This repository has no commits yet."
    manual = 'git init && git add -A && git commit -m "Initial commit"'
    if not ui.interactive:
        raise OrchestratorError(problem, manual)
    wiring.check_can_set_up(start)
    files = wiring.files_to_commit(start, state)
    ui.say(problem, "yellow")
    ui.say("Git is needed so that every change can be checked and undone.")
    ui.say(f"The first commit would contain {len(files)} file(s):" if files else "The folder is empty.")
    for name in files[:20]:
        ui.say(f"  {name}")
    if len(files) > 20:
        ui.say(f"  ... and {len(files) - 20} more")
    secrets = [name for name in files if is_secret(name)]
    if secrets:
        ui.say("WARNING: these look like they contain passwords or keys:", "bold red")
        for name in secrets[:20]:
            ui.say(f"  {name}", "red")
        ui.say("Add them to .gitignore first unless you are sure.", "red")
    if any(p in ("node_modules", ".venv", "venv") for name in files for p in name.split("/")[:-1]):
        ui.say("WARNING: installed packages are included. Add them to .gitignore first.", "yellow")
    action = "Run `git init` and make this commit?" if state == "no-git" else "Make this commit?"
    if not ui.confirm(action):
        raise OrchestratorError("Nothing was changed.", f"set it up yourself: {manual}")
    wiring.setup_repo(start, state)
    ui.mark(True, "Repository is ready")
    return wiring.find_repo(start)


def _list(ui: ConsoleUI, items: list[str]) -> None:
    for item in items[:20]:
        ui.say(f"  {item}")
    if len(items) > 20:
        ui.say(f"  ... and {len(items) - 20} more")


def _finish(ui: ConsoleUI, repo: Path, run: Run) -> None:
    ui.close()
    if run.status == RunStatus.DISCARDED:  # the plan was not approved
        ui.say("Cancelled. Nothing was changed.")
        return
    if run.status == RunStatus.PAUSED and not ui.stopped:  # the engine absorbs Ctrl-C
        ui.say()
        ui.say("Paused. Continue with: orchestrator resume", "yellow")
        raise typer.Exit(130)
    ui.summary(run, wiring.diffstat(repo, run.base_commit, run.branch))
    leftovers = wiring.make_workspace(repo).changed_files()
    if leftovers and run.status == RunStatus.COMPLETED:
        ui.say("\nNot committed (not made by the coder, or looks like a secret):", "yellow")
        _list(ui, leftovers)
    if run.status != RunStatus.COMPLETED:
        raise typer.Exit(1)


def _paused_message(state: dict[str, Any]) -> str:
    """Only promise `resume` when there really is a saved run to resume."""
    repo = state.get("repo")
    if repo is not None:
        try:
            for run in wiring.make_store(repo).list():
                if run.status in RESUMABLE and run.id not in state.get("earlier", ()):
                    return "Paused. Continue with: orchestrator resume"
        except Exception:  # noqa: BLE001 - unreadable state: still point at resume
            return "Paused. Continue with: orchestrator resume"
    return "Stopped before anything was changed."


@app.command("run")
def run_command(
    ctx: typer.Context,
    task: Annotated[list[str] | None, typer.Argument(help="What to build.")] = None,
    yes: Yes = False,
    model: Model = None,
    check: Checks = None,
    no_checks: NoChecks = False,
    no_review: NoReview = False,
    coder: CoderName = None,
    max_attempts: MaxAttempts = None,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Show the plan and stop.")] = False,
    repo: Repo = None,
) -> None:
    """Plan and build a task (the default command)."""
    ui = _make_ui(yes)
    state: dict[str, Any] = {}
    with _guard(ctx, ui, lambda: _paused_message(state)):
        overrides = _overrides(model, coder, check, no_checks, no_review, max_attempts)
        if not (ui.interactive or yes or plan_only):
            raise OrchestratorError(
                "There is no terminal to ask you to approve the plan.",
                "add --yes to approve it automatically",
            )
        text = " ".join(task or []).strip()
        if not text and ui.interactive:
            text = ui.ask("What should I build?")
        if not text:
            raise OrchestratorError("No task given.", 'orchestrator "add a login page"')
        root = _ensure_repo((repo or Path.cwd()).resolve(), ui)
        config = wiring.load_config(root, overrides)
        branch = wiring.git(root, "branch", "--show-current").stdout.strip()
        if branch.startswith("orchestrator/") and not plan_only:
            raise OrchestratorError(
                f"You are on {branch}, which belongs to an earlier run.",
                "run `orchestrator accept` or `orchestrator discard`, or `git switch` to your own branch",
            )
        if not plan_only:
            ctx.with_resource(wiring.run_lock(root))
        ui.activity("Checking git and models")
        prepared = wiring.preflight(root, config, require_clean=not plan_only, plan_only=plan_only)
        ui.close()
        if plan_only:
            planner = wiring.make_planner(prepared.providers["planner"], config)
            ui.event("planning")
            steps = planner.plan(text, wiring.build_context(root))
            ui.close()
            ui.say("Plan", "bold")
            ui.show_steps(steps)
            ui.say("\nNothing was changed. Run without --plan-only to build it.")
            return
        state["earlier"] = {r.id for r in wiring.make_store(root).list()}
        state["repo"] = root
        engine = wiring.build_engine(prepared, ui)
        _finish(ui, root, engine.start(text, overrides))


@app.command()
def resume(
    ctx: typer.Context,
    run_id: RunId = None,
    yes: Yes = False,
    model: Model = None,
    check: Checks = None,
    no_checks: NoChecks = False,
    no_review: NoReview = False,
    coder: CoderName = None,
    max_attempts: MaxAttempts = None,
    repo: Repo = None,
) -> None:
    """Continue a paused or failed run."""
    ui = _make_ui(yes)
    with _guard(ctx, ui, lambda: "Paused. Continue with: orchestrator resume"):
        overrides = _overrides(model, coder, check, no_checks, no_review, max_attempts)
        if not (ui.interactive or yes):
            raise OrchestratorError("There is no terminal to ask you questions.", "add --yes")
        root, store = _open(repo)
        ctx.with_resource(wiring.run_lock(root))
        run = _pick(store, run_id, RESUMABLE, "resume")
        if run.status not in RESUMABLE:
            raise OrchestratorError(
                f"Run {run.id} is {run.status.value}, so there is nothing to resume.",
                "orchestrator history",
            )
        run.options = {**run.options, **overrides}
        saved = {key: value for key, value in run.options.items() if not key.startswith("_")}
        config = wiring.load_config(root, saved)
        ui.say(f"Resuming: {run.task}", "bold")
        ui.activity("Checking models")
        prepared = wiring.preflight(root, config, require_clean=False)
        ui.close()
        engine = wiring.build_engine(prepared, ui)
        _finish(ui, root, engine.resume(run))


def _pick(store: Any, run_id: str | None, wanted: tuple[RunStatus, ...], verb: str) -> Run:
    """The named run, or the newest one in a suitable state."""
    if run_id:
        return store.load(run_id)
    for run in store.list():
        if run.status in wanted:
            return run
    raise OrchestratorError(f"There is no run to {verb}.", "orchestrator history")


def _open(repo: Path | None) -> tuple[Path, Any]:
    root = wiring.find_repo((repo or Path.cwd()).resolve())
    return root, wiring.make_store(root)


def _target(root: Path, run: Run, into: str | None, command: str) -> str:
    """The branch to end up on: where the run started, unless the user names another."""
    branch = into or run.base_branch
    if branch.startswith("orchestrator/"):
        raise OrchestratorError(f"{branch} belongs to a run.", "give --into one of your own branches")
    if not wiring.branch_exists(root, branch):
        started = "" if into else " This run started from it, so it was probably renamed or deleted."
        raise OrchestratorError(
            f"The branch {branch} does not exist.{started}",
            f"orchestrator {command} {run.id} --into BRANCH   (see `git branch` for the names)",
        )
    return branch


def _set_aside(workspace: Any, run: Run) -> str:
    """Stash everything uncommitted on the run's branch. Returns the stash, or "" if it was clean."""
    if workspace.is_clean():
        return ""
    saved = workspace.stash_changes(f"orchestrator: uncommitted changes on {run.branch}")
    workspace.reset_changes()
    return saved


@app.command()
def history(ctx: typer.Context, repo: Repo = None) -> None:
    """List past runs."""
    ui = _make_ui()
    with _guard(ctx, ui):
        runs = _open(repo)[1].list()
        if runs:
            ui.history(runs)
        else:
            ui.say('No runs yet. Start one with: orchestrator "what to build"')


@app.command()
def show(ctx: typer.Context, run_id: RunId = None, repo: Repo = None) -> None:
    """Show the steps, attempts and problems of a run."""
    ui = _make_ui()
    with _guard(ctx, ui):
        store = _open(repo)[1]
        ui.show_run(_pick(store, run_id, tuple(RunStatus), "show"))


@app.command()
def accept(
    ctx: typer.Context,
    run_id: RunId = None,
    yes: Yes = False,
    force: Annotated[bool, typer.Option("--force", help="Merge an unfinished run.")] = False,
    into: Into = None,
    repo: Repo = None,
) -> None:
    """Merge a finished run into your branch."""
    ui = _make_ui(yes)
    with _guard(ctx, ui):
        root, store = _open(repo)
        ctx.with_resource(wiring.run_lock(root))
        wanted = (RunStatus.COMPLETED,) + (RESUMABLE if force else ())
        if not run_id and not any(r.status in wanted for r in store.list()):
            raise OrchestratorError(
                "There is no finished run to accept.",
                "see `orchestrator history`; to merge an unfinished run add --force",
            )
        run = _pick(store, run_id, wanted, "accept")
        if run.status in FINISHED:
            raise OrchestratorError(f"Run {run.id} was already {run.status.value}.", "orchestrator history")
        if run.status != RunStatus.COMPLETED and not force:
            raise OrchestratorError(
                f"Run {run.id} is not finished ({run.status.value}).",
                "orchestrator resume, or accept it anyway with --force",
            )
        workspace = wiring.make_workspace(root)
        target = _target(root, run, into, "accept")
        if not wiring.branch_exists(root, run.branch):
            raise OrchestratorError(f"The run's branch {run.branch} no longer exists.", "start a new run")
        on_branch = workspace.current_branch() == run.branch
        workspace.ensure_ready(allow_changes=on_branch)
        saved = _set_aside(workspace, run) if on_branch else ""
        try:
            workspace.merge_into(target, run.branch)
        finally:
            if saved and workspace.restore_stash(saved):
                ui.say("Your uncommitted changes were left as they were.")
            elif saved:
                ui.say("Your uncommitted changes no longer fit, so they were kept in a git stash.", "yellow")
                ui.say(f"Get them back with: git stash apply {saved}", "yellow")
        run.base_branch = target
        run.status = RunStatus.ACCEPTED
        store.save(run)
        ui.mark(True, f"Merged into {run.base_branch}: {run.task}")
        if yes or (ui.interactive and ui.confirm(f"Delete the branch {run.branch}?", default=True)):
            workspace.delete_branch(run.branch)
            ui.say("Branch deleted.")


@app.command()
def discard(
    ctx: typer.Context,
    run_id: RunId = None,
    yes: Yes = False,
    force: Annotated[
        bool, typer.Option("--force", help="With --yes: also drop commits you made on the run's branch.")
    ] = False,
    into: Into = None,
    repo: Repo = None,
) -> None:
    """Throw away a run and its branch."""
    ui = _make_ui(yes)
    with _guard(ctx, ui):
        root, store = _open(repo)
        ctx.with_resource(wiring.run_lock(root))
        run = _pick(store, run_id, (RunStatus.COMPLETED, *RESUMABLE), "discard")
        if run.status in FINISHED:
            raise OrchestratorError(f"Run {run.id} was already {run.status.value}.", "orchestrator history")
        workspace = wiring.make_workspace(root)
        on_branch = workspace.current_branch() == run.branch
        target = _target(root, run, into, "discard") if on_branch or into else ""
        leftovers = workspace.changed_files() if on_branch else []
        has_branch = wiring.branch_exists(root, run.branch)
        extra = wiring.unrecorded_commits(root, run) if has_branch else []
        if extra:
            ui.say(f"These commits on {run.branch} are not from the run and exist nowhere else:", "yellow")
            _list(ui, extra)
            if yes and not force:
                raise OrchestratorError(
                    "Discarding would lose those commits, so nothing was changed.",
                    f"keep them with `git branch my-work {run.branch}`, or add --force to drop them",
                )
        if not yes:
            if not ui.interactive:
                raise OrchestratorError("Discarding needs a confirmation.", "add --yes")
            if leftovers:
                ui.say("These uncommitted changes will be moved to a git stash:", "yellow")
                _list(ui, leftovers)
            also = f", losing the {len(extra)} commit(s) listed above" if extra else ""
            if not ui.confirm(f"Discard '{run.task}' and delete {run.branch}{also}?"):
                ui.say("Kept. Nothing was changed.")
                return
        if on_branch:
            saved = _set_aside(workspace, run)
            if saved:
                ui.say(f"Uncommitted changes were set aside. Get them back with: git stash apply {saved}")
            workspace.checkout(target)
        if has_branch:
            workspace.delete_branch(run.branch)
        run.status = RunStatus.DISCARDED
        store.save(run)
        ui.mark(True, f"Discarded. You are on {workspace.current_branch()}.")


@app.command()
def doctor(ctx: typer.Context, repo: Repo = None, model: Model = None) -> None:
    """Check that everything needed is installed and running."""
    ui = _make_ui()
    with _guard(ctx, ui):
        if not _doctor(ui, (repo or Path.cwd()).resolve(), {"model": model} if model else {}):
            ui.say("\nFix the items marked above, then run `orchestrator doctor` again.", "red")
            raise typer.Exit(1)
        ui.say("\nEverything required is ready.", "green")


def _doctor(ui: ConsoleUI, start: Path, overrides: dict[str, Any]) -> bool:
    healthy = True

    def attempt(label: str, action: Any) -> Any:
        nonlocal healthy
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - doctor reports every problem
            healthy = False
            message = getattr(error, "message", None) or f"{type(error).__name__}: {error}"
            ui.mark(False, f"{label}: {message}")
            if getattr(error, "hint", ""):
                ui.say(f"     Try: {error.hint}")
            return None

    if shutil.which("git") is None:
        ui.mark(False, "git is not installed")
        ui.say("     Try: install it from https://git-scm.com")
        return False
    ui.mark(True, "git is installed")

    state = attempt("Project", lambda: wiring.repo_state(start))
    root = start
    if state == "ready":
        root = attempt("Project", lambda: wiring.find_repo(start)) or start
        attempt(
            "Repository",
            lambda: (wiring.make_workspace(root).ensure_ready(), ui.mark(True, f"Repository: {root}")),
        )
    elif state:
        healthy = False
        ui.mark(False, "Not a git repository" if state == "no-git" else "Repository has no commits")
        ui.say('     Try: run `orchestrator "your task"` here and it will offer to set it up')

    config = attempt("Settings", lambda: wiring.load_config(root, overrides))
    if config is None:
        return False

    groups: dict[tuple[str, str], list[str]] = {}  # roles sharing a model are reported once
    for role in wiring.role_names(config):
        settings = getattr(config, role)
        groups.setdefault((settings.provider, settings.model), []).append(role)
    for roles in groups.values():
        label = f"Model for {', '.join(roles)}"
        providers = attempt(label, lambda roles=roles: wiring.check_providers(config, roles))
        if providers:
            provider = providers[roles[0]]
            url = config.providers[getattr(config, roles[0]).provider].base_url
            ui.mark(True, f"{label}: {provider.model} ({provider.name} at {url})")

    if shutil.which("opencode"):
        ui.mark(True, "opencode is installed (optional)")
    elif config.coder_backend == "opencode":
        healthy = False
        ui.mark(False, "opencode is not installed, but the settings ask for it")
        ui.say("     Try: install it from https://opencode.ai or use --coder builtin")
    else:
        ui.say("  - opencode not installed (optional); the built-in coder will be used")

    checker = attempt("Checks", lambda: wiring.make_checker(root, config))
    if checker is not None:
        if checker.commands:
            ui.mark(True, f"Checks: {', '.join(checker.commands)}")
        else:
            ui.say('  - No test commands found (optional); add one with --check "..."')
    return healthy


@app.command()
def init(ctx: typer.Context, repo: Repo = None) -> None:
    """Create a settings file (.orchestrator.yaml). Optional."""
    ui = _make_ui()
    with _guard(ctx, ui):
        root = wiring.find_repo((repo or Path.cwd()).resolve())
        path = root / ".orchestrator.yaml"
        if path.exists():
            raise OrchestratorError(f"{path} already exists.", "edit that file instead")
        from orchestrator.config import write_default_config

        write_default_config(path)
        ui.mark(True, f"Wrote {path}")
        commit = f'git add {path.name} && git commit -m "Add orchestrator settings"'
        if ui.interactive and ui.confirm("Commit it now? (runs need a clean repository)", default=True):
            # --only keeps anything the user had already staged out of this commit
            added = wiring.git(root, "add", "--", path.name)
            done = added.returncode == 0 and wiring.git(
                root, "commit", "-q", "-m", "Add orchestrator settings", "--only", "--", path.name
            ).returncode == 0
            if done:
                ui.mark(True, "Committed")
                return
        ui.say(f"Commit it before your next run: {commit}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="replace")  # legacy Windows code pages must never crash us
    app(prog_name="orchestrator")
