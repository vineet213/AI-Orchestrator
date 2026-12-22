"""Wiring: preflight checks, repository setup and building the engine.

Sibling modules are imported inside functions so that `--help` stays fast.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from orchestrator.core.contracts import OrchestratorError

if TYPE_CHECKING:
    from orchestrator.core.contracts import UI, Coder, Config, Provider, Run


def is_interactive() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except ValueError:  # closed stream
        return False


def git(cwd: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("git")
    if exe is None:
        raise OrchestratorError("Git is not installed.", "install it from https://git-scm.com")
    try:
        return subprocess.run(
            [exe, "-c", "core.quotepath=false", *args],
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise OrchestratorError(f"git {args[0]} took too long.", "run it yourself to see why") from exc


def _git_ok(cwd: Path, *args: str) -> str:
    result = git(cwd, *args)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise OrchestratorError(
            f"git {args[0]} failed: {detail[-1] if detail else 'unknown error'}",
            f"run `git {' '.join(args)}` in {cwd} to see why",
        )
    return result.stdout


# ---------------------------------------------------------------- repository


def repo_state(start: Path) -> str:
    """'ready', 'no-git' or 'no-commits'."""
    if not start.is_dir():
        raise OrchestratorError(f"{start} is not a folder.", "check the path given to --repo")
    if git(start, "rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        return "no-git"
    return "ready" if git(start, "rev-parse", "--verify", "-q", "HEAD").returncode == 0 else "no-commits"


def files_to_commit(folder: Path, state: str) -> list[str]:
    """What a first commit would contain, honouring .gitignore, without touching the folder."""
    listing = ("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if state == "no-commits":
        root = Path(_git_ok(folder, "rev-parse", "--show-toplevel").strip())
        output = _git_ok(root, *listing)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            _git_ok(Path(scratch), "init", "-q")
            git_dir = str(Path(scratch) / ".git")
            output = _git_ok(folder, f"--git-dir={git_dir}", f"--work-tree={folder}", *listing)
    return sorted(p for p in output.split("\0") if p and not p.startswith(".orchestrator/"))


def setup_repo(folder: Path, state: str) -> None:
    """git init (if needed) plus a first commit. The caller must already have a yes."""
    if state == "no-git":
        _git_ok(folder, "init", "-q")
    root = Path(_git_ok(folder, "rev-parse", "--show-toplevel").strip())
    exclude = Path(_git_ok(root, "rev-parse", "--git-path", "info/exclude").strip())
    exclude = exclude if exclude.is_absolute() else root / exclude
    exclude.parent.mkdir(parents=True, exist_ok=True)
    text = exclude.read_text(encoding="utf-8", errors="replace") if exclude.exists() else ""
    if ".orchestrator/" not in text:
        exclude.write_text(text.rstrip("\n") + "\n.orchestrator/\n", encoding="utf-8")
    _git_ok(root, "add", "-A")
    _git_ok(root, "commit", "-q", "--allow-empty", "--no-verify", "-m", "Initial commit")


def check_can_set_up(folder: Path) -> None:
    resolved = folder.resolve()
    if resolved == Path.home().resolve() or resolved.parent == resolved:
        raise OrchestratorError(
            f"{resolved} is not a project folder.",
            "create a folder for your project, cd into it and run this again",
        )
    for key in ("user.name", "user.email"):
        if not git(folder, "config", key).stdout.strip():
            raise OrchestratorError(
                f"Git does not know who you are ({key} is not set).",
                f'git config --global {key} "..."',
            )


def find_repo(start: Path) -> Path:
    from orchestrator.workspace.git import find_repo as find

    return find(start)


# ---------------------------------------------------------------- preflight


def load_config(repo: Path, overrides: dict[str, Any] | None = None) -> Config:
    from orchestrator.config import load_config as load

    return load(repo, overrides or {})


def make_provider(role: Any, config: Config) -> Provider:
    from orchestrator.providers import create_provider

    return create_provider(role, config)


def make_coder(config: Config, repo: Path, provider: Provider) -> tuple[Coder, Coder | None]:
    from orchestrator.coders import create_coder

    return create_coder(config, repo, provider)


def make_workspace(repo: Path) -> Any:
    from orchestrator.workspace.git import GitWorkspace

    return GitWorkspace(repo)


def make_store(repo: Path) -> Any:
    from orchestrator.storage import JsonRunStore
    from orchestrator.workspace.git import check_state_dir

    check_state_dir(repo)
    return JsonRunStore(repo)


def run_lock(repo: Path) -> AbstractContextManager[None]:
    """Only one process at a time may change this working tree. Kept in its private git folder."""
    from orchestrator.storage import exclusive_lock

    return exclusive_lock(repo / _git_ok(repo, "rev-parse", "--git-path", "orchestrator.lock").strip())


def make_checker(repo: Path, config: Config) -> Any:
    from orchestrator.workspace.checks import Checker

    return Checker(repo, config.checks, config.check_timeout)


def make_planner(provider: Provider, config: Config) -> Any:
    from orchestrator.agents.planner import Planner

    return Planner(provider, config.max_steps)


def build_context(repo: Path) -> str:
    from orchestrator.workspace.context import build_context as build

    return build(repo)


def role_names(config: Config, plan_only: bool = False) -> list[str]:
    if plan_only:
        return ["planner"]
    return ["planner", "coder"] + (["reviewer"] if config.review else [])


def check_providers(config: Config, roles: list[str]) -> dict[str, Provider]:
    """One provider per role, created and checked once for each distinct provider and model."""
    seen: dict[tuple[str, str], Provider] = {}
    result = {}
    for name in roles:
        role = getattr(config, name)
        key = (role.provider, role.model)
        if key not in seen:
            provider = make_provider(role, config)
            provider.check()
            seen[key] = provider
        result[name] = seen[key]
    return result


@dataclass
class Prepared:
    repo: Path
    config: Config
    providers: dict[str, Provider]
    coder: Coder | None = None
    fallback: Coder | None = None


def preflight(
    repo: Path, config: Config, *, require_clean: bool = True, plan_only: bool = False
) -> Prepared:
    """Fail early, before any planning: git state, models, coder."""
    if require_clean:
        make_workspace(repo).ensure_ready()
    providers = check_providers(config, role_names(config, plan_only))
    prepared = Prepared(repo, config, providers)
    if not plan_only:
        prepared.coder, prepared.fallback = make_coder(config, repo, providers["coder"])
        prepared.coder.check()
    return prepared


def build_engine(prepared: Prepared, ui: UI) -> Any:
    from orchestrator.agents.reviewer import Reviewer
    from orchestrator.core.engine import Engine

    repo, config, providers = prepared.repo, prepared.config, prepared.providers
    checker = make_checker(repo, config)
    ui.checks = list(checker.commands)  # type: ignore[attr-defined]
    ui.review = config.review  # type: ignore[attr-defined]
    return Engine(
        config,
        make_workspace(repo),
        make_store(repo),
        make_planner(providers["planner"], config),
        prepared.coder,
        Reviewer(providers.get("reviewer", providers["planner"])),
        checker,
        ui,
        fallback_coder=prepared.fallback,
        context=build_context(repo),
    )


def diffstat(repo: Path, base: str, branch: str) -> str:
    result = git(repo, "diff", "--stat", base, branch, "--")
    return result.stdout if result.returncode == 0 else ""


def branch_exists(repo: Path, branch: str) -> bool:
    return git(repo, "rev-parse", "--verify", "-q", f"refs/heads/{branch}").returncode == 0


def unrecorded_commits(repo: Path, run: Run) -> list[str]:
    """Commits that only the run's branch holds and the run did not make, as "hash subject"."""
    result = git(
        repo, "log", "--format=%H %h %s", f"refs/heads/{run.branch}",
        "--not", run.base_commit, f"--exclude={run.branch}", "--branches", "--tags", "--remotes", "--",
    )  # fmt: skip
    if result.returncode != 0:
        return ["(could not compare the branch with its starting point)"]
    recorded = {step.commit for step in run.steps}
    lines = (line.split(" ", 1) for line in result.stdout.splitlines())
    return [text for full, text in lines if full not in recorded]
