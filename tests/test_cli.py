import contextlib
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from orchestrator import app as wiring
from orchestrator import cli
from orchestrator.core.contracts import (
    OrchestratorError,
    Run,
    RunStatus,
    Step,
    StepStatus,
)

runner = CliRunner()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ["run"]),
        (["add a login page"], ["run", "add a login page"]),
        (["add", "a", "page"], ["run", "add", "a", "page"]),
        (["--yes", "-m", "history", "do it"], ["run", "--yes", "-m", "history", "do it"]),
        (["--model=x", "do it"], ["run", "--model=x", "do it"]),
        (["-C", "dir", "doctor"], ["doctor", "-C", "dir"]),
        (["accept", "abc", "--force"], ["accept", "abc", "--force"]),
        (["do it", "--debug"], ["--debug", "run", "do it"]),
        (["--yes"], ["run", "--yes"]),
        (["--help"], ["--help"]),
        (["--version"], ["--version"]),
        (["run", "--help"], ["run", "--help"]),
        (["--", "-fix the dash"], ["run", "--", "-fix the dash"]),
    ],
)
def test_rewrite_argv(argv, expected):
    assert cli.rewrite_argv(argv) == expected


def test_suggestion_for_mistyped_command():
    assert cli.suggest_command(["histroy"]) == "history"
    assert cli.suggest_command(["-y", "docter"]) == "doctor"
    assert cli.suggest_command(["refactor"]) is None
    assert cli.suggest_command(["run", "histroy"]) is None
    assert cli.suggest_command(["fix histroy"]) is None
    result = runner.invoke(cli.app, ["histroy"])
    assert result.exit_code == 2
    assert "orchestrator history" in result.output


def test_help_and_version():
    assert "doctor" in runner.invoke(cli.app, ["--help"]).output
    assert runner.invoke(cli.app, ["--version"]).output.startswith("orchestrator ")


# ---------------------------------------------------------------- fakes


class Store:
    def __init__(self):
        self.runs: list[Run] = []

    def save(self, run):
        self.runs = [run] + [r for r in self.runs if r.id != run.id]

    def load(self, run_id):
        for run in self.runs:
            if run.id.startswith(run_id):
                return run
        raise OrchestratorError(f"No run {run_id}.", "orchestrator history")

    def list(self):
        return list(self.runs)


class Workspace:
    def __init__(self):
        self.branch, self.dirty, self.calls = "main", [], []

    def ensure_ready(self, allow_changes=False):
        self.calls.append("ensure_ready")

    def current_branch(self):
        return self.branch

    def changed_files(self):
        return self.dirty

    def is_clean(self):
        return not self.dirty

    def reset_changes(self):
        self.calls.append("reset")
        self.dirty = []

    def stash_changes(self, message):
        self.calls.append("stash")
        return "abc123"

    def restore_stash(self, saved):
        self.calls.append("restore")
        return True

    def checkout(self, name):
        self.branch = name

    def merge_into(self, base, branch):
        self.calls.append(f"merge {branch} into {base}")

    def delete_branch(self, name):
        self.calls.append(f"delete {name}")


def make_run(run_id="r1", status=RunStatus.COMPLETED):
    step = Step(1, "do the thing", status=StepStatus.PASSED)
    return Run(run_id, "the task", "main", "abc", f"orchestrator/{run_id}", status=status, steps=[step])


class Fakes:
    def __init__(self):
        self.store, self.workspace = Store(), Workspace()
        self.tasks: list[str] = []
        self.overrides = self.options = None
        self.missing: list[str] = []
        self.extra: list[str] = []
        self.outcome: BaseException | RunStatus = RunStatus.COMPLETED


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    state = Fakes()

    class Engine:
        def start(self, task, options=None):
            state.options = options
            state.tasks.append(task)
            run = make_run("new", RunStatus.RUNNING)
            state.store.save(run)
            if isinstance(state.outcome, BaseException):
                raise state.outcome
            run.status = state.outcome
            return run

        def resume(self, run):
            run.status = RunStatus.COMPLETED
            return run

    def load_config(root, overrides):
        state.overrides = overrides

    monkeypatch.setattr(wiring, "is_interactive", lambda: True)
    monkeypatch.setattr(wiring, "repo_state", lambda start: "ready")
    monkeypatch.setattr(wiring, "find_repo", lambda start: tmp_path)
    monkeypatch.setattr(wiring, "load_config", load_config)
    monkeypatch.setattr(wiring, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(wiring, "build_engine", lambda prepared, ui: Engine())
    monkeypatch.setattr(wiring, "make_store", lambda root: state.store)
    monkeypatch.setattr(wiring, "make_workspace", lambda root: state.workspace)
    monkeypatch.setattr(wiring, "diffstat", lambda *a: " app.py | 2 +-")
    monkeypatch.setattr(wiring, "branch_exists", lambda root, name: name not in state.missing)
    monkeypatch.setattr(wiring, "unrecorded_commits", lambda *a: state.extra)
    monkeypatch.setattr(wiring, "run_lock", lambda root: contextlib.nullcontext())
    monkeypatch.setattr(wiring, "git", lambda *a: subprocess.CompletedProcess(a, 0, "main\n", ""))
    return state


def invoke(*argv, **kwargs):
    return runner.invoke(cli.app, list(argv), **kwargs)


def test_bare_task_runs_with_overrides(fakes):
    result = invoke("--yes", "-m", "tiny", "--no-checks", "add a page")
    assert result.exit_code == 0, result.output
    assert fakes.tasks == ["add a page"]
    assert fakes.overrides == {"model": "tiny", "checks": []}
    assert "orchestrator accept" in result.output
    assert "app.py" in result.output


def test_no_arguments_asks_for_the_task(fakes):
    result = invoke(input="build a thing\n")
    assert "What should I build?" in result.output
    assert fakes.tasks == ["build a thing"]


def test_non_interactive_needs_yes_before_any_work(fakes, monkeypatch):
    monkeypatch.setattr(wiring, "is_interactive", lambda: False)
    monkeypatch.setattr(wiring, "repo_state", lambda start: pytest.fail("did work"))
    result = invoke("add a page")
    assert result.exit_code == 1
    assert "--yes" in result.output
    assert not fakes.tasks


def test_errors_have_no_traceback(fakes, monkeypatch):
    def boom(*a, **k):
        raise OrchestratorError("Ollama is not running.", "ollama serve")

    monkeypatch.setattr(wiring, "preflight", boom)
    result = invoke("x y")
    assert result.exit_code == 1
    assert "Ollama is not running." in result.output
    assert "Try: ollama serve" in result.output
    assert "Traceback" not in result.output
    assert isinstance(invoke("--debug", "x y").exception, OrchestratorError)


def test_ctrl_c(fakes, monkeypatch):
    fakes.outcome = KeyboardInterrupt()
    result = invoke("-y", "x y")
    assert result.exit_code == 130
    assert "Continue with: orchestrator resume" in result.output

    def interrupt(*a, **k):
        raise KeyboardInterrupt

    fakes.store.runs = []
    monkeypatch.setattr(wiring, "preflight", interrupt)
    result = invoke("-y", "x y")
    assert result.exit_code == 130
    assert "resume" not in result.output


def test_engine_absorbing_ctrl_c_still_exits_130(fakes):
    fakes.outcome = RunStatus.PAUSED
    result = invoke("-y", "x y")
    assert result.exit_code == 130
    assert "orchestrator resume" in result.output


def test_unfinished_run_exits_1(fakes):
    fakes.outcome = RunStatus.FAILED
    result = invoke("-y", "x y")
    assert result.exit_code == 1
    assert "orchestrator resume" in result.output


def test_resume_picks_latest_resumable(fakes):
    fakes.store.runs = [make_run("done"), make_run("half", RunStatus.PAUSED)]
    result = invoke("resume")
    assert result.exit_code == 0, result.output
    assert fakes.store.runs[1].status == RunStatus.COMPLETED


def test_accept(fakes):
    fakes.store.runs = [make_run("half", RunStatus.PAUSED), make_run("done")]
    result = invoke("accept", input="\n")
    assert result.exit_code == 0, result.output
    assert fakes.workspace.calls == [
        "ensure_ready",
        "merge orchestrator/done into main",
        "delete orchestrator/done",
    ]
    assert fakes.store.load("done").status == RunStatus.ACCEPTED


def test_accept_unfinished_needs_force(fakes):
    fakes.store.runs = [make_run("half", RunStatus.PAUSED)]
    assert invoke("accept").exit_code == 1
    assert invoke("accept", "half").exit_code == 1
    assert not fakes.workspace.calls
    assert invoke("accept", "--force", "-y").exit_code == 0


def test_discard_asks_first_and_resets_leftovers(fakes):
    fakes.store.runs = [make_run("half", RunStatus.PAUSED)]
    fakes.workspace.branch, fakes.workspace.dirty = "orchestrator/half", ["junk.py"]
    result = invoke("discard", input="n\n")
    assert "junk.py" in result.output
    assert not fakes.workspace.calls
    assert invoke("discard", input="y\n").exit_code == 0
    assert fakes.workspace.calls == ["stash", "reset", "delete orchestrator/half"]
    assert fakes.workspace.branch == "main"
    assert fakes.store.runs[0].status == RunStatus.DISCARDED


def test_resume_restores_options_and_new_flags_win(fakes):
    invoke("--yes", "--no-checks", "--max-attempts", "5", "x y")
    assert fakes.options == {"checks": [], "max_attempts": 5}
    run = make_run("half", RunStatus.PAUSED)
    run.options = {**fakes.options, "_before": {}}
    fakes.store.runs = [run]
    assert invoke("resume", "--check", "make test").exit_code == 0
    assert fakes.overrides == {"checks": ["make test"], "max_attempts": 5}
    assert run.options == {"checks": ["make test"], "max_attempts": 5, "_before": {}}


def test_run_refuses_to_start_on_a_run_branch(fakes, monkeypatch):
    done = subprocess.CompletedProcess([], 0, "orchestrator/old\n", "")
    monkeypatch.setattr(wiring, "git", lambda *a: done)
    result = invoke("-y", "x y")
    assert result.exit_code == 1 and "orchestrator accept" in result.output and not fakes.tasks


@pytest.mark.parametrize("command", ["accept", "discard"])
def test_missing_base_branch_is_explained(fakes, command):
    fakes.store.runs, fakes.missing = [make_run("done")], ["main"]
    fakes.workspace.branch = "orchestrator/done"
    result = invoke(command, "-y")
    assert result.exit_code == 1 and "--into BRANCH" in result.output and not fakes.workspace.calls
    assert invoke(command, "-y", "--into", "orchestrator/x").exit_code == 1
    result = invoke(command, "-y", "--into", "trunk")
    assert result.exit_code == 0, result.output
    assert fakes.workspace.branch == "trunk" or "merge orchestrator/done into trunk" in fakes.workspace.calls


def test_discard_protects_the_users_own_commits(fakes):
    fakes.store.runs, fakes.extra = [make_run("done")], ["abc my own work"]
    result = invoke("discard", "-y")
    assert result.exit_code == 1 and "my own work" in result.output and not fakes.workspace.calls
    result = invoke("discard", input="n\n")
    assert "losing the 1 commit" in result.output and not fakes.workspace.calls
    assert invoke("discard", "-y", "--force").exit_code == 0


def test_doctor_runs_no_code_from_the_repository(fakes, monkeypatch):
    class Checker:
        def __init__(self):
            self.commands = ["pytest -q"]

        def __getattr__(self, name):
            pytest.fail(f"doctor used {name}")

    monkeypatch.setattr(wiring, "make_checker", lambda root, config: Checker())
    monkeypatch.setattr(wiring, "role_names", lambda config: [])
    monkeypatch.setattr(wiring, "load_config", lambda *a: type("C", (), {"coder_backend": "auto"}))
    assert "pytest -q" in invoke("doctor").output


def test_show_and_history(fakes):
    fakes.store.runs = [make_run()]
    assert "do the thing" in invoke("show").output
    assert "the task" in invoke("history").output


# ---------------------------------------------------------------- repository setup (real git)


@pytest.fixture
def git_env(monkeypatch, tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    (tmp_path / "gitconfig").write_text("[user]\nname = T\nemail = t@example.invalid\n")
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.py").write_text("x = 1\n")
    (project / ".env").write_text("A=1\n")
    (project / "skip.log").write_text("")
    (project / ".gitignore").write_text("*.log\n")
    return project


def test_listing_does_not_touch_the_folder(git_env):
    assert wiring.repo_state(git_env) == "no-git"
    assert wiring.files_to_commit(git_env, "no-git") == [".env", ".gitignore", "app.py"]
    assert not (git_env / ".git").exists()


@pytest.mark.parametrize(
    ("argv", "interactive", "reply"),
    [(["x y"], True, "n\n"), (["-y", "x y"], True, ""), (["-y", "x y"], False, "")],
)
def test_no_setup_without_a_yes(git_env, monkeypatch, argv, interactive, reply):
    monkeypatch.setattr(wiring, "is_interactive", lambda: interactive)
    result = invoke("-C", str(git_env), *argv, input=reply)
    assert result.exit_code == 1, result.output
    assert not (git_env / ".git").exists()


def test_setup_after_yes(git_env, monkeypatch):
    seen: list[Path] = []

    def stop(root, overrides):
        seen.append(root)
        raise OrchestratorError("stop here")

    monkeypatch.setattr(wiring, "is_interactive", lambda: True)
    monkeypatch.setattr(wiring, "find_repo", lambda start: start)
    monkeypatch.setattr(wiring, "load_config", stop)
    result = invoke("-C", str(git_env), "x y", input="y\n")
    assert "WARNING" in result.output
    assert seen, result.output
    assert wiring.repo_state(git_env) == "ready"
    log = subprocess.run(
        ["git", "ls-files"], cwd=git_env, capture_output=True, text=True, check=True
    ).stdout.split()
    assert log == [".env", ".gitignore", "app.py"]


# ---------------------------------------------------------------- end to end with the real modules


class ScriptedProvider:
    name, model = "ollama", "scripted"

    def check(self):
        pass

    def chat(self, messages, schema=None):
        system = messages[0].content
        if "You plan code changes" in system:
            return '{"steps": [{"title": "Add greet.py", "detail": "print hi"}]}'
        if "You review" in system:
            return '{"approved": true, "feedback": ""}'
        return "greet.py\n<<<<<<< SEARCH\n=======\nprint('hi')\n>>>>>>> REPLACE\n"


def test_run_then_accept_for_real(git_env, monkeypatch, tmp_path):
    monkeypatch.setattr(wiring, "is_interactive", lambda: True)
    monkeypatch.setattr(wiring, "make_provider", lambda role, config: ScriptedProvider())
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    (git_env / ".env").unlink()
    wiring.setup_repo(git_env, "no-git")
    repo = ["-C", str(git_env)]

    result = invoke(*repo, "--coder", "builtin", "add a greeting", input="\n")
    assert result.exit_code == 0, result.output
    assert "1 passed, 0 skipped" in result.output
    assert "orchestrator accept" in result.output

    result = invoke("accept", *repo, "--yes")
    assert result.exit_code == 0, result.output
    assert (git_env / "greet.py").read_text().strip() == "print('hi')"
    assert "accepted" in invoke("history", *repo).output
