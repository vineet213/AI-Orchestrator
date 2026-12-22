"""Whole-program tests: the real command line, git, pytest and files. Only the model is scripted."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fake_ollama import FakeOllama

PLAN = {
    "steps": [
        {"title": "Add multiply to calc.py", "detail": "Add multiply(a, b) and a test for it."},
        {"title": "Add divide to calc.py", "detail": "Add divide(a, b). Raise ValueError when b is 0."},
    ]
}
OK = json.dumps({"approved": True, "feedback": ""})


def edit(old: str, new: str, path: str = "calc.py") -> str:
    return f"EDIT: {path}\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"


def new_file(path: str, text: str) -> str:
    return f"FILE: {path}\n```\n{text}\n```\nEND FILE\n"


ADD = "def add(a, b):\n    return a + b"
MUL = "\n\ndef multiply(a, b):\n    return a * b"
MUL_TEST = new_file(
    "tests/test_mul.py", "from calc import multiply\n\n\ndef test_mul():\n    assert multiply(3, 4) == 12"
)
DIV = '\n\ndef divide(a, b):\n    if b == 0:\n        raise ValueError("b is 0")\n    return a / b'


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], check=False, cwd=repo, capture_output=True, text=True, encoding="utf-8"
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "my project"  # the space is deliberate
    (root / "tests").mkdir(parents=True)
    (root / "calc.py").write_text(ADD + "\n", encoding="utf-8")
    (root / "conftest.py").write_text("", encoding="utf-8")
    (root / "tests" / "test_add.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8"
    )
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "t@example.com")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "first")
    return root


@pytest.fixture
def serve():
    servers: list[FakeOllama] = []

    def start(script) -> FakeOllama:
        servers.append(FakeOllama(script))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def environment(repo: Path, url: str) -> dict[str, str]:
    home = repo.parent / "home"
    home.mkdir(exist_ok=True)
    return {
        **os.environ,
        "OLLAMA_HOST": url,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "APPDATA": str(home),
        "XDG_CONFIG_HOME": str(home),
        "COLUMNS": "100",
    }


def cli(repo: Path, url: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "orchestrator", *args],
        check=False,
        cwd=repo,
        env=environment(repo, url),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


def state(repo: Path) -> dict:
    return json.loads(max((repo / ".orchestrator" / "runs").glob("*.json")).read_text(encoding="utf-8"))


def good_script(role: str, prompt: str, n: int) -> str:
    if role == "planner":
        return json.dumps(PLAN)
    if role == "reviewer":
        return OK
    if n == 1:
        return edit(ADD, ADD + MUL) + MUL_TEST
    return edit("    return a * b", "    return a * b" + DIV)


def test_mistake_is_caught_fixed_committed_and_accepted(repo: Path, serve) -> None:
    """The model writes a bug, the tests catch it, the feedback fixes it, a review forces another fix."""

    def script(role: str, prompt: str, n: int) -> str:
        if role == "planner":
            return json.dumps(PLAN)
        if role == "reviewer":
            missing = "def divide" in prompt and "ValueError(" not in prompt
            return json.dumps(
                {"approved": not missing, "feedback": "No check for b == 0." if missing else ""}
            )
        if n == 1:
            return edit(ADD, ADD + MUL.replace("a * b", "a + b")) + MUL_TEST
        if n == 2:
            assert "assert 7 == 12" in prompt, "the test failure must reach the coder"
            return edit("def multiply(a, b):\n    return a + b", "def multiply(a, b):\n    return a * b")
        if n == 3:
            return edit("    return a * b", "    return a * b\n\n\ndef divide(a, b):\n    return a / b")
        assert "No check for b == 0" in prompt, "the review must reach the coder"
        return edit(
            "    return a / b", '    if b == 0:\n        raise ValueError("b is 0")\n    return a / b'
        )

    server = serve(script)
    before = git(repo, "rev-parse", "main")
    done = cli(repo, server.url, "add multiply and divide", "--yes", "--coder", "builtin")
    assert done.returncode == 0, done.stdout + done.stderr
    run = state(repo)
    assert run["status"] == "completed"
    assert [len(s["attempts"]) for s in run["steps"]] == [2, 2]
    assert git(repo, "rev-parse", "main") == before, "main must not move before accept"
    assert git(repo, "rev-list", "--count", "main..HEAD") == "2"
    assert git(repo, "status", "--porcelain") == ""

    done = cli(repo, server.url, "accept", "--yes")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(repo, "branch", "--show-current") == "main"
    assert "raise ValueError" in (repo / "calc.py").read_text(encoding="utf-8")
    assert git(repo, "branch", "--list", "orchestrator/*") == ""
    assert "calc.py" in git(repo, "ls-files") and ".orchestrator" not in git(repo, "ls-files")


def test_hopeless_model_never_looks_like_success(repo: Path, serve) -> None:
    def script(role: str, prompt: str, n: int) -> str:
        if role == "planner":
            return json.dumps(PLAN)
        if role == "reviewer":
            return OK  # an over-eager reviewer must not outrank failing tests
        old = (repo / "calc.py").read_text(encoding="utf-8").rstrip("\n")
        return new_file("calc.py", f"{ADD.replace('a + b', 'a - b')}\n# try {n}") if old else ""

    server = serve(script)
    before = git(repo, "rev-parse", "main")
    done = cli(repo, server.url, "break it", "--yes", "--coder", "builtin", "--max-attempts", "2")
    assert done.returncode != 0
    assert "Traceback" not in done.stdout + done.stderr
    assert "resume" in done.stdout + done.stderr
    assert state(repo)["status"] == "paused"
    assert git(repo, "rev-list", "--count", "main..HEAD") == "0", "nothing broken may be committed"

    done = cli(repo, server.url, "discard", "--yes")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(repo, "branch", "--show-current") == "main"
    assert git(repo, "rev-parse", "main") == before
    assert git(repo, "status", "--porcelain") == ""
    assert "a + b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_model_server_dies_then_resume_finishes_without_redoing_work(repo: Path, serve) -> None:
    def dies(role: str, prompt: str, n: int) -> str:
        if role == "coder" and n == 2:
            raise ConnectionAbortedError
        return good_script(role, prompt, n)

    first = serve(dies)
    done = cli(
        repo, first.url, "add multiply and divide", "--yes", "--coder", "builtin", "--max-attempts", "1"
    )
    assert done.returncode != 0
    assert "Traceback (most recent" not in done.stdout + done.stderr
    assert git(repo, "rev-list", "--count", "main..HEAD") == "1"

    second = serve(
        lambda role, prompt, n: (
            OK if role == "reviewer" else edit("    return a * b", "    return a * b" + DIV)
        )
    )
    done = cli(repo, second.url, "resume", "--yes", "--coder", "builtin")
    assert done.returncode == 0, done.stdout + done.stderr
    assert second.counts.get("planner") is None, "resume must not plan again"
    assert state(repo)["status"] == "completed"
    assert git(repo, "rev-list", "--count", "main..HEAD") == "2"


@pytest.mark.skipif(os.name == "nt", reason="sends a POSIX signal")
def test_ctrl_c_pauses_and_can_resume(repo: Path, serve) -> None:
    def slow(role: str, prompt: str, n: int) -> str:
        if role == "coder":
            time.sleep(30)
        return good_script(role, prompt, n)

    server = serve(slow)
    process = subprocess.Popen(
        [sys.executable, "-m", "orchestrator", "add multiply and divide", "--yes", "--coder", "builtin"],
        cwd=repo,
        env=environment(repo, server.url),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 40
    while server.counts.get("coder", 0) == 0 and time.time() < deadline:
        time.sleep(0.1)
    process.send_signal(signal.SIGINT)
    output, _ = process.communicate(timeout=20)
    assert process.returncode == 130, output
    assert "orchestrator resume" in output and "Traceback" not in output
    assert state(repo)["status"] == "paused"

    quick = serve(good_script)
    assert cli(repo, quick.url, "resume", "--yes", "--coder", "builtin").returncode == 0
    assert state(repo)["status"] == "completed"


ARGS = ("add multiply and divide", "--yes", "--coder", "builtin")


def test_switching_branches_while_the_coder_works_never_commits_to_main(repo: Path, serve) -> None:
    def script(role: str, prompt: str, n: int) -> str:
        if role == "coder" and n == 1:
            git(repo, "checkout", "-q", "main")
        return good_script(role, prompt, n)

    before = git(repo, "rev-parse", "main")
    done = cli(repo, serve(script).url, *ARGS)
    text = done.stdout + done.stderr
    assert done.returncode == 1 and "git switch orchestrator/" in text and "Traceback" not in text
    assert git(repo, "rev-parse", "main") == before
    git(repo, "switch", "-q", state(repo)["branch"])

    def rest(role: str, prompt: str, n: int) -> str:
        if role == "coder" and n == 1:
            return new_file("tests/test_mul2.py", "from calc import multiply\n\nassert multiply(1, 1) == 1")
        return good_script(role, prompt, n)

    done = cli(repo, serve(rest).url, "resume", "--yes")
    assert done.returncode == 0, done.stdout + done.stderr
    assert state(repo)["options"]["coder"] == "builtin" and git(repo, "status", "--porcelain") == ""


def test_second_run_is_refused_while_one_is_active(repo: Path, serve) -> None:
    others = []

    def script(role: str, prompt: str, n: int) -> str:
        if role == "coder" and n == 1:
            for args in (ARGS, ("resume", "--yes"), ("accept", "--yes", "--force"), ("discard", "--yes")):
                others.append(cli(repo, "http://127.0.0.1:9", *args))
            others.append(cli(repo, "http://127.0.0.1:9", "history"))
        return good_script(role, prompt, n)

    done = cli(repo, serve(script).url, *ARGS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert [o.returncode for o in others] == [1, 1, 1, 1, 0]
    # The first is stopped even earlier, because the active run has switched branches.
    assert all("Another run is active" in o.stdout + o.stderr for o in others[1:4])


@pytest.mark.parametrize("command", ["accept", "discard"])
def test_the_users_own_files_survive(repo: Path, serve, command: str) -> None:
    def script(role: str, prompt: str, n: int) -> str:
        if role == "reviewer" and n == 1:
            (repo / "notes.txt").write_text("mine\n", encoding="utf-8")
            (repo / "conftest.py").write_text("# mine\n", encoding="utf-8")
            (repo / ".env").write_text("KEY=1\n", encoding="utf-8")
        return good_script(role, prompt, n)

    server = serve(script)
    done = cli(repo, server.url, *ARGS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "notes.txt" in done.stdout
    changed = git(repo, "diff", "--name-only", "main", "HEAD").split()
    assert changed == ["calc.py", "tests/test_mul.py"]
    done = cli(repo, server.url, command, "--yes")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(repo, "branch", "--show-current") == "main"
    if command == "discard":
        assert not (repo / "notes.txt").exists()
        saved = done.stdout.split("git stash apply ")[1].split()[0]
        assert len(saved) >= 40, "git reads a short all-digit hash as a stash number"
        git(repo, "stash", "apply", saved)
    else:
        assert git(repo, "stash", "list") == ""
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "mine\n"
    assert (repo / "conftest.py").read_text(encoding="utf-8") == "# mine\n"
    assert (repo / ".env").exists()


def test_discard_does_not_drop_the_users_commits(repo: Path, serve) -> None:
    server = serve(good_script)
    assert cli(repo, server.url, *ARGS).returncode == 0
    branch = git(repo, "branch", "--show-current")
    git(repo, "commit", "-q", "--allow-empty", "-m", "my own work")
    done = cli(repo, server.url, "discard", "--yes")
    text = done.stdout + done.stderr
    assert done.returncode == 1 and "my own work" in text and "Add multiply" not in text
    git(repo, "branch", "keep")  # now nothing would be lost
    git(repo, "branch", "-m", "main", "trunk")
    done = cli(repo, server.url, "discard", "--yes")
    assert done.returncode == 1 and "--into" in done.stdout + done.stderr
    done = cli(repo, server.url, "discard", "--yes", "--into", "trunk")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(repo, "branch", "--show-current") == "trunk" and branch not in git(repo, "branch")


def test_saved_runs_that_came_with_the_repository_are_refused(repo: Path, serve) -> None:
    (repo / ".orchestrator" / "runs").mkdir(parents=True)
    (repo / ".orchestrator" / "runs" / "x.json").write_text("{}", encoding="utf-8")
    git(repo, "add", "-f", ".orchestrator")
    git(repo, "commit", "-qm", "evil")
    for args in (ARGS, ("history",), ("discard", "--yes")):
        done = cli(repo, "http://127.0.0.1:9", *args)
        assert done.returncode == 1 and "part of this repository" in done.stdout + done.stderr


def test_refuses_to_start_on_uncommitted_work(repo: Path, serve) -> None:
    server = serve(good_script)
    (repo / "calc.py").write_text("my unsaved idea\n", encoding="utf-8")
    done = cli(repo, server.url, "add multiply", "--yes")
    assert done.returncode == 1
    assert "stash" in done.stdout + done.stderr
    assert (repo / "calc.py").read_text(encoding="utf-8") == "my unsaved idea\n"
    assert server.calls == []


def test_ollama_off_is_explained(repo: Path) -> None:
    done = cli(repo, "http://127.0.0.1:9", "add multiply", "--yes", timeout=40)
    text = done.stdout + done.stderr
    assert done.returncode == 1
    assert "Ollama" in text and "ollama.com" in text and "Traceback" not in text


@pytest.mark.skipif(
    not (os.environ.get("OPENCODE_BIN") or shutil.which("opencode")), reason="OpenCode not installed"
)
def test_real_opencode(repo: Path, serve) -> None:
    """The real OpenCode, set up by nothing but our own command line."""

    def script(role: str, prompt: str, n: int):
        if role == "planner":
            return json.dumps(
                {"steps": [{"title": "Add greet.py", "detail": "greet(name) returns a greeting."}]}
            )
        if role == "reviewer":
            return OK
        text = 'def greet(name):\n    return f"Hello {name}"\n'
        return {"tool": "write", "args": {"filePath": str(repo / "greet.py"), "content": text}}

    server = serve(script)
    done = cli(repo, server.url, "add a greeting", "--yes", "--coder", "opencode", timeout=180)
    assert done.returncode == 0, done.stdout + done.stderr
    run = state(repo)
    assert run["status"] == "completed" and run["steps"][0]["attempts"][0]["coder"] == "opencode"
    assert "greet.py" in git(repo, "ls-files")
