from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.workspace import checks
from orchestrator.workspace.checks import Checker, detect_commands


def write(repo: Path, name: str, text: str = "") -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def script(code: str) -> str:
    return f'"{sys.executable}" -c "{code}"'


def only(repo: Path, command: str, timeout: float = 60):
    (result,) = Checker(repo, [command], timeout).run()
    return result


def test_empty_project_has_no_checks(repo):
    checker = Checker(repo)
    assert checker.commands == [] and checker.run() == []


def test_detects_pytest_and_leaves_no_files(repo):
    write(repo, "tests/test_a.py", "def test_a():\n    assert True\n")
    checker = Checker(repo)
    assert len(checker.commands) == 1 and checker.commands[0].endswith("-m pytest -q")
    results = checker.run()
    assert [r.ok for r in results] == [True, True]
    assert not list(repo.rglob("__pycache__")) and not (repo / ".pytest_cache").exists()


def test_tests_added_later_are_picked_up(repo):
    checker = Checker(repo)
    write(repo, "test_b.py", "def test_b():\n    assert False\n")
    results = checker.run()
    assert [r.ok for r in results] == [True, False]
    assert results[0].command == "syntax check" and "1 failed" in results[1].output


def test_no_tests_collected_is_ok(repo):
    write(repo, "pytest.ini", "[pytest]\n")
    result = Checker(repo).run()[0]
    assert result.ok and result.exit_code == 5
    assert not only(repo, script("raise SystemExit(5)")).ok


def test_skips_pytest_when_no_python_has_it(repo, monkeypatch):
    write(repo, "test_c.py")
    monkeypatch.setattr(checks, "_has_pytest", lambda *a: False)
    checker = Checker(repo)
    assert len(checker.commands) == 1  # planned, not tried yet
    checker.prepare()
    assert checker.commands == []


def test_prefers_project_venv(repo, monkeypatch):
    write(repo, "test_c.py")
    inside = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    write(repo, f".venv/{inside}")
    monkeypatch.setattr(checks, "_has_pytest", lambda *a: True)
    assert detect_commands(repo, probe=True)[0].startswith(".venv")
    assert not detect_commands(repo)[0].startswith(".venv")
    write(repo, ".venv/Lib/site-packages/pytest/__init__.py")
    assert detect_commands(repo)[0].startswith(".venv")


@pytest.mark.parametrize(
    ("lock", "expected"),
    [
        (None, "npm test"),
        ("pnpm-lock.yaml", "pnpm test"),
        ("yarn.lock", "yarn test"),
        ("bun.lock", "bun run test"),
    ],
)
def test_js_detection(repo, monkeypatch, lock, expected):
    monkeypatch.setattr(checks.shutil, "which", lambda name: name)
    write(repo, "package.json", json.dumps({"scripts": {"test": "vitest"}}))
    if lock:
        write(repo, lock)
    assert detect_commands(repo) == [expected]


@pytest.mark.parametrize(
    "package",
    [
        {"scripts": {"test": 'echo "Error: no test specified" && exit 1'}},
        {"scripts": {}},
        {"scripts": {"test": "jest"}, "devDependencies": {"jest": "1"}},
    ],
)
def test_js_skipped(repo, package):
    write(repo, "package.json", json.dumps(package))
    assert detect_commands(repo) == []


def test_cargo_and_go_only_when_installed(repo, monkeypatch):
    write(repo, "Cargo.toml")
    write(repo, "go.mod")
    monkeypatch.setattr(checks.shutil, "which", lambda name: name)
    assert detect_commands(repo) == ["cargo test", "go test ./..."]
    monkeypatch.setattr(checks.shutil, "which", lambda name: None)
    assert detect_commands(repo) == []


def test_explicit_empty_means_none(repo):
    write(repo, "test_d.py")
    assert [r.command for r in Checker(repo, []).run()] == ["syntax check"]


def test_output_tail_and_ansi(repo):
    result = only(repo, script("print('x'*9000); print(chr(27)+'[31mEND'+chr(27)+'[0m')"))
    assert result.ok and result.output.endswith("END") and "\x1b" not in result.output
    assert len(result.output) <= 4000


def test_noisy_stderr_keeps_summary(repo):
    result = only(repo, script("import sys; print('SUMMARY'); sys.stderr.write('w'*9000)"))
    assert "SUMMARY" in result.output and len(result.output) <= 4001


def test_environment(repo):
    code = "import os; print(os.environ['CI'], os.environ['PYTHONDONTWRITEBYTECODE'])"
    assert only(repo, script(code)).output == "1 1"


def test_timeout(repo):
    result = only(repo, script("import time; time.sleep(30)"), timeout=1)
    assert not result.ok and result.exit_code is None and "Timed out" in result.output


def test_syntax_errors(repo):
    write(repo, "bad.py", "def (:\n")
    write(repo, "bad.json", "{,}")
    write(repo, "trailing.json", '{"a": 1,}')
    (result,) = Checker(repo, []).run()
    assert not result.ok and result.exit_code == 1
    assert all(name in result.output for name in ("bad.py:1", "bad.json", "trailing.json"))


def test_jsonc_is_not_flagged(repo):
    write(repo, "tsconfig.json", '{\n // c\n "paths": {"@/*": ["src/*"]}, /* d */\n}\n')
    write(repo, "tsconfig.base.json", '{"a": "http://x",}')
    write(repo, "other.json", '// header\n{"a": 1}')
    write(repo, "s.jsonc", "[1,]")
    (result,) = Checker(repo, []).run()
    assert result.ok, result.output


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as the venv's Python")
def test_nothing_from_the_repo_runs_before_prepare(repo, tmp_path_factory):
    ran = tmp_path_factory.mktemp("out") / "ran"
    write(repo, "test_a.py", "def test_a(): pass\n")
    write(repo, "pytest.py", f"open({str(ran)!r}, 'w')\n")
    write(repo, ".venv/bin/python", f"#!/bin/sh\ntouch '{ran}'\nexit 1\n")
    (repo / ".venv/bin/python").chmod(0o755)
    write(repo, ".venv/lib/python3.12/site-packages/pytest/__init__.py")
    checker = Checker(repo)
    assert checker.commands == [".venv/bin/python -m pytest -q"]
    assert not ran.exists()
    checker.prepare()
    assert ran.exists()  # the venv was tried, and dropped
    assert not checker.commands[0].startswith(".venv")


def test_probing_does_not_import_the_repos_pytest(repo, monkeypatch, tmp_path_factory):
    ran = tmp_path_factory.mktemp("out") / "ran"
    write(repo, "test_a.py", "def test_a(): pass\n")
    write(repo, "pytest.py", f"open({str(ran)!r}, 'w')\n")
    monkeypatch.chdir(repo)
    checker = Checker(repo)
    checker.prepare()
    assert len(checker.commands) == 1 and not ran.exists()


def test_prepare_keeps_configured_commands(repo):
    checker = Checker(repo, ["no-such-command"])
    checker.prepare()
    assert checker.commands == ["no-such-command"]
