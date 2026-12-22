"""Find and run the project's own tests: the evidence that outranks the model."""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path

from orchestrator.core.contracts import CheckResult, OrchestratorError
from orchestrator.process import ProcResult, run_process
from orchestrator.workspace.git import GitWorkspace

_TAIL = 4000
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_])")
_PYTEST = re.compile(r"(?:^|[\s\\/\"'])pytest(?:\.exe)?(?:[\"']?(?:\s|$))")
_SKIP_DIRS = {"node_modules", "venv", "env", "target", "vendor", "build", "dist", "__pycache__"}
_JSONC_NAMES = re.compile(
    r"(^|/)((ts|js)config[^/]*\.json|devcontainer\.json|\.eslintrc\.json)$|(^|/)\.vscode/"
)
_JSON_TOKENS = re.compile(r'("(?:\\.|[^"\\\n])*")|(//[^\n]*|/\*.*?\*/)', re.DOTALL)
_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\\n])*")|,(?=\s*[}\]])')
_MAX_SYNTAX_BYTES = 5_000_000


class Checker:
    """Runs the configured check commands, or the detected ones when `commands` is None.

    Making one only looks at files, so `commands` is what is planned. `prepare` starts the project's
    Python, which may be code from the repository: call it after the user has said yes.
    """

    def __init__(self, repo: Path, commands: list[str] | None = None, timeout: float = 600) -> None:
        self.repo = Path(repo)
        self.timeout = timeout
        self._detect = commands is None
        self.commands: list[str] = detect_commands(self.repo) if commands is None else list(commands)

    def prepare(self) -> None:
        """Drop detected checks that cannot run here. Configured ones stay, and fail if they must."""
        if self._detect:
            self.commands = detect_commands(self.repo, probe=True)

    def run(self) -> list[CheckResult]:
        self.prepare()  # again, because the run itself may have added the first tests
        syntax = _syntax_check(self.repo)
        results = [syntax] if syntax else []
        return results + [self._run_one(command) for command in self.commands]

    def _run_one(self, command: str) -> CheckResult:
        done = run_process(command, self.repo, self.timeout, env=self._env())
        if done.timed_out:
            note = f"\nTimed out after {self.timeout:g}s and was stopped."
            return CheckResult(command, False, None, _output(done) + note)
        ok = done.exit_code == 0 or (done.exit_code == 5 and bool(_PYTEST.search(command)))
        return CheckResult(command, ok, done.exit_code, _output(done))

    def _env(self) -> dict[str, str]:
        # Nothing a check leaves behind should end up in the step's commit.
        addopts = f"{os.environ.get('PYTEST_ADDOPTS', '')} -p no:cacheprovider".strip()
        env = {"CI": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_ADDOPTS": addopts}
        if not (self.repo / "target").exists() and (self.repo / "Cargo.toml").exists():
            env["CARGO_TARGET_DIR"] = str(self.repo.resolve() / ".orchestrator" / "cargo-target")
        return env


def _output(done: ProcResult) -> str:
    out = _ANSI.sub("", done.stdout).rstrip()
    err = _ANSI.sub("", done.stderr).rstrip()
    # Each stream keeps its end, so noisy warnings cannot push out the test summary.
    err_room = max(_TAIL // 2, _TAIL - len(out))
    err = err[-err_room:] if err else ""
    out_room = _TAIL - len(err)
    out = out[-out_room:] if out and out_room > 0 else ""
    return "\n".join(part for part in (out, err) if part)


# ---------------------------------------------------------------- detection


def detect_commands(repo: Path, probe: bool = False) -> list[str]:
    """Without `probe`, nothing is executed and the Python is a best guess."""
    commands = []
    if _has_python_tests(repo) and (python := _python_for_pytest(repo, probe)):
        commands.append(f"{python} -m pytest -q")
    if js := _js_command(repo):
        commands.append(js)
    if (repo / "Cargo.toml").is_file() and shutil.which("cargo"):
        commands.append("cargo test")
    if (repo / "go.mod").is_file() and shutil.which("go"):
        commands.append("go test ./...")
    return commands


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def _files(repo: Path) -> Iterator[Path]:
    for folder, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in files:
            yield Path(folder, name).relative_to(repo)


def _has_python_tests(repo: Path) -> bool:
    if (repo / "pytest.ini").is_file() or (repo / "conftest.py").is_file():
        return True
    for name, marker in (
        ("pyproject.toml", "[tool.pytest"),
        ("setup.cfg", "[tool:pytest]"),
        ("tox.ini", "[pytest]"),
    ):
        if marker in _read(repo / name):
            return True
    return any(
        path.suffix == ".py" and (path.name.startswith("test_") or "tests" in path.parts[:-1])
        for path in _files(repo)
    )


def _quote(path: str) -> str:
    return subprocess.list2cmdline([path]) if os.name == "nt" else shlex.quote(path)


def _has_pytest(python: str) -> bool:
    # From an empty folder, or `import pytest` would load a pytest.py that lies in the repo.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as empty:
        env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONSAFEPATH": "1"}
        return run_process([python, "-c", "import pytest"], empty, 30, env=env).exit_code == 0


def _venv_lists_pytest(venv: Path) -> bool:
    return any(venv.glob("[Ll]ib*/python*/site-packages/pytest")) or any(
        venv.glob("[Ll]ib/site-packages/pytest")
    )


def _python_for_pytest(repo: Path, probe: bool) -> str | None:
    """The interpreter to use, quoted for the shell."""
    inside = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    for venv in (".venv", "venv"):
        relative = Path(venv, *inside)
        if not (repo / relative).exists():
            continue
        if _has_pytest(str(repo.resolve() / relative)) if probe else _venv_lists_pytest(repo / venv):
            return _quote(str(relative))
    for name in ("python", "python3"):
        path = shutil.which(name)
        if path and (not probe or _has_pytest(os.path.abspath(path))):
            return name
    if sys.executable and (not probe or _has_pytest(sys.executable)):
        return _quote(sys.executable)
    return None


def _js_command(repo: Path) -> str | None:
    try:
        package = json.loads(_read(repo / "package.json"))
        script = package.get("scripts", {}).get("test", "")
        has_dependencies = bool(package.get("dependencies") or package.get("devDependencies"))
    except (ValueError, AttributeError):
        return None
    if not isinstance(script, str) or not script.strip() or "no test specified" in script:
        return None
    if has_dependencies and not (repo / "node_modules").is_dir():
        return None
    manager, command = "npm", "npm test"
    for lockfile, name, run in (
        ("pnpm-lock.yaml", "pnpm", "pnpm test"),
        ("yarn.lock", "yarn", "yarn test"),
        ("bun.lockb", "bun", "bun run test"),  # `bun test` is bun's own runner, not the script
        ("bun.lock", "bun", "bun run test"),
    ):
        if (repo / lockfile).is_file():
            manager, command = name, run
            break
    return command if shutil.which(manager) else None


# ---------------------------------------------------------------- syntax


def _syntax_check(repo: Path) -> CheckResult | None:
    try:
        changed = GitWorkspace(repo).changed_files()
    except OrchestratorError:
        return None
    checked = 0
    errors = []
    for name in changed:
        path = repo / name
        suffix = path.suffix.lower()
        if suffix not in (".py", ".json", ".jsonc") or not path.is_file():
            continue
        if path.stat().st_size > _MAX_SYNTAX_BYTES:
            continue
        checked += 1
        try:
            if suffix == ".py":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ast.parse(path.read_bytes(), filename=name)
            else:
                _parse_json(name, path.read_text(encoding="utf-8-sig"))
        except SyntaxError as exc:
            errors.append(f"{name}:{exc.lineno}: {exc.msg}")
        except json.JSONDecodeError as exc:
            errors.append(f"{name}:{exc.lineno}: {exc.msg}")
        except (ValueError, OSError, RecursionError) as exc:
            errors.append(f"{name}: {exc}")
    if not checked:
        return None
    output = "\n".join(errors) if errors else f"{checked} file(s) parsed."
    return CheckResult("syntax check", not errors, 1 if errors else 0, output[-_TAIL:])


def _parse_json(name: str, text: str) -> None:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        bare = _JSON_TOKENS.sub(lambda m: m[1] or re.sub(r"[^\n]", " ", m[2]), text)
        if bare == text and not (name.endswith(".jsonc") or _JSONC_NAMES.search(name)):
            raise
        json.loads(_TRAILING_COMMA.sub(lambda m: m[1] or "", bare))
