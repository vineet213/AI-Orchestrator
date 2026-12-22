from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.workspace import context, files
from orchestrator.workspace.context import build_context


def write(root: Path, rel: str, text: str = "x\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def no_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files.shutil, "which", lambda name: None)


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_empty_repo_gives_short_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)

    result = build_context(tmp_path)

    assert result == "Repository map: empty repository, no files yet."


def test_only_orchestrator_state_counts_as_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(tmp_path, ".orchestrator/runs/x.json", "{}")

    result = build_context(tmp_path)

    assert "empty repository" in result
    assert ".orchestrator" not in result


def test_languages_are_counted_by_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    for name in ("a.py", "b.py", "c.py", "d.md", "e.unknown"):
        write(tmp_path, name)

    result = build_context(tmp_path)

    assert "Repository map: 5 files" in result
    assert "Languages: Python (3 files), Markdown (1 files)" in result


def test_fallback_walk_skips_dependency_and_build_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_git(monkeypatch)
    write(tmp_path, "src/app.py")
    write(tmp_path, "node_modules/pkg/index.js")
    write(tmp_path, ".venv/lib/site.py")
    write(tmp_path, "__pycache__/app.cpython-313.pyc")
    write(tmp_path, "dist/bundle.js")
    write(tmp_path, ".git/HEAD")

    result = build_context(tmp_path)

    assert "src/" in result
    assert "app.py" in result
    for skipped in ("node_modules", ".venv", "__pycache__", "dist", ".git", "bundle.js"):
        assert skipped not in result


def test_git_listing_includes_untracked_but_not_ignored(tmp_path: Path) -> None:
    if files.shutil.which("git") is None:
        pytest.skip("git is not installed")
    git(tmp_path, "init", "-q")
    write(tmp_path, ".gitignore", "*.log\n")
    write(tmp_path, "tracked.py")
    git(tmp_path, "add", "tracked.py")
    write(tmp_path, "untracked.py")
    write(tmp_path, "debug.log")

    result = build_context(tmp_path)

    assert "tracked.py" in result
    assert "untracked.py" in result
    assert "debug.log" not in result


def test_folders_over_fifteen_files_are_collapsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    for i in range(16):
        write(tmp_path, f"big/file{i:02}.txt")
    for i in range(15):
        write(tmp_path, f"small/file{i:02}.txt")

    result = build_context(tmp_path)

    assert "big/ (16 files)" in result
    assert "file00.txt" not in result.split("big/ (16 files)")[1].split("small/")[0]
    assert "small/" in result
    assert "file14.txt" in result


def test_nested_folder_total_counts_all_descendants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    for i in range(9):
        write(tmp_path, f"outer/a/f{i}.txt")
    for i in range(8):
        write(tmp_path, f"outer/b/g{i}.txt")

    result = build_context(tmp_path)

    assert "outer/ (17 files)" in result


def test_secret_files_are_named_but_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(tmp_path, ".env", "TOKEN=supersecret123\n")
    write(tmp_path, ".env.local", "PASSWORD=hunter2hunter2\n")
    write(tmp_path, "server.pem", "-----BEGIN PRIVATE KEY-----\nMIIBSECRETKEY\n")
    write(tmp_path, "deploy.key", "KEYDATA999\n")
    write(tmp_path, "credentials.json", '{"secret": "CREDVALUE777"}\n')
    write(tmp_path, "pyproject.toml", '[project]\ndependencies = ["rich>=13"]\n')
    write(tmp_path, "src/app.py", "print('hi')\n")

    result = build_context(tmp_path)

    for leaked in ("supersecret123", "hunter2", "MIIBSECRETKEY", "KEYDATA999", "CREDVALUE777"):
        assert leaked not in result
    assert "rich" in result


def test_readme_is_limited_to_first_forty_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    readme = "\n".join(f"L{i:03}" for i in range(1, 61))
    write(tmp_path, "README.md", readme + "\n")

    result = build_context(tmp_path)

    assert "L001" in result
    assert "L040" in result
    assert "L041" not in result


def test_readme_name_is_case_insensitive_and_prefers_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_git(monkeypatch)
    write(tmp_path, "readme.txt", "PLAIN TEXT README\n")
    write(tmp_path, "Readme.MD", "MARKDOWN README\n")

    result = build_context(tmp_path)

    assert "MARKDOWN README" in result
    assert "PLAIN TEXT README" not in result


def test_package_json_scripts_and_dependency_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(
        tmp_path,
        "package.json",
        '{"scripts": {"build": "tsc --secret-flag", "test": "vitest"},'
        ' "dependencies": {"react": "^18.2.0"}, "devDependencies": {"vitest": "^1.0.0"}}',
    )

    result = build_context(tmp_path)

    assert "package.json scripts: build, test" in result
    assert "react" in result and "vitest" in result
    assert "^18" not in result
    assert "secret-flag" not in result


def test_pyproject_dependencies_use_names_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(
        tmp_path,
        "pyproject.toml",
        '[build-system]\nrequires = ["hatchling"]\n\n[project]\nname = "x"\n'
        'dependencies = ["typer>=0.12", "rich[jupyter]>=13.7"]\n\n[project.optional-dependencies]\n'
        'dev = ["pytest>=8"]\n',
    )

    result = build_context(tmp_path)

    assert "pyproject.toml dependencies: typer, rich" in result
    assert ">=0.12" not in result
    assert "pytest" not in result


def test_pyproject_dependencies_without_tomllib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    toml = pytest.importorskip("tomllib")  # Python 3.10 takes this path in every other test
    monkeypatch.setitem(sys.modules, "tomllib", None)
    monkeypatch.setitem(sys.modules, "tomli", toml)
    source = Path(context.__file__)
    spec = importlib.util.spec_from_file_location("context_on_310", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "context_on_310", module)
    spec.loader.exec_module(module)
    write(
        tmp_path,
        "pyproject.toml",
        '[project]\nname = "x"\ndependencies = [\n    "httpx>=0.27",\n    "pyyaml>=6.0",\n]\n\n'
        "[tool.ruff]\nline-length = 110\n",
    )

    result = module.build_context(tmp_path)

    assert "pyproject.toml dependencies: httpx, pyyaml" in result


def test_requirements_txt_skips_comments_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(
        tmp_path, "requirements.txt", "# pinned\nrequests==2.31.0\n-e .\nnumpy>=1.26 ; python_version>'3'\n"
    )

    result = build_context(tmp_path)

    assert "requirements.txt: requests, numpy" in result
    assert "2.31" not in result


def test_broken_manifests_do_not_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(tmp_path, "package.json", "{not json")
    write(tmp_path, "pyproject.toml", "[project\ndependencies = [")
    write(tmp_path, "app.py", "x = 1\n")

    result = build_context(tmp_path)

    assert "Repository map: 3 files" in result
    assert "Manifests" not in result


def test_long_dependency_lists_are_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    deps = "\n".join(f"pkg{i:03}==1.0" for i in range(60))
    write(tmp_path, "requirements.txt", deps + "\n")

    result = build_context(tmp_path)

    assert "pkg039" in result
    assert "pkg040" not in result
    assert "(+20 more)" in result


def test_output_is_bounded_by_max_chars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    for i in range(300):
        write(tmp_path, f"pkg{i % 20}/module_with_a_long_name_{i}.py")

    result = build_context(tmp_path, max_chars=600)

    assert len(result) <= 600
    assert "truncated" in result


def test_default_budget_is_respected_for_large_repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    for i in range(600):  # small folders, so the tree itself is what overflows
        write(tmp_path, f"dir{i:03}/a.py")
        write(tmp_path, f"dir{i:03}/b.py")

    result = build_context(tmp_path)

    assert len(result) <= 6000
    assert "truncated" in result
    assert "Languages: Python (1200 files)" in result


def test_tiny_budget_never_exceeds_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(tmp_path, "a.py")

    for limit in (0, 5, 20):
        assert len(build_context(tmp_path, max_chars=limit)) <= limit


def test_small_repo_is_not_truncated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_git(monkeypatch)
    write(tmp_path, "a.py")

    result = build_context(tmp_path)

    assert "truncated" not in result
    assert result.endswith("a.py")


needs_links = pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")


@needs_links
@pytest.mark.parametrize("target", ["../outside.md", ".env", "ignored.txt"])
def test_readme_link_to_something_private_is_not_read(tmp_path: Path, target: str) -> None:
    repo = tmp_path / "repo"
    write(tmp_path, "outside.md", "PRIVATE\n")
    write(repo, ".env", "PRIVATE\n")
    write(repo, "ignored.txt", "PRIVATE\n")
    write(repo, ".gitignore", "ignored.txt\n")
    write(repo, "readme.txt", "PLAIN\n")
    (repo / "README.md").symlink_to(target)
    git(repo, "init", "-q")

    result = build_context(repo)

    assert "PRIVATE" not in result
    assert "PLAIN" in result


@needs_links
def test_hard_link_to_a_secret_is_not_read(tmp_path: Path) -> None:
    write(tmp_path, ".env", "PRIVATE\n")
    os.link(tmp_path / ".env", tmp_path / "README.md")

    assert "PRIVATE" not in build_context(tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse such names")
def test_file_name_that_is_not_utf8(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    write(tmp_path, "a.py")
    (tmp_path / os.fsdecode(b"caf\xe9.txt")).write_text("x")

    result = build_context(tmp_path)

    result.encode("utf-8")
    assert "caf?.txt" in result
