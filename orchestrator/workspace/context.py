"""Short repo map for the planner: languages, manifests, README head and a compact file tree.

Bounded by max_chars and secret-free: files that may hold secrets are listed by name only,
their contents are never read.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib as _tomllib
except ModuleNotFoundError:  # Python 3.10
    _tomllib = None  # type: ignore[assignment]

GIT_TIMEOUT_SECONDS = 30
COLLAPSE_OVER = 15  # folders with more files than this are shown as "dir/ (N files)"
README_LINES = 40
NAME_LIMIT = 40  # dependency or script names listed per manifest line
TOP_LANGUAGES = 8
SKIP_DIRS = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".orchestrator"}
)
SECRET_PATTERNS = (".env*", "*.pem", "*.key", "credentials*", ".netrc", ".npmrc", ".pypirc")
README_ORDER = {"readme.md": 0, "readme.rst": 1, "readme.txt": 2, "readme": 3}
LANGUAGES = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".rb": "Ruby",
    ".php": "PHP",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".hpp": "C++",
    ".cs": "C#",
    ".swift": "Swift",
    ".dart": "Dart",
    ".sh": "Shell",
    ".ps1": "PowerShell",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "CSS",
    ".sql": "SQL",
    ".md": "Markdown",
    ".toml": "TOML",
    ".yml": "YAML",
    ".yaml": "YAML",
    ".json": "JSON",
}
_REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_QUOTED = re.compile(r"[\"']([^\"']+)[\"']")
_PROJECT_TABLE = re.compile(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", re.MULTILINE | re.DOTALL)
_DEPENDENCIES = re.compile(r"^dependencies\s*=\s*\[(.*?)\]", re.MULTILINE | re.DOTALL)


@dataclass
class _Node:
    dirs: dict[str, _Node] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    total: int = 0  # files at or below this folder


def build_context(repo: Path, max_chars: int = 6000) -> str:
    """Return a compact, bounded description of the repository for a planner."""
    repo = Path(repo)
    files = _list_files(repo)
    if not files:
        return "Repository map: empty repository, no files yet."
    parts = [f"Repository map: {len(files)} files"]
    languages = _languages(files)
    if languages:
        parts.append(languages)
    manifests = _manifest_lines(repo)
    if manifests:
        parts.append("Manifests:\n" + "\n".join(f"- {line}" for line in manifests))
    readme = _readme(repo)
    if readme:
        parts.append(f"README (first {README_LINES} lines):\n{readme}")
    layout = ["Layout:"]
    _render(_build_tree(files), 0, layout)
    parts.append("\n".join(layout))
    return _fit("\n\n".join(parts), max_chars)


def _fit(text: str, max_chars: int) -> str:
    budget = max(max_chars, 0)
    if len(text) <= budget:
        return text
    marker = f"\n... (truncated to {budget} characters)"
    if budget <= len(marker):
        return text[:budget]
    cut = text[: budget - len(marker)]
    if "\n" in cut:
        cut = cut[: cut.rfind("\n")]
    return cut + marker


def _list_files(repo: Path) -> list[str]:
    files = _git_files(repo)
    if files is None:
        files = _walk_files(repo)
    return sorted(rel for rel in files if ".orchestrator" not in rel.split("/"))


def _git_files(repo: Path) -> list[str] | None:
    """Tracked plus untracked-but-not-ignored files, or None if git cannot answer."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        result = subprocess.run(
            [git, "ls-files", "-co", "--exclude-standard", "-z"],
            cwd=repo,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    raw = result.stdout.decode("utf-8", errors="replace")
    return [rel for rel in raw.split("\0") if rel]


def _walk_files(repo: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        rel_dir = Path(dirpath).relative_to(repo)
        found.extend((rel_dir / name).as_posix() for name in filenames)
    return found


def _build_tree(files: list[str]) -> _Node:
    root = _Node()
    for rel in files:
        *parents, name = rel.split("/")
        node = root
        node.total += 1
        for part in parents:
            node = node.dirs.setdefault(part, _Node())
            node.total += 1
        node.files.append(name)
    return root


def _render(node: _Node, depth: int, lines: list[str]) -> None:
    indent = "  " * depth
    for name in sorted(node.dirs):
        child = node.dirs[name]
        if child.total > COLLAPSE_OVER:
            lines.append(f"{indent}{name}/ ({child.total} files)")
        else:
            lines.append(f"{indent}{name}/")
            _render(child, depth + 1, lines)
    lines.extend(indent + name for name in sorted(node.files))


def _languages(files: list[str]) -> str:
    counts: Counter[str] = Counter()
    for rel in files:
        language = LANGUAGES.get(Path(rel).suffix.lower())
        if language:
            counts[language] += 1
    if not counts:
        return ""
    top = ", ".join(f"{name} ({count} files)" for name, count in counts.most_common(TOP_LANGUAGES))
    return f"Languages: {top}"


def _is_secret(name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatch(lowered, pattern) for pattern in SECRET_PATTERNS)


def _read_text(repo: Path, name: str) -> str | None:
    path = repo / name
    if _is_secret(name) or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _readme(repo: Path) -> str | None:
    try:
        names = [path.name for path in repo.iterdir() if path.is_file()]
    except OSError:
        return None
    candidates = [name for name in names if name.lower() in README_ORDER]
    if not candidates:
        return None
    best = min(candidates, key=lambda name: README_ORDER[name.lower()])
    text = _read_text(repo, best)
    if text is None:
        return None
    return "\n".join(text.splitlines()[:README_LINES])


def _manifest_lines(repo: Path) -> list[str]:
    lines: list[str] = []
    package = _load_json(_read_text(repo, "package.json"))
    if isinstance(package, dict):
        scripts = package.get("scripts")
        if isinstance(scripts, dict) and scripts:
            lines.append(f"package.json scripts: {_join(list(scripts))}")
        deps: list[str] = []
        for key in ("dependencies", "devDependencies"):
            section = package.get(key)
            if isinstance(section, dict):
                deps.extend(section)
        if deps:
            lines.append(f"package.json dependencies: {_join(deps)}")
    pyproject = _read_text(repo, "pyproject.toml")
    if pyproject is not None:
        deps = _python_dependencies(pyproject)
        if deps:
            lines.append(f"pyproject.toml dependencies: {_join(deps)}")
    requirements = _read_text(repo, "requirements.txt")
    if requirements is not None:
        deps = [
            _requirement_name(line)
            for line in requirements.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "-"))
        ]
        deps = [name for name in deps if name]
        if deps:
            lines.append(f"requirements.txt: {_join(deps)}")
    return lines


def _load_json(text: str | None) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _python_dependencies(text: str) -> list[str]:
    """Names from [project] dependencies. Uses tomllib when present, a regex on 3.10."""
    if _tomllib is not None:
        try:
            data = _tomllib.loads(text)
        except ValueError:
            return []
        project = data.get("project")
        specs = project.get("dependencies", []) if isinstance(project, dict) else []
        names = [_requirement_name(spec) for spec in specs if isinstance(spec, str)]
        return [name for name in names if name]
    table = _PROJECT_TABLE.search(text)
    if table is None:
        return []
    array = _DEPENDENCIES.search(table.group(1))
    if array is None:
        return []
    names = [_requirement_name(spec) for spec in _QUOTED.findall(array.group(1))]
    return [name for name in names if name]


def _requirement_name(spec: str) -> str:
    spec = spec.strip()
    if "://" in spec:
        return ""
    match = _REQUIREMENT_NAME.match(spec)
    return match.group(0) if match else ""


def _join(names: list[str]) -> str:
    shown = ", ".join(names[:NAME_LIMIT])
    extra = len(names) - NAME_LIMIT
    return f"{shown} (+{extra} more)" if extra > 0 else shown
