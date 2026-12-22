"""Short repo map for the planner: languages, manifests, README head and a compact file tree.

Bounded by max_chars and secret-free: files that may hold secrets are listed by name only,
their contents are never read.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orchestrator.workspace.files import FileRules, list_files

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

COLLAPSE_OVER = 15  # folders with more files than this are shown as "dir/ (N files)"
README_LINES = 40
NAME_LIMIT = 40  # dependency or script names listed per manifest line
TOP_LANGUAGES = 8
SKIP_DIRS = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".orchestrator"}
)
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
    reader = _Reader(repo, files)
    manifests = _manifest_lines(reader)
    if manifests:
        parts.append("Manifests:\n" + "\n".join(f"- {line}" for line in manifests))
    readme = _readme(reader)
    if readme:
        parts.append(f"README (first {README_LINES} lines):\n{readme}")
    layout = ["Layout:"]
    _render(_build_tree(files), 0, layout)
    parts.append("\n".join(layout))
    # A file name that is not valid UTF-8 could not be sent.
    text = "\n\n".join(parts).encode("utf-8", "replace").decode("utf-8")
    return _fit(text, max_chars)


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
    files = list_files(repo)
    if files is None:
        files = _walk_files(repo)
    return sorted(rel for rel in files if ".orchestrator" not in rel.split("/"))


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


class _Reader:
    """Reads files at the root of the repo, but only listed ones that a model may see."""

    def __init__(self, repo: Path, files: list[str]) -> None:
        self.root = repo.resolve()
        self.files = set(files)
        self.rules = FileRules(repo)

    def text(self, name: str) -> str | None:
        path = self.root / name
        if name not in self.files or not self.rules.may_read(name) or not path.is_file():
            return None
        # A link may lead to an ignored file.
        if path.is_symlink() and path.resolve().relative_to(self.root).as_posix() not in self.files:
            return None
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None


def _readme(reader: _Reader) -> str | None:
    candidates = [name for name in reader.files if name.lower() in README_ORDER]
    for name in sorted(candidates, key=lambda name: (README_ORDER[name.lower()], name)):
        text = reader.text(name)
        if text is not None:
            return "\n".join(text.splitlines()[:README_LINES])
    return None


def _manifest_lines(reader: _Reader) -> list[str]:
    lines: list[str] = []
    package = _load_json(reader.text("package.json"))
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
    pyproject = reader.text("pyproject.toml")
    if pyproject is not None:
        deps = _python_dependencies(pyproject)
        if deps:
            lines.append(f"pyproject.toml dependencies: {_join(deps)}")
    requirements = reader.text("requirements.txt")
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
    """Names from [project] dependencies."""
    try:
        project = tomllib.loads(text).get("project")
    except ValueError:
        return []
    specs = project.get("dependencies") if isinstance(project, dict) else None
    names = [_requirement_name(spec) for spec in specs or [] if isinstance(spec, str)]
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
