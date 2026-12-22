"""Which files a model may read or change. The name rules are in `orchestrator.protect`; this adds
what only the disk and git know: links, ignored files, and copies under another name."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import cached_property
from pathlib import Path

from orchestrator.protect import is_protected

_TIMEOUT = 60
_SKIP_DIRS = {".git", ".orchestrator", "node_modules"}
# Written by GitWorkspace.create_branch: what git ignored when the run began. A model can rewrite
# .gitignore, and those files must not become fair game when it does.
_IGNORED_AT_START = "orchestrator-protected"


def _git(repo: Path, *args: str) -> bytes | None:
    """Raw output, because file names need not be UTF-8. None if git cannot answer."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        done = subprocess.run(
            [git, *args],
            cwd=repo,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=_TIMEOUT,
            check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _names(output: bytes | None) -> list[str]:
    return [os.fsdecode(name) for name in (output or b"").split(b"\0") if name]


def list_files(repo: Path) -> list[str] | None:
    """Tracked and new files, without ignored ones. None if git cannot answer."""
    output = _git(repo, "ls-files", "-co", "--exclude-standard", "-z")
    return None if output is None else _names(output)


def ignored_paths(repo: Path) -> list[str]:
    """What git ignores, nearest first. A folder that is ignored as a whole is one entry with a slash."""
    output = _git(repo, "ls-files", "-oi", "--directory", "--exclude-standard", "-z")
    names = [name for name in _names(output) if not name.endswith("__pycache__/")]
    return sorted(names, key=lambda name: (name.count("/"), name))


def is_text_name(path: str) -> bool:
    """False for names that are not valid UTF-8; those cannot be sent or matched reliably."""
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class FileRules:
    """Answers are per call; only slow lookups are kept, so make a new one for each model reply."""

    def __init__(self, repo: Path) -> None:
        self.root = Path(repo).resolve()

    def may_read(self, path: str) -> bool:
        """Whether the content of `path`, relative to the repo, may go into a prompt."""
        if not is_text_name(path) or is_protected(path):
            return False
        try:
            real = (self.root / path).resolve()
            inside = real.relative_to(self.root).as_posix()
        except (ValueError, OSError, RuntimeError):
            return False
        return not is_protected(inside) and not self._was_ignored(inside) and not self._is_copy(real)

    def refusal(self, inside: str, real: Path) -> str:
        """Why the resolved file must not be changed, or an empty string."""
        if is_protected(inside) or self._is_copy(real):
            return "this file is protected. Leave it out of your answer"
        if os.path.lexists(real) and not real.is_dir() and not self._can_restore(inside, real):
            return "git ignores this file and could not bring it back. Leave it out of your answer"
        return ""

    def _can_restore(self, inside: str, real: Path) -> bool:
        if self._was_ignored(inside):
            return False
        # icase, because on Windows and macOS the model's spelling may differ from git's.
        output = _git(
            self.root, "ls-files", "-co", "--exclude-standard", "-z", "--", f":(literal,icase){inside}"
        )
        if output is None:
            return not (self.root / ".git").exists()  # without git there is nothing to ask
        return any(name == inside or _same_file(self.root / name, real) for name in _names(output))

    @cached_property
    def _ignored_at_start(self) -> list[str]:
        where = _git(self.root, "rev-parse", "--git-path", _IGNORED_AT_START)
        try:
            return _names((self.root / os.fsdecode(where.rstrip(b"\r\n"))).read_bytes()) if where else []
        except OSError:
            return []

    def _was_ignored(self, inside: str) -> bool:
        path = inside.lower()
        files, folders = self._ignored_lower
        return path in files or path.startswith(folders)

    @cached_property
    def _ignored_lower(self) -> tuple[set[str], tuple[str, ...]]:
        names = {name.lower() for name in self._ignored_at_start}
        return names, tuple(name for name in names if name.endswith("/"))  # nested repositories

    def _is_copy(self, real: Path) -> bool:
        """Whether this is a second name (hard link) of a protected or ignored file."""
        try:
            info = real.stat()
        except OSError:
            return False
        return info.st_nlink > 1 and (info.st_dev, info.st_ino) in self._protected_ids

    @cached_property
    def _protected_ids(self) -> set[tuple[int, int]]:
        ignored = _names(_git(self.root, "ls-files", "-oi", "--exclude-standard", "-z"))
        ids = set()
        for name in [*protected_files(self.root), *ignored, *self._ignored_at_start]:
            try:
                info = (self.root / name).stat()
            except OSError:
                continue
            ids.add((info.st_dev, info.st_ino))
        return ids


def protected_files(root: Path) -> list[str]:
    """Protected files that exist, ignored or not, outside git's own folder and node_modules."""
    found = []
    for folder, folders, names in os.walk(root):
        folders[:] = [f for f in folders if f not in _SKIP_DIRS]
        for name in names:
            path = Path(folder, name).relative_to(root).as_posix()
            if is_protected(path):
                found.append(path)
    return found


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False
