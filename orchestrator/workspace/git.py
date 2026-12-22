"""Git as the safety net: nothing here may lose work that the user did not ask to drop."""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from orchestrator.core.contracts import OrchestratorError
from orchestrator.process import run_process
from orchestrator.protect import is_secret

_TIMEOUT = 120
_STATE_DIR = ".orchestrator"
_RUN_PREFIX = "orchestrator/"
# Ignored files that existed when the run branch was made. A coder that rewrites .gitignore must
# not get the user's .env committed or deleted, so these stay off limits whatever the rules say.
_PROTECTED_FILE = "orchestrator-protected"


def _git(
    cwd: Path, *args: str, check: bool = True, env: dict[str, str] | None = None
) -> tuple[int | None, str, str]:
    if shutil.which("git") is None:
        raise OrchestratorError("Git is not installed.", "Install Git from https://git-scm.com and retry.")
    result = run_process(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "submodule.recurse=false",
            *args,
        ],
        cwd,
        _TIMEOUT,
        env={"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", **(env or {})},
    )
    if check and result.exit_code != 0:
        if result.timed_out:
            reason = f"timed out after {_TIMEOUT}s"
        else:
            reason = result.stderr.strip() or result.stdout.strip() or f"exit code {result.exit_code}"
        command = next((a for a in args if not a.startswith("-") and "=" not in a), args[0])
        raise OrchestratorError(f"git {command} failed: {reason}", "Fix the problem git reports, then retry.")
    return result.exit_code, result.stdout, result.stderr


def _split(output: str) -> list[str]:
    return [item for item in output.split("\0") if item]


def _listed(path: str, paths: list[str] | None) -> bool:
    return paths is None or path in paths or f"{path}/" in paths  # the slash marks a nested repository


def find_repo(start: Path) -> Path:
    """The top-level folder of the repository containing `start`."""
    code, out, err = _git(Path(start), "rev-parse", "--show-toplevel", check=False)
    if code != 0 or not out.strip():
        if "dubious ownership" in err:
            raise OrchestratorError(
                "Git does not trust this folder because another user owns it.",
                f'Run `git config --global --add safe.directory "{Path(start).resolve()}"`.',
            )
        raise OrchestratorError(
            f"{start} is not inside a git repository.", "Run `git init`, commit your files, then retry."
        )
    return Path(out.strip())


def check_state_dir(root: Path) -> None:
    """Refuse saved runs that came with the repository: they name branches we would delete or merge."""
    state = root / _STATE_DIR
    real = os.path.normcase(os.path.realpath(state))
    if real != os.path.normcase(os.path.join(os.path.realpath(root), _STATE_DIR)):
        raise OrchestratorError(
            f"{_STATE_DIR} is a link to another folder, so it cannot be trusted.",
            f"Delete the link {state}, then retry.",
        )
    if _git(root, "ls-files", "-z", "--", f":(icase){_STATE_DIR}")[1]:
        raise OrchestratorError(
            f"{_STATE_DIR} is part of this repository, so the saved runs in it cannot be trusted.",
            f"Remove it with `git rm -r {_STATE_DIR}`, commit that, then retry.",
        )


class GitWorkspace:
    find_repo = staticmethod(find_repo)

    def __init__(self, repo: Path) -> None:
        self.repo = Path(repo)

    @cached_property
    def root(self) -> Path:
        return find_repo(self.repo)

    def _run(self, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
        return _git(self.root, *args, check=check, env=env)[1]

    def _ok(self, *args: str) -> bool:
        return _git(self.root, *args, check=False)[0] == 0

    def _git_path(self, name: str) -> Path:
        return self.root / self._run("rev-parse", "--git-path", name).strip()

    # ------------------------------------------------------------ state

    def ensure_ready(self, allow_changes: bool = False) -> None:
        check_state_dir(self.root)
        if not self._ok("rev-parse", "--verify", "-q", "HEAD"):
            raise OrchestratorError(
                "This repository has no commits yet.",
                'Run `git add -A` and `git commit -m "Initial commit"`, then retry.',
            )
        for marker, what in (
            ("MERGE_HEAD", "merge"),
            ("rebase-merge", "rebase"),
            ("rebase-apply", "rebase"),
            ("CHERRY_PICK_HEAD", "cherry-pick"),
            ("REVERT_HEAD", "revert"),
        ):
            if self._git_path(marker).exists():
                raise OrchestratorError(
                    f"A {what} is in progress.",
                    f"Finish it or run `git {what} --abort`, then retry.",
                )
        self.current_branch()
        for key in ("name", "email"):
            env_set = all(os.environ.get(f"GIT_{who}_{key.upper()}") for who in ("AUTHOR", "COMMITTER"))
            if not env_set and not self._run("config", f"user.{key}", check=False).strip():
                raise OrchestratorError(
                    f"Git does not know your {key} (user.{key} is not set).",
                    f'Run `git config --global user.{key} "..."`, then retry.',
                )
        self._hide_state_dir()
        dirty = [] if allow_changes else self.changed_files()
        if dirty:
            listed = ", ".join(dirty[:5]) + (f" and {len(dirty) - 5} more" if len(dirty) > 5 else "")
            raise OrchestratorError(
                f"There are uncommitted changes: {listed}",
                "Commit them or run `git stash -u`, then retry.",
            )

    def _hide_state_dir(self) -> None:
        exclude = self._git_path("info/exclude")
        text = exclude.read_text(encoding="utf-8", errors="replace") if exclude.exists() else ""
        entry = f"{_STATE_DIR}/"
        if entry not in text.splitlines():
            exclude.parent.mkdir(parents=True, exist_ok=True)
            newline = "" if not text or text.endswith("\n") else "\n"
            with exclude.open("a", encoding="utf-8") as handle:
                handle.write(f"{newline}{entry}\n")

    def current_branch(self) -> str:
        code, out, _ = _git(self.root, "symbolic-ref", "--short", "-q", "HEAD", check=False)
        if code != 0:
            raise OrchestratorError(
                "HEAD is detached (no branch is checked out).",
                "Run `git switch <branch>` or `git switch -c <new-branch>`, then retry.",
            )
        return out.strip()

    def head(self) -> str:
        return self._run("rev-parse", "HEAD").strip()

    def _protected(self) -> set[str]:
        path = self._git_path(_PROTECTED_FILE)
        if not path.exists():
            return set()
        return set(_split(path.read_text(encoding="utf-8", errors="replace")))

    def _is_state(self, path: str) -> bool:
        return path == _STATE_DIR or path.startswith(f"{_STATE_DIR}/")

    def is_clean(self) -> bool:
        return not self.changed_files()

    def changed_files(self) -> list[str]:
        out = self._run(
            "status",
            "--porcelain",
            "-z",
            "--no-renames",
            "--untracked-files=all",
            "--ignore-submodules=dirty",
        )
        protected = self._protected()
        return sorted(
            {
                e[3:]
                for e in _split(out)
                # Only untracked files are exempt: once tracked, a change to one matters.
                if not self._is_state(e[3:]) and not (e.startswith("??") and e[3:] in protected)
            }
        )

    def snapshot(self) -> dict[str, str]:
        """The changed files and a fingerprint of each, to tell who changed what."""
        return {name: self._fingerprint(self.root / name) for name in self.changed_files()}

    def _fingerprint(self, path: Path) -> str:
        try:
            if path.is_symlink():
                return f"link {os.readlink(path)}"
            if path.is_dir():  # a repository inside this one
                return "repository " + _git(path, "rev-parse", "HEAD", check=False)[1].strip()
            digest = sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(1 << 20):
                    digest.update(chunk)
            return f"{path.stat().st_mode & stat.S_IXUSR} {digest.hexdigest()}"
        except FileNotFoundError:
            return "deleted"
        except OSError as error:
            return f"unreadable {error.errno}"

    # ------------------------------------------------------------ diff

    @contextmanager
    def _scratch_index(self) -> Iterator[dict[str, str]]:
        """An index holding every change, new files too, without touching what the user has staged."""
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "index"
            env = {"GIT_INDEX_FILE": str(index)}
            real = self._git_path("index")
            if real.exists():
                shutil.copy2(real, index)
            else:
                self._run("read-tree", "HEAD", env=env)
            self._run("add", "-A", env=env)
            yield env

    def diff(self, max_chars: int = 24000, paths: list[str] | None = None) -> str:
        """Changes to `paths` (or all). Models read this, so files that look like secrets are left out."""
        with self._scratch_index() as env:
            self._unstage(lambda p: is_secret(p) or not _listed(p, paths), env)
            options = ["diff", "--cached", "-M", "--no-color", "--no-ext-diff", "--no-textconv"]
            status = _split(self._run(*options, "--name-status", "-z", "HEAD", env=env))
            patch = self._run(*options, "--src-prefix=a/", "--dst-prefix=b/", "HEAD", env=env)
        if not status:
            return ""
        lines = ["Changed files:"]
        items = iter(status)
        for code in items:
            path = next(items)
            if code[0] in "RC":
                path = f"{path} -> {next(items)}"
            lines.append(f"  {code[0]} {path}")
        header = "\n".join(lines) + "\n\n"
        return header + _trim(patch, max_chars - len(header))

    # ------------------------------------------------------------ changes

    def _unstage(self, unwanted_too: Callable[[str], bool], env: dict[str, str] | None = None) -> None:
        """Unstage our own files, ignored files that something added, and whatever the caller rejects."""
        protected = self._protected()
        names = ("diff", "--cached", "--name-only", "--no-renames", "-z")
        staged = _split(self._run(*names, "HEAD", env=env))
        new = set(_split(self._run(*names, "--diff-filter=A", "HEAD", env=env)))
        ours = protected & new
        unwanted = [p for p in staged if self._is_state(p) or p in ours or unwanted_too(p)]
        for start in range(0, len(unwanted), 100):  # Windows limits the command line length
            batch = unwanted[start : start + 100]
            self._run("--literal-pathspecs", "reset", "-q", "HEAD", "--", *batch, env=env)

    def _require_run_branch(self, action: str) -> None:
        branch = self.current_branch()
        if not branch.startswith(_RUN_PREFIX):
            raise OrchestratorError(
                f"Refusing to {action} on '{branch}'.",
                f"This only ever happens on {_RUN_PREFIX}* branches. Switch back with `git switch <branch>`.",
            )

    def commit(self, message: str, paths: list[str] | None = None) -> str:
        self._require_run_branch("commit")
        self._run("reset", "-q")  # start from nothing staged, so only `paths` can get in
        if paths is None:
            self._run("add", "-A")
        else:
            wanted = [p for p in self.changed_files() if p in set(paths) and not is_secret(p)]
            for start in range(0, len(wanted), 100):
                self._run("--literal-pathspecs", "add", "-A", "--", *wanted[start : start + 100])
        # Adding a path that turned into a folder adds all of it, hence the second filter.
        self._unstage(lambda p: is_secret(p) or not _listed(p, paths))
        if self._ok("diff", "--cached", "--quiet"):
            raise OrchestratorError("There is nothing to commit.", "The step changed no files.")
        # --no-verify alone still runs prepare-commit-msg and post-commit.
        self._run(
            "-c",
            f"core.hooksPath={os.devnull}",
            "commit",
            "-q",
            "--no-verify",
            "--cleanup=whitespace",
            "-m",
            message.strip() or "orchestrator step",
        )
        return self.head()

    def stash_changes(self, message: str) -> str:
        """Save what `reset_changes` would drop as a git stash. Returns its hash, or "" if there is nothing.

        Show the hash in full: git takes a short one made only of digits for a position in the stash list.

        Built by hand because `git stash -u` would also take away ignored files that a rewritten
        .gitignore no longer covers. The files themselves are not touched."""
        with self._scratch_index() as env:
            nested = {p.rstrip("/") for p in self.changed_files() if p.endswith("/")}  # never dropped
            self._unstage(lambda p: p in nested, env)
            tree = self._run("write-tree", env=env).strip()
        base = self._run("rev-parse", "HEAD^{tree}").strip()
        if tree == base:
            return ""
        head = self.head()
        index = self._run("commit-tree", base, "-p", head, "-m", f"index of {message}").strip()
        saved = self._run("commit-tree", tree, "-p", head, "-p", index, "-m", message).strip()
        self._run("stash", "store", "-q", "-m", message, saved)
        return saved

    def restore_stash(self, saved: str) -> bool:
        """Put stashed changes back into a clean tree. False if they do not fit; the stash then stays."""
        if not self._ok("stash", "apply", "-q", saved):
            self._run("reset", "-q", "--hard", "HEAD")  # only half-applied changes can be here
            return False
        self._run("reset", "-q")
        entries = self._run("stash", "list", "--format=%H").split()
        if saved in entries:
            self._run("stash", "drop", "-q", f"stash@{{{entries.index(saved)}}}")
        return True

    def reset_changes(self) -> None:
        self._require_run_branch("discard changes")
        # Unstage first: `reset --hard` deletes files that are staged but not committed,
        # including an ignored file that something force-added.
        self._run("reset", "-q")
        self._run("reset", "-q", "--hard", "HEAD")
        protected = self._protected()
        done: set[str] = set()
        while True:  # removing a new .gitignore can reveal more new files
            untracked = _split(self._run("ls-files", "-z", "--others", "--exclude-standard"))
            doomed = [
                p
                for p in untracked
                # A trailing slash is a nested repository: leave it alone.
                if p not in done and not p.endswith("/") and not self._is_state(p) and p not in protected
            ]
            if not doomed:
                return
            for name in doomed:
                self._delete(self.root / name)
                done.add(name)

    def _delete(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:  # read-only files on Windows
            path.chmod(stat.S_IWRITE)
            path.unlink()
        parent = path.parent
        while parent != self.root:
            try:
                parent.rmdir()
            except OSError:
                return
            parent = parent.parent

    # ------------------------------------------------------------ branches

    def _exists(self, branch: str) -> bool:
        return self._ok("show-ref", "--verify", "-q", f"refs/heads/{branch}")

    def _require(self, branch: str) -> None:
        if not self._exists(branch):
            raise OrchestratorError(f"Branch '{branch}' does not exist.", "See `git branch` for the list.")

    def create_branch(self, name: str) -> None:
        if self._exists(name):
            raise OrchestratorError(
                f"Branch '{name}' already exists.",
                f"Resume or discard that run, or delete it with `git branch -D {name}`.",
            )
        ignored = self._run("ls-files", "-z", "--others", "--ignored", "--exclude-standard")
        self._run("checkout", "-q", "-b", name)
        self._git_path(_PROTECTED_FILE).write_text(ignored, encoding="utf-8")

    def checkout(self, name: str) -> None:
        self._require(name)
        self._run("checkout", "-q", "--no-overwrite-ignore", name, "--")

    def delete_branch(self, name: str) -> None:
        self._require(name)
        self._run("branch", "-q", "-D", name)

    def merge_into(self, base: str, branch: str) -> None:
        self._require(base)
        self._require(branch)
        if not self.is_clean():
            raise OrchestratorError(
                "Cannot merge while there are uncommitted changes.",
                "Commit them or run `git stash -u`, then retry.",
            )
        original = self.current_branch()
        self.checkout(base)
        try:
            self._merge(base, branch)
        except BaseException:
            if self._git_path("MERGE_HEAD").exists():
                self._run("merge", "--abort", check=False)
            self._run("checkout", "-q", "--no-overwrite-ignore", original, "--", check=False)
            raise

    def _merge(self, base: str, branch: str) -> None:
        # Git only protects ignored files from being overwritten on a fast-forward.
        added = _split(
            self._run("diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", f"HEAD...{branch}")
        )
        tracked = set(_split(self._run("ls-files", "-z")))
        in_the_way = [p for p in added if p not in tracked and os.path.lexists(self.root / p)]
        if in_the_way:
            raise OrchestratorError(
                f"Merging would overwrite untracked files: {', '.join(in_the_way[:5])}",
                "Move those files somewhere else, then accept again.",
            )
        hooks = f"core.hooksPath={os.devnull}"
        if self._ok("-c", hooks, "merge", "-q", "--ff-only", "--no-overwrite-ignore", branch):
            return
        code, out, err = _git(
            self.root,
            "-c",
            hooks,
            "merge",
            "-q",
            "--no-ff",
            "--no-edit",
            "--no-verify",
            "-m",
            f"Merge {branch} into {base}",
            branch,
            check=False,
        )
        if code != 0:
            raise OrchestratorError(
                f"Could not merge {branch} into {base}: {(out + err).strip()}",
                f"Nothing was changed. Merge by hand with `git switch {base}` and `git merge {branch}`.",
            )


def _trim(patch: str, budget: int) -> str:
    """Cut the patch to about `budget` characters, sharing the room between files."""
    if len(patch) <= budget:
        return patch
    parts = [p for p in re.split(r"(?m)^(?=diff --git )", patch) if p]
    limits = [0] * len(parts)
    remaining = max(budget, 0)
    # Smallest first, so short diffs stay whole and their unused share goes to the long ones.
    order = sorted(range(len(parts)), key=lambda i: len(parts[i]))
    for position, i in enumerate(order):
        limits[i] = min(len(parts[i]), remaining // (len(parts) - position))
        remaining -= limits[i]
    out = []
    for part, limit in zip(parts, limits):
        if limit < len(part):
            title = part.split("\n", 1)[0]
            kept = part[:limit] if limit > len(title) else title
            part = f"{kept}\n[... truncated {len(part) - len(kept)} chars ...]\n"
        out.append(part)
    return "".join(out)
