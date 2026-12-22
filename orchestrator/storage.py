"""JSON run store: one file per run under <repo>/.orchestrator/runs/."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from orchestrator.core.contracts import OrchestratorError, Run, now

REPLACE_ATTEMPTS = 6
REPLACE_DELAY_SECONDS = 0.05  # multiplied by the attempt number
FORBIDDEN_ID_CHARS = ("/", "\\", ":", "\x00")
LIST_HINT_LIMIT = 5
RUN_PREFIX = "orchestrator/"


def _check_id(run_id: str) -> None:
    if not run_id or ".." in run_id or any(char in run_id for char in FORBIDDEN_ID_CHARS):
        raise OrchestratorError(
            f"Invalid run id {run_id!r}.",
            hint="Use an id from `orchestrator history`, a unique prefix of one, or 'latest'.",
        )


def _replace_with_retry(src: Path, dst: Path) -> None:
    """os.replace can fail on Windows while antivirus or an indexer holds the file open."""
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_DELAY_SECONDS * attempt)


def _discard(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Hold an operating-system lock on `path`. The system releases it however the process ends."""
    try:
        handle = path.open("a+b")
    except OSError as exc:
        raise OrchestratorError(
            f"Could not open the lock file {path}: {exc.strerror or exc}", hint="Check that it is writable."
        ) from exc
    with handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise OrchestratorError(
                "Another run is active in this folder.",
                hint="Wait for it to finish, or stop it with Ctrl-C in its terminal, then retry.",
            ) from exc
        except OSError as exc:
            raise OrchestratorError(
                f"Could not lock {path}: {exc.strerror or exc}",
                hint="Move the project to a local disk; this one does not support file locks.",
            ) from exc
        yield  # closing the file releases the lock


def _validate(run: Run, name: str) -> None:
    """These values end up in git commands that delete, merge and reset."""
    if (
        run.id != name
        or not run.branch.startswith(RUN_PREFIX)
        or run.base_branch.startswith((RUN_PREFIX, "-"))
        or run.base_commit.startswith("-")
        or not isinstance(run.options, dict)
    ):
        raise ValueError("unexpected branch, commit or id")


class JsonRunStore:
    """Implements the RunStore protocol from core.contracts."""

    def __init__(self, repo: Path) -> None:
        self._dir = Path(repo) / ".orchestrator" / "runs"

    def save(self, run: Run) -> None:
        _check_id(run.id)
        run.updated_at = now()
        text = json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n"
        path = self._path(run.id)
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=self._dir, prefix=f".{run.id}.", suffix=".tmp")
        except OSError as exc:
            raise OrchestratorError(
                f"Could not save run {run.id}: {exc.strerror or exc}",
                hint=f"Check that {self._dir} is writable.",
            ) from exc
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(tmp, path)
        except OSError as exc:
            _discard(tmp)
            raise OrchestratorError(
                f"Could not save run {run.id}: {exc.strerror or exc}",
                hint="Another program may be locking the file (antivirus, an editor). Try again.",
            ) from exc
        except BaseException:
            _discard(tmp)
            raise

    def load(self, run_id: str) -> Run:
        if run_id == "latest":
            ids = self._ids()
            if not ids:
                raise OrchestratorError(
                    "No runs found in this repository.",
                    hint='Start one with `orchestrator "your task"`.',
                )
            return self._read(self._path(ids[0]))
        _check_id(run_id)
        exact = self._path(run_id)
        if exact.is_file():
            return self._read(exact)
        matches = [found for found in self._ids() if found.startswith(run_id)]
        if not matches:
            raise OrchestratorError(
                f"No run matches {run_id!r}.",
                hint="Run `orchestrator history` to see the saved runs.",
            )
        if len(matches) > 1:
            shown = ", ".join(matches[:LIST_HINT_LIMIT])
            more = " ..." if len(matches) > LIST_HINT_LIMIT else ""
            raise OrchestratorError(
                f"{run_id!r} matches {len(matches)} runs: {shown}{more}",
                hint="Use a longer prefix, or run `orchestrator history` to see all runs.",
            )
        return self._read(self._path(matches[0]))

    def list(self) -> list[Run]:
        runs: list[Run] = []
        for run_id in self._ids():
            try:
                runs.append(self._read(self._path(run_id)))
            except OrchestratorError:
                continue
        return runs

    def _path(self, run_id: str) -> Path:
        return self._dir / f"{run_id}.json"

    def _ids(self) -> list[str]:
        """Run ids from file names, newest first. Ids are sortable by design."""
        if not self._dir.is_dir():
            return []
        ids = [path.stem for path in self._dir.glob("*.json") if path.is_file()]
        return sorted(ids, reverse=True)

    def _read(self, path: Path) -> Run:
        try:
            run = Run.from_dict(json.loads(path.read_text(encoding="utf-8")))
            _validate(run, path.stem)
            return run
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise OrchestratorError(
                f"Run file {path.name} is unreadable ({type(exc).__name__}).",
                hint=f"Move {path} out of the way, then run `orchestrator history`.",
            ) from exc
