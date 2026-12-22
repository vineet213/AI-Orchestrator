"""Run a subprocess without ever hanging on it or leaving its children behind."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

_WINDOWS = os.name == "nt"
_PIPE_GRACE = 1.0  # seconds to wait for output after the process itself has ended
_TERM_GRACE = 2.0  # seconds to clean up (git removes its lock files) before being killed


@dataclass
class ProcResult:
    exit_code: int | None  # None when it timed out or could not start
    stdout: str
    stderr: str
    timed_out: bool


def run_process(
    command: list[str] | str,
    cwd: str | Path,
    timeout: float,
    stdin: str | None = None,
    env: dict[str, str] | None = None,
) -> ProcResult:
    """Run `command` (a string goes through the shell, a list does not)."""
    shell = isinstance(command, str)
    if not isinstance(command, str):
        # Finds .cmd shims such as npm.cmd, which Windows does not resolve by itself.
        command = [shutil.which(command[0]) or command[0], *command[1:]]
    try:
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            shell=shell,
            # PWD too: some programs, OpenCode among them, trust it over the real directory.
            env={**os.environ, "PWD": os.path.abspath(cwd), **(env or {})},
            stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # A separate group lets us kill the children too, and keeps Ctrl-C for us to handle.
            start_new_session=not _WINDOWS,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    except (OSError, ValueError) as exc:
        return ProcResult(None, "", f"Could not start {_label(command)}: {exc}", False)

    # Threads instead of communicate(): a grandchild that keeps a pipe open would block it.
    out: list[bytes] = []
    err: list[bytes] = []
    readers = [_start(_drain, proc.stdout, out), _start(_drain, proc.stderr, err)]
    if stdin is not None:
        _start(_feed, proc.stdin, stdin.encode("utf-8", "replace"))

    try:
        timed_out = not _wait(proc, timeout)
        if timed_out:
            kill_tree(proc)
        _join(readers)
        if not timed_out and any(t.is_alive() for t in readers):
            kill_tree(proc)  # it ended but left something running in the background
            _join(readers)
    except BaseException:
        kill_tree(proc)
        raise
    return ProcResult(None if timed_out else proc.returncode, _text(out), _text(err), timed_out)


def kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if _WINDOWS:
        _quiet_run(["taskkill", "/T", "/F", "/PID", str(proc.pid)])
    else:
        # Descendants can start their own group, so the group alone is not enough.
        descendants = _descendants(proc.pid)
        try:
            _signal_tree(proc.pid, descendants, signal.SIGTERM)
            _wait(proc, _TERM_GRACE)
        finally:  # even if Ctrl-C is pressed again while waiting
            _signal_tree(proc.pid, [*descendants, *_descendants(proc.pid)], signal.SIGKILL)
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _signal_tree(group: int, others: list[int], number: int) -> None:
    for send, pid in [(os.killpg, group), *((os.kill, pid) for pid in others)]:
        try:
            send(pid, number)
        except (ProcessLookupError, PermissionError):
            pass


def _descendants(root: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for line in _quiet_run(["ps", "-A", "-o", "pid=,ppid="]).splitlines():
        try:
            pid, parent = (int(part) for part in line.split())
        except ValueError:
            continue
        children.setdefault(parent, []).append(pid)
    found: list[int] = []
    queue = [root]
    while queue:
        kids = children.get(queue.pop(), [])
        found += kids
        queue += kids
    return found


def _quiet_run(command: list[str]) -> str:
    try:
        done = subprocess.run(
            command,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.decode("utf-8", "replace")


def _wait(proc: subprocess.Popen[bytes], timeout: float) -> bool:
    """True if it ended in time. Short waits, because on Windows a long one blocks Ctrl-C."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            proc.wait(timeout=max(0.0, min(0.2, remaining)))
            return True
        except subprocess.TimeoutExpired:
            if remaining <= 0:
                return False


def _start(target, *args) -> threading.Thread:
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def _join(threads: list[threading.Thread]) -> None:
    deadline = time.monotonic() + _PIPE_GRACE
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))


def _drain(pipe: IO[bytes], chunks: list[bytes]) -> None:
    with pipe:
        while chunk := pipe.read1(65536):  # type: ignore[attr-defined]
            chunks.append(chunk)


def _feed(pipe: IO[bytes], data: bytes) -> None:
    try:
        with pipe:
            pipe.write(data)
    except OSError:
        pass  # it exited without reading its input


def _text(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", "replace").replace("\r\n", "\n")


def _label(command: list[str] | str) -> str:
    return command if isinstance(command, str) else command[0]
