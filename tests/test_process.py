from __future__ import annotations

import os
import signal
import sys
import threading
import time

import pytest

from orchestrator.process import run_process

PY = sys.executable


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # an unreaped zombie is dead for our purposes
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def gone(pid: int) -> bool:
    for _ in range(50):
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_output_exit_code_and_cwd(tmp_path):
    code = "import os,sys; print(os.getcwd()); print('bad', file=sys.stderr); sys.exit(3)"
    result = run_process([PY, "-c", code], tmp_path, 20)
    assert result.exit_code == 3 and not result.timed_out
    assert os.path.realpath(result.stdout.strip()) == os.path.realpath(tmp_path)
    assert result.stderr == "bad\n"


def test_pwd_variable_matches_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("PWD", "/somewhere/else")
    result = run_process([PY, "-c", "import os; print(os.environ['PWD'])"], tmp_path, 20)
    assert result.stdout.strip() == str(tmp_path)


def test_string_uses_shell(tmp_path):
    assert run_process("echo one && echo two", tmp_path, 20).stdout.split() == ["one", "two"]


def test_stdin_env_and_utf8(tmp_path):
    code = "import os,sys; d=sys.stdin.buffer.read(); sys.stdout.buffer.write(d+os.environ['X_Y'].encode()+b'\\xff')"
    result = run_process([PY, "-c", code], tmp_path, 20, stdin="नमस्ते ", env={"X_Y": "v"})
    assert result.stdout == "नमस्ते v\ufffd"


def test_no_stdin_is_empty(tmp_path):
    assert run_process([PY, "-c", "import sys; print(repr(sys.stdin.read()))"], tmp_path, 20).stdout == "''\n"


def test_large_input_ignored_by_child_and_large_output(tmp_path):
    result = run_process([PY, "-c", "print('x' * 3_000_000)"], tmp_path, 30, stdin="y" * 3_000_000)
    assert result.exit_code == 0 and len(result.stdout) == 3_000_001


def test_missing_executable_and_missing_cwd(tmp_path):
    missing = run_process(["no-such-program-xyz"], tmp_path, 5)
    assert missing.exit_code is None and not missing.timed_out and "no-such-program-xyz" in missing.stderr
    assert run_process([PY, "-c", "1"], tmp_path / "nope", 5).exit_code is None


def test_timeout_keeps_partial_output(tmp_path):
    start = time.monotonic()
    result = run_process([PY, "-u", "-c", "print('early'); import time; time.sleep(60)"], tmp_path, 1.5)
    assert result.timed_out and result.exit_code is None and result.stdout == "early\n"
    assert time.monotonic() - start < 10


@pytest.mark.skipif(os.name == "nt", reason="POSIX process checks")
@pytest.mark.parametrize("own_session", [False, True])
def test_timeout_kills_grandchildren(tmp_path, own_session):
    code = (
        "import subprocess,sys,time;"
        f"p=subprocess.Popen(['sleep','60'],start_new_session={own_session});"
        "print(p.pid,flush=True);time.sleep(60)"
    )
    result = run_process([PY, "-c", code], tmp_path, 1.5)
    assert result.timed_out and gone(int(result.stdout))


@pytest.mark.skipif(os.name == "nt", reason="POSIX process checks")
def test_background_child_holding_the_pipe_does_not_block(tmp_path):
    start = time.monotonic()
    result = run_process("sleep 60 & echo $!", tmp_path, 30)
    assert result.exit_code == 0 and time.monotonic() - start < 10
    assert gone(int(result.stdout))


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
def test_keyboard_interrupt_kills_the_tree_and_propagates(tmp_path):
    pidfile = tmp_path / "pid"
    threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        run_process(f"sleep 60 & echo $! > {pidfile}; wait", tmp_path, 30)
    assert gone(int(pidfile.read_text()))


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
@pytest.mark.parametrize("interrupt", [False, True])
def test_a_stopped_process_may_clean_up_first(tmp_path, interrupt):
    lock = tmp_path / "index.lock"
    code = (
        "import signal,sys,time,pathlib;p=pathlib.Path('index.lock');"
        "signal.signal(signal.SIGTERM,lambda *a:(p.unlink(),sys.exit(1)));p.touch();time.sleep(60)"
    )
    if interrupt:
        threading.Timer(1.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        with pytest.raises(KeyboardInterrupt):
            run_process([PY, "-c", code], tmp_path, 30)
    else:
        assert run_process([PY, "-c", code], tmp_path, 1.5).timed_out
    assert not lock.exists()


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
def test_a_process_that_ignores_the_request_is_killed(tmp_path):
    code = (
        "import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        "print(os.getpid(),flush=True);time.sleep(60)"
    )
    start = time.monotonic()
    result = run_process([PY, "-c", code], tmp_path, 1.5)
    assert result.timed_out and gone(int(result.stdout)) and time.monotonic() - start < 10
