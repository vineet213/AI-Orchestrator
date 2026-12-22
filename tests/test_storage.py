from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator import storage
from orchestrator.core.contracts import (
    Attempt,
    CheckResult,
    OrchestratorError,
    Review,
    Run,
    RunStatus,
    Step,
    StepStatus,
)
from orchestrator.storage import JsonRunStore, exclusive_lock


def make_run(run_id: str, task: str = "add a login page", created: str = "2026-01-01T00:00:00+00:00") -> Run:
    return Run(
        id=run_id,
        task=task,
        base_branch="main",
        base_commit="abc123",
        branch=f"orchestrator/{run_id}",
        status=RunStatus.RUNNING,
        steps=[
            Step(
                id=1,
                title="Add form",
                status=StepStatus.PASSED,
                attempts=[
                    Attempt(
                        number=1,
                        coder="builtin",
                        summary="added the form",
                        changed_files=["login.html"],
                        checks=[CheckResult("pytest", True, 0, "ok", preexisting=False)],
                        review=Review(approved=None, feedback="no opinion"),
                    )
                ],
                commit="deadbeef",
            )
        ],
        created_at=created,
    )


def runs_dir(repo: Path) -> Path:
    return repo / ".orchestrator" / "runs"


def test_save_writes_json_file_under_orchestrator_runs(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a"))

    path = runs_dir(tmp_path) / "20260101-1000-a.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["id"] == "20260101-1000-a"
    assert data["status"] == "running"
    assert data["steps"][0]["status"] == "passed"


def test_save_then_load_round_trips_nested_state(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    run = make_run("20260101-1000-a")
    store.save(run)

    loaded = store.load("20260101-1000-a")

    assert loaded.to_dict() == run.to_dict()
    assert loaded.status is RunStatus.RUNNING
    assert loaded.steps[0].attempts[0].review == Review(approved=None, feedback="no opinion")


def test_save_sets_updated_at(tmp_path: Path) -> None:
    run = make_run("20260101-1000-a")
    run.updated_at = "1999-01-01T00:00:00+00:00"
    JsonRunStore(tmp_path).save(run)

    assert run.updated_at != "1999-01-01T00:00:00+00:00"
    assert JsonRunStore(tmp_path).load(run.id).updated_at == run.updated_at


def test_non_ascii_is_written_as_is(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a", task="añadir página de inicio ✓"))

    raw = (runs_dir(tmp_path) / "20260101-1000-a.json").read_text(encoding="utf-8")
    assert "añadir página de inicio ✓" in raw
    assert store.load("20260101-1000-a").task == "añadir página de inicio ✓"


def test_load_accepts_unique_prefix(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-login"))
    store.save(make_run("20260102-0900-billing"))

    assert store.load("20260101").id == "20260101-1000-login"


def test_load_exact_id_wins_over_prefix_ambiguity(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("run"))
    store.save(make_run("run-2"))

    assert store.load("run").id == "run"


def test_load_ambiguous_prefix_lists_candidates(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-login"))
    store.save(make_run("20260101-1100-billing"))

    with pytest.raises(OrchestratorError) as info:
        store.load("20260101")

    assert "matches 2 runs" in info.value.message
    assert "20260101-1000-login" in info.value.message
    assert "orchestrator history" in info.value.hint


def test_load_missing_run_has_hint(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-login"))

    with pytest.raises(OrchestratorError) as info:
        store.load("nope")

    assert "nope" in info.value.message
    assert "orchestrator history" in info.value.hint


def test_load_latest_returns_newest_by_id(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-old"))
    store.save(make_run("20260105-0800-new"))
    store.save(make_run("20260103-1200-mid"))

    assert store.load("latest").id == "20260105-0800-new"


def test_load_latest_without_runs_is_a_friendly_error(tmp_path: Path) -> None:
    with pytest.raises(OrchestratorError) as info:
        JsonRunStore(tmp_path).load("latest")

    assert "No runs" in info.value.message
    assert info.value.hint


@pytest.mark.parametrize("bad_id", ["", "..", "../secret", "a/b", "a\\b", "x..y", "C:evil", "a\x00b"])
def test_invalid_ids_are_rejected_on_load_and_save(tmp_path: Path, bad_id: str) -> None:
    store = JsonRunStore(tmp_path)

    with pytest.raises(OrchestratorError):
        store.load(bad_id)
    with pytest.raises(OrchestratorError):
        store.save(make_run(bad_id))

    assert not runs_dir(tmp_path).exists()


def test_list_is_newest_first_and_skips_bad_files(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a"))
    store.save(make_run("20260103-1000-c"))
    store.save(make_run("20260102-1000-b"))
    folder = runs_dir(tmp_path)
    (folder / "20260104-0000-broken.json").write_text("{not json", encoding="utf-8")
    (folder / "20260104-0100-wrong-shape.json").write_text('{"status": "nope"}', encoding="utf-8")
    (folder / "20260104-0200-list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")

    runs = store.list()

    assert [run.id for run in runs] == ["20260103-1000-c", "20260102-1000-b", "20260101-1000-a"]


def test_list_without_runs_directory_is_empty(tmp_path: Path) -> None:
    assert JsonRunStore(tmp_path).list() == []


def test_unreadable_latest_is_reported_not_skipped(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a"))
    (runs_dir(tmp_path) / "20260109-0000-broken.json").write_text("{", encoding="utf-8")

    with pytest.raises(OrchestratorError) as info:
        store.load("latest")

    assert "20260109-0000-broken.json" in info.value.message


def test_save_leaves_no_temp_files_behind(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a"))
    store.save(make_run("20260101-1000-a", task="changed"))

    assert sorted(p.name for p in runs_dir(tmp_path).iterdir()) == ["20260101-1000-a.json"]
    assert store.load("20260101-1000-a").task == "changed"


def test_save_retries_when_replace_is_briefly_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "REPLACE_DELAY_SECONDS", 0)
    real_replace = storage.os.replace
    calls = {"count": 0}

    def flaky_replace(src: object, dst: object) -> None:
        calls["count"] += 1
        if calls["count"] <= 2:
            raise PermissionError("locked by antivirus")
        real_replace(src, dst)

    monkeypatch.setattr(storage.os, "replace", flaky_replace)
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a"))

    assert calls["count"] == 3
    assert store.load("20260101-1000-a").id == "20260101-1000-a"


def test_failed_save_keeps_previous_state_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(storage, "REPLACE_DELAY_SECONDS", 0)
    store = JsonRunStore(tmp_path)
    store.save(make_run("20260101-1000-a", task="original"))

    def always_locked(src: object, dst: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(storage.os, "replace", always_locked)
    with pytest.raises(OrchestratorError) as info:
        store.save(make_run("20260101-1000-a", task="new"))
    monkeypatch.undo()

    assert info.value.hint
    assert store.load("20260101-1000-a").task == "original"
    assert sorted(p.name for p in runs_dir(tmp_path).iterdir()) == ["20260101-1000-a.json"]


def test_unreadable_run_file_gives_actionable_error(tmp_path: Path) -> None:
    folder = runs_dir(tmp_path)
    folder.mkdir(parents=True)
    (folder / "20260101-1000-a.json").write_text("{", encoding="utf-8")

    with pytest.raises(OrchestratorError) as info:
        JsonRunStore(tmp_path).load("20260101-1000-a")

    assert "unreadable" in info.value.message
    assert info.value.hint


@pytest.mark.parametrize(
    "bad",
    [
        {"branch": "main"},
        {"base_branch": "orchestrator/other"},
        {"base_branch": "--force"},
        {"base_commit": "--output=x"},
        {"id": "../other"},
        {"options": []},
    ],
)
def test_state_that_names_unexpected_branches_is_refused(tmp_path: Path, bad: dict) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("r1"))
    path = runs_dir(tmp_path) / "r1.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **bad}), encoding="utf-8")
    with pytest.raises(OrchestratorError):
        store.load("r1")
    assert store.list() == []


def test_text_that_is_not_valid_unicode_can_be_saved(tmp_path: Path) -> None:
    store = JsonRunStore(tmp_path)
    store.save(make_run("r1", task="bad \ud800"))
    assert store.load("r1").task == "bad ?"


def test_lock_excludes_others_and_dies_with_its_process(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    code = (
        "import sys,time;from pathlib import Path;from orchestrator.storage import exclusive_lock;"
        "lock=exclusive_lock(Path(sys.argv[1]));lock.__enter__();print('held',flush=True);time.sleep(60)"
    )
    holder = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE)
    try:
        assert holder.stdout and holder.stdout.readline().strip() == b"held"
        with pytest.raises(OrchestratorError, match="Another run is active"), exclusive_lock(path):
            pass
    finally:
        holder.kill()
        holder.communicate()
    with exclusive_lock(path):
        pass
    with exclusive_lock(path):
        pass
