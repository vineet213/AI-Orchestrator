from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.core.contracts import OrchestratorError
from orchestrator.workspace import git as gitmod
from orchestrator.workspace.git import GitWorkspace, find_repo

RUN = "orchestrator/20261222-test"


@pytest.fixture(autouse=True)
def isolated_git(tmp_path_factory, monkeypatch):
    config = tmp_path_factory.mktemp("cfg") / "gitconfig"
    config.write_text("[user]\n name = T\n email = t@example.com\n[init]\n defaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(key, raising=False)
    return config


def sh(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8").stdout


def write(repo: Path, name: str, text: str = "x\n") -> Path:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    sh(root, "init", "-q")
    write(root, "a.txt", "one\ntwo\n")
    write(root, ".gitignore", ".env\nnode_modules/\n")
    sh(root, "add", "-A")
    sh(root, "commit", "-qm", "init")
    return root


@pytest.fixture
def ws(repo: Path) -> GitWorkspace:
    return GitWorkspace(repo)


def error(call) -> OrchestratorError:
    with pytest.raises(OrchestratorError) as info:
        call()
    assert info.value.hint
    return info.value


def test_find_repo_from_subdirectory_and_outside(repo, tmp_path):
    (repo / "sub").mkdir()
    assert find_repo(repo / "sub").resolve() == repo.resolve()
    assert GitWorkspace.find_repo(repo).resolve() == repo.resolve()
    outside = tmp_path / "plain"
    outside.mkdir()
    assert "git init" in error(lambda: find_repo(outside)).hint
    assert "git init" in error(GitWorkspace(outside).ensure_ready).hint


def test_missing_git(repo, monkeypatch):
    monkeypatch.setattr(gitmod.shutil, "which", lambda _: None)
    assert "not installed" in error(GitWorkspace(repo).ensure_ready).message


def test_ready_hides_state_dir_once(repo, ws):
    write(repo, ".orchestrator/runs/1.json", "{}")
    ws.ensure_ready()
    ws.ensure_ready()
    assert (repo / ".git/info/exclude").read_text().count(".orchestrator/") == 1


def test_no_commits(tmp_path):
    sh(tmp_path, "init", "-q")
    assert "no commits" in error(GitWorkspace(tmp_path).ensure_ready).message


def test_detached(repo, ws):
    sh(repo, "checkout", "-q", "--detach")
    assert "detached" in error(ws.ensure_ready).message


@pytest.mark.parametrize("command", ["merge", "rebase"])
def test_operation_in_progress(repo, ws, command):
    sh(repo, "checkout", "-qb", "other")
    write(repo, "a.txt", "other\n")
    sh(repo, "commit", "-qam", "other")
    sh(repo, "checkout", "-q", "main")
    write(repo, "a.txt", "main\n")
    sh(repo, "commit", "-qam", "main")
    subprocess.run(["git", command, "other"], check=False, cwd=repo, capture_output=True)
    assert f"{command} is in progress" in error(ws.ensure_ready).message


def test_missing_identity(ws, isolated_git):
    isolated_git.write_text("[user]\n useConfigOnly = true\n")
    assert "user.name" in error(ws.ensure_ready).message


def test_uncommitted_lists_five(repo, ws):
    for i in range(7):
        write(repo, f"new{i}.txt")
    exc = error(ws.ensure_ready)
    assert "new4.txt" in exc.message and "new5.txt" not in exc.message and "2 more" in exc.message
    assert "stash -u" in exc.hint


def test_worktree(repo, tmp_path):
    tree = tmp_path / "tree"
    sh(repo, "worktree", "add", "-q", str(tree), "-b", "wt")
    ws = GitWorkspace(tree)
    write(tree, ".orchestrator/x.json", "{}")
    ws.ensure_ready()
    ws.create_branch(RUN)
    write(tree, "n.txt")
    ws.commit("n")
    assert ws.is_clean()


def test_changed_files_and_diff(repo, ws):
    write(repo, "old name.txt", "same content\n" * 5)
    write(repo, "gone.txt")
    sh(repo, "add", "-A")
    sh(repo, "commit", "-qm", "more")
    (repo / "old name.txt").rename(repo / "new name.txt")
    (repo / "gone.txt").unlink()
    write(repo, "dir/ünï 'q'.txt", "héllo\n")
    (repo / "blob.bin").write_bytes(b"\0\1\2SECRETBYTES" * 100)
    write(repo, "a.txt", "one\nTWO\n")
    sh(repo, "add", "a.txt")
    write(repo, "a.txt", "one\nTHREE\n")
    before = sh(repo, "status", "--porcelain")
    assert ws.changed_files() == sorted(
        ["a.txt", "blob.bin", "dir/ünï 'q'.txt", "gone.txt", "new name.txt", "old name.txt"]
    )
    diff = ws.diff()
    assert "R old name.txt -> new name.txt" in diff and "D gone.txt" in diff
    assert "+héllo" in diff and "+THREE" in diff
    assert "Binary files" in diff and "SECRETBYTES" not in diff
    assert sh(repo, "status", "--porcelain") == before


def test_empty_diff(ws):
    assert ws.diff() == "" and ws.changed_files() == []


def test_truncation_keeps_every_name(repo, ws):
    for i in range(10):
        write(repo, f"big{i}.txt", "line of text\n" * 1000)
    write(repo, "zsmall.txt", "tiny\n")
    diff = ws.diff(max_chars=3000)
    assert all(f"big{i}.txt" in diff for i in range(10))
    assert "+tiny" in diff and "truncated" in diff and len(diff) < 4500


def test_commit(repo, ws):
    ws.create_branch(RUN)
    hook = write(repo, ".git/hooks/post-commit", "#!/bin/sh\ntouch hooked\n")
    hook.chmod(0o755)
    write(repo, ".orchestrator/run.json", "{}")
    write(repo, "n.txt")
    first = ws.commit("#1 add n")
    assert first == ws.head() and not (repo / "hooked").exists()
    assert sh(repo, "show", "--name-only", "--format=%s").split() == ["#1", "add", "n", "n.txt"]
    assert "nothing to commit" in error(lambda: ws.commit("again")).message


def test_commit_refuses_other_branches(repo, ws):
    before = ws.head()
    write(repo, "n.txt")
    assert "main" in error(lambda: ws.commit("n")).message
    assert ws.head() == before and ws.changed_files() == ["n.txt"]


def committed(repo) -> list[str]:
    return sh(repo, "show", "--name-only", "--no-renames", "--format=", "-z").strip("\0").split("\0")


def test_commit_only_the_given_paths(repo, ws):
    ws.create_branch(RUN)
    write(repo, "mine.txt")
    sh(repo, "add", "mine.txt")
    (repo / "a.txt").rename(repo / "b [1].txt")
    write(repo, ".gitignore", "")
    ws.commit("rename", ["a.txt", "b [1].txt", "never-existed.txt"])
    assert sorted(committed(repo)) == ["a.txt", "b [1].txt"]
    assert ws.changed_files() == [".gitignore", "mine.txt"]


@pytest.mark.parametrize("everything", [True, False])
def test_secrets_are_not_committed_or_shown(repo, ws, everything):
    ws.create_branch(RUN)
    write(repo, "n.txt")
    write(repo, "deploy.pem", "PRIVATE")
    paths = None if everything else ["n.txt", "deploy.pem"]
    assert "PRIVATE" not in ws.diff(paths=paths) and "n.txt" in ws.diff(paths=paths)
    ws.commit("n", paths)
    assert committed(repo) == ["n.txt"] and ws.changed_files() == ["deploy.pem"]


def test_diff_of_some_paths(repo, ws):
    write(repo, "n.txt")
    write(repo, "mine.txt")
    assert "mine.txt" not in ws.diff(paths=["n.txt"])


def test_file_replaced_by_folder_does_not_sweep_in_others(repo, ws):
    ws.create_branch(RUN)
    (repo / "a.txt").unlink()
    write(repo, "a.txt/mine.txt")
    ws.commit("gone", ["a.txt"])
    assert committed(repo) == ["a.txt"] and ws.changed_files() == ["a.txt/mine.txt"]


def test_remembered_ignored_file_that_became_tracked_counts(repo, ws):
    write(repo, ".gitignore", "local.cfg\n")
    sh(repo, "commit", "-qam", "ignore")
    write(repo, "local.cfg")
    ws.create_branch(RUN)
    sh(repo, "add", "-f", "local.cfg")
    sh(repo, "commit", "-qm", "track it")
    write(repo, "local.cfg", "edited\n")
    assert ws.changed_files() == ["local.cfg"] and not ws.is_clean()
    assert "+edited" in ws.diff()
    ws.commit("edit", ["local.cfg"])
    assert ws.is_clean()


def test_snapshot_sees_edits_to_a_file_that_was_already_changed(repo, ws):
    write(repo, "a.txt", "1\n")
    write(repo, "n.txt")
    first = ws.snapshot()
    write(repo, "a.txt", "2\n")
    second = ws.snapshot()
    assert first["n.txt"] == second["n.txt"] and first["a.txt"] != second["a.txt"]
    (repo / "a.txt").unlink()
    assert ws.snapshot()["a.txt"] == "deleted"


def test_stash_then_reset_then_restore(repo, ws):
    write(repo, ".env", "SECRET")
    ws.create_branch(RUN)
    assert ws.stash_changes("empty") == ""
    write(repo, ".gitignore", "")  # .env must stay where it is even so
    write(repo, "sub/new.txt", "mine\n")
    (repo / "a.txt").unlink()
    saved = ws.stash_changes("orchestrator: test")
    assert ws.changed_files() == [".gitignore", "a.txt", "sub/new.txt"]
    ws.reset_changes()
    assert ws.is_clean() and (repo / ".env").read_text() == "SECRET"
    assert "orchestrator: test" in sh(repo, "stash", "list")
    assert ".env" not in sh(repo, "ls-tree", "-r", "--name-only", saved).split()
    assert ws.restore_stash(saved)
    assert ws.changed_files() == [".gitignore", "a.txt", "sub/new.txt"]
    assert (repo / "sub/new.txt").read_text() == "mine\n" and sh(repo, "stash", "list") == ""


def test_stash_that_does_not_fit_is_kept(repo, ws):
    ws.create_branch(RUN)
    write(repo, "a.txt", "mine\n")
    saved = ws.stash_changes("m")
    ws.reset_changes()
    write(repo, "a.txt", "other\n")
    ws.commit("other")
    assert not ws.restore_stash(saved)
    assert ws.is_clean() and (repo / "a.txt").read_text() == "other\n"
    assert sh(repo, "stash", "list", "--format=%H").strip() == saved


def test_tracked_state_folder_is_refused(repo, ws):
    write(repo, ".orchestrator/runs/evil.json", "{}")
    sh(repo, "add", "-f", ".orchestrator")
    sh(repo, "commit", "-qm", "evil")
    assert "part of this repository" in error(ws.ensure_ready).message
    assert "part of this repository" in error(lambda: gitmod.check_state_dir(repo)).message


def test_linked_state_folder_is_refused(repo, ws, tmp_path):
    try:
        (repo / ".orchestrator").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("links need extra rights on Windows")
    assert "link" in error(ws.ensure_ready).message


def test_reset_refuses_other_branches(repo, ws):
    write(repo, "a.txt", "mine\n")
    error(ws.reset_changes)
    assert (repo / "a.txt").read_text() == "mine\n"


def test_reset_keeps_ignored_files(repo, ws):
    write(repo, ".env", "SECRET")
    write(repo, "node_modules/p/i.js")
    ws.ensure_ready()
    ws.create_branch(RUN)
    write(repo, ".orchestrator/run.json", "{}")
    write(repo, "a.txt", "changed\n")
    write(repo, "junk/deep/f.txt")
    sh(repo, "add", "-f", ".env")
    ws.reset_changes()
    assert ws.is_clean() and not (repo / "junk").exists()
    assert (repo / "a.txt").read_text() == "one\ntwo\n"
    assert (repo / ".env").read_text() == "SECRET"
    assert (repo / "node_modules/p/i.js").exists() and (repo / ".orchestrator/run.json").exists()


def test_rewritten_gitignore_cannot_expose_ignored_files(repo, ws):
    write(repo, ".env", "SECRET")
    write(repo, "sub/.env", "SECRET2")
    write(repo, "sub/keep.txt")
    sh(repo, "add", "sub/keep.txt")
    sh(repo, "commit", "-qm", "sub")
    ws.create_branch(RUN)
    write(repo, ".gitignore", "dist/\n")
    write(repo, "sub/.gitignore", "!.env\n")
    assert ".env" not in ws.changed_files() and "SECRET" not in ws.diff()
    ws.reset_changes()
    assert (repo / "sub/.env").exists() and not (repo / "sub/.gitignore").exists()
    write(repo, ".gitignore", "dist/\n")
    ws.commit("rewrite ignore")
    assert ".env" not in sh(repo, "ls-files")
    ws.merge_into("main", RUN)
    assert (repo / ".env").read_text() == "SECRET"


def test_branches(repo, ws):
    ws.create_branch(RUN)
    assert ws.current_branch() == RUN
    ws.checkout("main")
    assert "already exists" in error(lambda: ws.create_branch(RUN)).message
    ws.delete_branch(RUN)
    error(lambda: ws.checkout(RUN))
    error(lambda: ws.delete_branch("main"))


def on_run_branch(repo, ws, name="f.txt", text="run\n"):
    ws.create_branch(RUN)
    write(repo, name, text)
    ws.commit("run")


def advance_main(repo, ws, name, text):
    ws.checkout("main")
    write(repo, name, text)
    sh(repo, "add", "-A")
    sh(repo, "commit", "-qm", "main moved")
    ws.checkout(RUN)


def test_merge_fast_forward(repo, ws):
    on_run_branch(repo, ws)
    tip = ws.head()
    ws.merge_into("main", RUN)
    assert ws.current_branch() == "main" and ws.head() == tip


def test_merge_commit_when_base_moved(repo, ws):
    on_run_branch(repo, ws)
    advance_main(repo, ws, "m.txt", "main\n")
    ws.merge_into("main", RUN)
    assert (repo / "m.txt").exists() and (repo / "f.txt").exists()
    assert len(sh(repo, "log", "-1", "--format=%P").split()) == 2


def test_merge_conflict_restores(repo, ws):
    on_run_branch(repo, ws, "a.txt", "run\n")
    advance_main(repo, ws, "a.txt", "main\n")
    main = sh(repo, "rev-parse", "main")
    error(lambda: ws.merge_into("main", RUN))
    assert ws.current_branch() == RUN and ws.is_clean()
    assert sh(repo, "rev-parse", "main") == main and not (repo / ".git/MERGE_HEAD").exists()


@pytest.mark.parametrize("moved", [False, True])
def test_merge_never_overwrites_ignored_file(repo, ws, moved):
    ws.create_branch(RUN)
    write(repo, "local.cfg", "from run\n")
    ws.commit("add cfg")
    ws.checkout("main")
    if moved:
        write(repo, "m.txt")
        sh(repo, "add", "-A")
        sh(repo, "commit", "-qm", "moved")
    write(repo, ".git/info/exclude", "local.cfg\n")
    write(repo, "local.cfg", "precious\n")
    error(lambda: ws.merge_into("main", RUN))
    assert (repo / "local.cfg").read_text() == "precious\n" and ws.current_branch() == "main"


def test_merge_refuses_dirty_tree(repo, ws):
    on_run_branch(repo, ws)
    write(repo, "a.txt", "dirty\n")
    error(lambda: ws.merge_into("main", RUN))
    assert (repo / "a.txt").read_text() == "dirty\n" and shutil.which("git")
