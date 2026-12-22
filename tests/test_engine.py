from __future__ import annotations

import copy
import re
from collections.abc import Callable
from typing import Any

import pytest

from orchestrator.core.contracts import (
    CheckResult,
    CodeRequest,
    CodeResult,
    Config,
    Decision,
    OrchestratorError,
    Review,
    Run,
    RunStatus,
    Step,
    StepStatus,
)
from orchestrator.core.engine import COMMITTING, Engine, slugify


class Kill(BaseException):
    """Like SIGKILL: no handler in the engine may see it as an ordinary exception."""


class Fuse:
    """Counts every side effect, and raises at the chosen one."""

    def __init__(self) -> None:
        self.count = 0
        self.at: int | None = None
        self.error: Callable[[], BaseException] = Kill

    def tick(self) -> None:
        self.count += 1
        if self.count == self.at:
            raise self.error()


class FakeWorkspace:
    def __init__(self, fuse: Fuse) -> None:
        self.fuse = fuse
        self.commits: dict[str, dict[str, str]] = {"c0": {"README": "hi"}}
        self.messages: dict[str, str] = {}
        self.branches = {"main": "c0"}
        self.branch = "main"
        self.files = {"README": "hi"}
        self.stashes: list[dict[str, str]] = []

    def ensure_ready(self) -> None:
        if not self.is_clean():
            raise OrchestratorError("dirty", "commit first")

    def current_branch(self) -> str:
        return self.branch

    def head(self) -> str:
        return self.branches[self.branch]

    def is_clean(self) -> bool:
        return not self.changed_files()

    def create_branch(self, name: str) -> None:
        self.fuse.tick()
        if name in self.branches:
            raise OrchestratorError("branch exists")
        self.branches[name] = self.head()
        self.branch = name
        self.fuse.tick()

    def checkout(self, name: str) -> None:
        self.fuse.tick()
        if name not in self.branches:
            raise OrchestratorError(f"no branch {name}")
        self.branch = name
        self.files = dict(self.commits[self.head()])
        self.fuse.tick()

    def changed_files(self) -> list[str]:
        old = self.commits[self.head()]
        return [f for f in {*old, *self.files} if old.get(f) != self.files.get(f)]

    def snapshot(self) -> dict[str, str]:
        return {f: self.files.get(f, "deleted") for f in self.changed_files()}

    def diff(self, max_chars: int = 24000, paths: list[str] | None = None) -> str:
        shown = set(self.changed_files()).intersection(paths if paths is not None else self.changed_files())
        return "\n".join(f"{f}: {self.files.get(f)}" for f in sorted(shown))[:max_chars]

    def commit(self, message: str, paths: list[str] | None = None) -> str:
        self.fuse.tick()
        assert self.branch.startswith("orchestrator/")
        assert paths and set(paths) <= set(self.changed_files())
        name = f"c{len(self.commits)}"
        tree = dict(self.commits[self.head()])
        for path in paths:
            tree.pop(path, None)
            if path in self.files:
                tree[path] = self.files[path]
        self.commits[name] = tree
        self.messages[name] = message
        self.branches[self.branch] = name
        self.fuse.tick()
        return name

    def stash_changes(self, message: str) -> str:
        self.fuse.tick()
        self.stashes.append(dict(self.files))
        return f"stash{len(self.stashes)}"

    def reset_changes(self) -> None:
        self.fuse.tick()
        assert self.branch.startswith("orchestrator/")
        self.files = dict(self.commits[self.head()])
        self.fuse.tick()

    def merge_into(self, base: str, branch: str) -> None:
        raise AssertionError("the engine must not merge")

    def delete_branch(self, name: str) -> None:
        raise AssertionError("the engine must not delete branches")


class FakeStore:
    def __init__(self, fuse: Fuse) -> None:
        self.fuse = fuse
        self.data: dict[str, dict[str, Any]] = {}
        self.saves = 0
        self.fail_save: int | None = None

    def save(self, run: Run) -> None:
        self.saves += 1
        if self.saves == self.fail_save:
            raise OSError("disk full")
        self.fuse.tick()
        self.data[run.id] = copy.deepcopy(run.to_dict())
        self.fuse.tick()

    def load(self, run_id: str) -> Run:
        return Run.from_dict(copy.deepcopy(self.data[run_id]))

    def list(self) -> list[Run]:
        return [self.load(i) for i in sorted(self.data, reverse=True)]


class FakePlanner:
    def __init__(self, titles: list[str]) -> None:
        self.titles = titles

    def plan(self, task: str, context: str) -> list[Step]:
        return [Step(id=0, title=t) for t in self.titles]


class FakeCoder:
    """Each script entry is a callable, a CodeResult, or an exception. By default it adds one line
    to a file named after the step, so repeated or lost work shows up in the content."""

    def __init__(self, h: Harness, name: str = "opencode") -> None:
        self.h, self.name = h, name
        self.script: list[Any] = []
        self.requests: list[CodeRequest] = []

    def check(self) -> None: ...

    def run(self, request: CodeRequest) -> CodeResult:
        self.h.fuse.tick()
        self.requests.append(copy.deepcopy(request))
        action = self.script.pop(0) if self.script else self.write
        if isinstance(action, BaseException):
            raise action
        result = action if isinstance(action, CodeResult) else action(request)
        self.h.fuse.tick()
        return result or CodeResult(True, "done")

    def write(self, request: CodeRequest) -> None:
        files = self.h.ws.files
        files[request.step.title] = files.get(request.step.title, "") + "x"


def idle(_: CodeRequest) -> None:
    return None


class FakeReviewer:
    def __init__(self) -> None:
        self.script: list[Any] = []
        self.calls = 0

    def review(self, run: Run, step: Step, diff: str, checks: list[CheckResult]) -> Review:
        self.calls += 1
        assert diff
        action = self.script.pop(0) if self.script else Review(True)
        if isinstance(action, BaseException):
            raise action
        return action


class FakeChecker:
    def __init__(self) -> None:
        self.commands = ["pytest"]
        self.script: list[Any] = []
        self.default: Callable[[], bool] = lambda: True
        self.output = "output"

    def run(self) -> list[CheckResult]:
        ok = self.script.pop(0) if self.script else self.default()
        if isinstance(ok, BaseException):
            raise ok
        return [CheckResult("pytest", ok, 0 if ok else 1, self.output)]


class FakeUI:
    def __init__(self) -> None:
        self.decisions: list[Any] = []
        self.problems: list[str] = []
        self.kinds: list[str] = []
        self.approve: Callable[[Run], list[Step] | None] = lambda run: run.steps

    def approve_plan(self, run: Run) -> list[Step] | None:
        return self.approve(run)

    def step_failed(self, run: Run, step: Step, problem: str) -> Decision:
        self.problems.append(problem)
        decision = self.decisions.pop(0)
        if isinstance(decision, BaseException):
            raise decision
        return decision

    def event(self, kind: str, run: Run | None = None, step: Step | None = None, **data: Any) -> None:
        self.kinds.append(kind)


class Harness:
    def __init__(self, titles: tuple[str, ...] = ("a", "b"), **config: Any) -> None:
        self.fuse = Fuse()
        self.ws = FakeWorkspace(self.fuse)
        self.store = FakeStore(self.fuse)
        self.planner = FakePlanner(list(titles))
        self.coder = FakeCoder(self)
        self.fallback: FakeCoder | None = None
        self.reviewer: FakeReviewer | None = FakeReviewer()
        self.checker = FakeChecker()
        self.ui = FakeUI()
        self.config = Config(**config)

    @property
    def engine(self) -> Engine:
        return Engine(
            self.config, self.ws, self.store, self.planner, self.coder, self.reviewer, self.checker,
            self.ui, fallback_coder=self.fallback, context="map",
        )  # fmt: skip

    def start(self) -> Run:
        return self.engine.start("Add a login page")

    def saved(self) -> Run:
        (run_id,) = self.store.data
        return self.store.load(run_id)

    def resume(self) -> Run:
        return self.engine.resume(self.saved())

    def run_commits(self) -> list[str]:
        return list(self.ws.messages.values())


@pytest.fixture
def h() -> Harness:
    return Harness()


def assert_complete(h: Harness, run: Run, files: dict[str, str] | None = None) -> None:
    assert run.status == RunStatus.COMPLETED
    assert h.saved().to_dict() == run.to_dict()
    assert h.ws.is_clean() and h.ws.branch == run.branch
    assert h.ws.branches["main"] == "c0"
    assert h.ws.files == {"README": "hi", **(files or {"a": "x", "b": "x"})}
    passed = [s for s in run.steps if s.status == StepStatus.PASSED]
    assert [s.commit for s in passed] == list(h.ws.messages)


# ---------------------------------------------------------------- start


def test_happy_path(h: Harness) -> None:
    run = h.start()
    assert_complete(h, run)
    assert re.fullmatch(r"\d{8}-\d{4}-add-a-login-page", run.id)
    assert run.branch == f"orchestrator/{run.id}"
    assert [s.id for s in run.steps] == [1, 2]
    assert [r.done for r in h.coder.requests] == [[], ["a"]]
    assert h.coder.requests[0].context == "map"
    assert h.ui.kinds[-1] == "run_finished"
    message = h.run_commits()[0]
    assert message.splitlines()[0] == "a" and run.id in message and "Step 1 of 2" in message


def test_dirty_tree_is_refused(h: Harness) -> None:
    h.ws.files["mine"] = "work"
    with pytest.raises(OrchestratorError):
        h.start()
    assert h.ws.files["mine"] == "work" and not h.store.data


@pytest.mark.parametrize("where", ["planner", "user"])
def test_empty_plan(h: Harness, where: str) -> None:
    if where == "planner":
        h.planner.titles = []
    else:
        h.ui.approve = lambda run: []
    with pytest.raises(OrchestratorError):
        h.start()
    assert list(h.ws.branches) == ["main"] and not h.store.data


def test_rejected_plan_changes_nothing(h: Harness) -> None:
    h.ui.approve = lambda run: None
    run = h.start()
    assert run.status == RunStatus.DISCARDED
    assert list(h.ws.branches) == ["main"] and not h.store.data and not h.coder.requests


def test_edited_plan_is_renumbered(h: Harness) -> None:
    h.ui.approve = lambda run: [run.steps[1], Step(id=9, title="new")]
    run = h.start()
    assert [(s.id, s.title) for s in run.steps] == [(1, "b"), (2, "new")]


def test_edits_made_while_approving_are_safe(h: Harness) -> None:
    def approve(run: Run) -> list[Step]:
        h.ws.files["mine"] = "work"
        return run.steps

    h.ui.approve = approve
    with pytest.raises(OrchestratorError):
        h.start()
    assert h.ws.branch == "main" and h.ws.files["mine"] == "work"
    del h.ws.files["mine"]
    assert_complete(h, h.resume())


def test_ids_do_not_collide(h: Harness) -> None:
    ids = []
    for _ in range(3):
        ids.append(h.start().id)
        h.ws.checkout("main")
    assert len(set(ids)) == 3


@pytest.mark.parametrize(
    "task, slug",
    [
        ("Add: a/login\\page?.lock", "add-a-login-page-lock"),
        ("Café", "cafe"),
        ("लॉगिन", "task"),
        ("word " * 30, "word-word-word-word-word-word-word-word"),
        ("x" * 90, "x" * 40),
    ],
)
def test_slug(task: str, slug: str) -> None:
    assert slugify(task) == slug


# ---------------------------------------------------------------- attempts


def test_nothing_changed_switches_to_fallback(h: Harness) -> None:
    h.fallback = FakeCoder(h, "builtin")
    h.coder.script = [idle]
    run = h.start()
    assert_complete(h, run)
    first, second = run.steps[0].attempts
    assert "Nothing changed" in first.problem and first.checks == []
    assert (first.coder, second.coder) == ("opencode", "builtin")
    assert h.fallback.requests[0].feedback == first.problem
    assert run.steps[1].attempts[0].coder == "opencode"


def test_nothing_changed_without_fallback_retries_same_coder(h: Harness) -> None:
    h.coder.script = [idle]
    assert [a.coder for a in h.start().steps[0].attempts] == ["opencode", "opencode"]


def test_files_left_by_baseline_do_not_count_as_work(h: Harness) -> None:
    def litter() -> bool:
        h.ws.files["cache"] = "junk"
        return True

    h.checker.default = litter
    h.coder.script = [idle]
    assert "Nothing changed" in h.start().steps[0].attempts[0].problem


def test_coder_error_is_fed_back(h: Harness) -> None:
    h.coder.script = [CodeResult(False, error="tool call broke")]
    run = h.start()
    assert_complete(h, run)
    assert "tool call broke" in h.coder.requests[1].feedback


def test_failed_check_keeps_changes_and_skips_reviewer(h: Harness) -> None:
    h.checker.script = [True, False]
    h.checker.output = "noise" * 5000 + "AssertionError: the end"
    run = h.start()
    assert_complete(h, run, {"a": "xx", "b": "x"})
    first = run.steps[0].attempts[0]
    assert first.review is None and h.reviewer and h.reviewer.calls == 2
    assert "AssertionError: the end" in first.problem and len(first.problem) < 4000
    assert h.coder.requests[1].feedback == first.problem


def test_check_failure_is_remembered_past_an_unverified_attempt(h: Harness) -> None:
    h.checker.script = [True, False]
    h.coder.script = [h.coder.write, CodeResult(False, error="crashed")]
    h.start()
    feedback = h.coder.requests[2].feedback
    assert "crashed" in feedback and "Check failed: pytest" in feedback


def test_preexisting_failure_does_not_block(h: Harness) -> None:
    h.checker.default = lambda: False
    run = h.start()
    assert_complete(h, run)
    assert not run.baseline[0].ok
    assert run.steps[0].attempts[0].checks[0].preexisting


def test_reviewer_rejection_retries(h: Harness) -> None:
    assert h.reviewer
    h.reviewer.script = [Review(False, "handle errors")]
    run = h.start()
    assert h.coder.requests[1].feedback == "handle errors"
    assert run.steps[0].note == "" and run.status == RunStatus.COMPLETED


def test_reviewer_only_objection_passes_with_note(h: Harness) -> None:
    assert h.reviewer
    h.reviewer.script = [Review(False, "ugly")] * 3
    run = h.start()
    assert run.steps[0].status == StepStatus.PASSED and "ugly" in run.steps[0].note
    assert "ugly" in h.run_commits()[0]
    assert not h.ui.problems


def test_unreadable_review_is_recorded(h: Harness) -> None:
    assert h.reviewer
    h.reviewer.script = [Review(None)]
    run = h.start()
    assert "no usable opinion" in run.steps[0].note
    assert run.steps[0].attempts[0].review == Review(None)


def test_review_can_be_disabled() -> None:
    h = Harness(review=False)
    h.reviewer = None
    run = h.start()
    assert_complete(h, run)
    assert run.steps[0].attempts[0].review is None


# ---------------------------------------------------------------- exhausted


def failing_until(h: Harness, coder_calls: int) -> None:
    h.checker.default = lambda: not h.coder.requests or len(h.coder.requests) > coder_calls


def test_retry_gives_a_fresh_round() -> None:
    h = Harness(max_attempts=2)
    failing_until(h, 3)
    h.ui.decisions = [Decision.RETRY]
    run = h.start()
    assert_complete(h, run, {"a": "xxxx", "b": "x"})
    assert [a.number for a in run.steps[0].attempts] == [1, 2, 3, 4]


def test_skip_drops_changes_and_goes_on() -> None:
    h = Harness(max_attempts=2)
    failing_until(h, 2)
    h.ui.decisions = [Decision.SKIP]
    run = h.start()
    assert_complete(h, run, {"b": "x"})
    assert run.steps[0].status == StepStatus.SKIPPED and "Check failed" in run.steps[0].note
    assert h.coder.requests[-1].done == []


def test_stop_keeps_changes_and_can_resume() -> None:
    h = Harness(max_attempts=2)
    failing_until(h, 2)
    h.ui.decisions = [Decision.STOP]
    run = h.start()
    assert run.status == RunStatus.PAUSED and h.saved().status == RunStatus.PAUSED
    assert [s.status for s in run.steps] == [StepStatus.FAILED, StepStatus.PENDING]
    assert h.ws.files["a"] == "xx" and not h.ws.messages
    assert "run_finished" not in h.ui.kinds
    assert_complete(h, h.resume(), {"a": "xxx", "b": "x"})
    assert "Check failed" in h.coder.requests[2].feedback


def test_hand_fixed_leftovers_pass_even_if_the_coder_adds_nothing() -> None:
    h = Harness(max_attempts=1)
    failing_until(h, 1)
    h.ui.decisions = [Decision.STOP]
    h.start()
    h.ws.files["a"] = "fixed"
    h.coder.script = [idle]
    assert_complete(h, h.resume(), {"a": "fixed", "b": "x"})


# ---------------------------------------------------------------- interruptions


@pytest.mark.parametrize("where", ["baseline", "coder", "checks", "reviewer", "prompt"])
def test_ctrl_c_pauses(where: str) -> None:
    h = Harness(max_attempts=1)
    assert h.reviewer
    stop = KeyboardInterrupt()
    if where == "baseline":
        h.checker.script = [stop]
    elif where == "coder":
        h.coder.script = [stop]
    elif where == "checks":
        h.checker.script = [True, stop]
    elif where == "reviewer":
        h.reviewer.script = [stop]
    else:
        h.checker.script = [True, False]
        h.ui.decisions = [stop]
    run = h.start()
    assert run.status == RunStatus.PAUSED and h.saved().to_dict() == run.to_dict()
    assert not any(s.status == StepStatus.RUNNING for s in run.steps)
    if where in ("checks", "reviewer", "prompt"):
        assert h.ws.files["a"] == "x"
    assert h.resume().status == RunStatus.COMPLETED


@pytest.mark.parametrize("error", [OrchestratorError("server died"), ValueError("bug")])
def test_errors_pause_and_propagate(h: Harness, error: Exception) -> None:
    assert h.reviewer
    h.reviewer.script = [error]
    with pytest.raises(type(error)):
        h.start()
    assert h.saved().status == RunStatus.PAUSED and h.ws.files["a"] == "x"
    assert h.resume().status == RunStatus.COMPLETED


def test_broken_ui_events_are_ignored(h: Harness) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("display")

    h.ui.event = boom  # type: ignore[method-assign]
    assert_complete(h, h.start())


# ---------------------------------------------------------------- resume


@pytest.mark.parametrize("status", [RunStatus.COMPLETED, RunStatus.ACCEPTED, RunStatus.DISCARDED])
def test_finished_runs_cannot_resume(h: Harness, status: RunStatus) -> None:
    run = h.start()
    run.status = status
    with pytest.raises(OrchestratorError):
        h.engine.resume(run)


def interrupted_in_step_two(h: Harness) -> None:
    h.coder.script = [h.coder.write, KeyboardInterrupt()]
    h.start()


def test_resume_switches_back_from_another_branch(h: Harness) -> None:
    interrupted_in_step_two(h)
    h.ws.checkout("main")
    assert_complete(h, h.resume())


def test_resume_refuses_to_leave_uncommitted_work(h: Harness) -> None:
    interrupted_in_step_two(h)
    h.ws.checkout("main")
    h.ws.files["mine"] = "work"
    with pytest.raises(OrchestratorError) as error:
        h.resume()
    assert error.value.hint
    assert h.ws.branch == "main" and h.ws.files["mine"] == "work"


def test_resume_reports_a_deleted_branch(h: Harness) -> None:
    interrupted_in_step_two(h)
    h.ws.checkout("main")
    del h.ws.branches[h.saved().branch]
    with pytest.raises(OrchestratorError):
        h.resume()
    assert list(h.ws.branches) == ["main"]


def crash_after_commit(h: Harness) -> None:
    """Die between `git commit` and the save that records it."""
    commit = h.ws.commit

    def dying(message: str, paths: list[str]) -> str:
        commit(message, paths)
        h.ws.commit = commit  # type: ignore[method-assign]
        raise Kill

    h.ws.commit = dying  # type: ignore[method-assign]
    with pytest.raises(Kill):
        h.start()


def test_commit_without_save_is_recognised(h: Harness) -> None:
    crash_after_commit(h)
    assert (h.saved().steps[0].commit or "").startswith(COMMITTING)
    assert_complete(h, h.resume())
    assert len(h.coder.requests) == 2


def test_accepted_work_is_rechecked_not_recoded(h: Harness) -> None:
    commit = h.ws.commit

    def failing(message: str, paths: list[str]) -> str:
        h.ws.commit = commit  # type: ignore[method-assign]
        raise OrchestratorError("index locked")

    h.ws.commit = failing  # type: ignore[method-assign]
    with pytest.raises(OrchestratorError):
        h.start()
    h.checker.script = [False]  # and if the files were broken meanwhile, the coder gets to fix them
    run = h.resume()
    assert_complete(h, run, {"a": "xx", "b": "x"})
    assert "Check failed" in h.coder.requests[1].feedback


# ---------------------------------------------------------------- the user works in the same folder


def user_edits(h: Harness, **files: str) -> Callable[[], bool]:
    """A check during which the user saves some files of their own."""

    def check() -> bool:
        if h.coder.requests:
            h.ws.files.update(files)
        return True

    return check


def test_only_the_coders_files_are_committed(h: Harness) -> None:
    h.checker.default = user_edits(h, mine="idea", README="my words")
    run = h.start()
    assert run.status == RunStatus.COMPLETED
    assert h.ws.commits[h.ws.head()] == {"README": "hi", "a": "x", "b": "x"}
    assert h.ws.files["mine"] == "idea" and h.ws.files["README"] == "my words"
    assert [s.attempts[0].changed_files for s in run.steps] == [["a"], ["b"]]


def test_leftovers_are_not_taken_for_the_coders_work(h: Harness) -> None:
    h.checker.default = user_edits(h, mine="idea")
    h.coder.script = [h.coder.write, idle]
    second = h.start().steps[1]
    assert "Nothing changed" in second.attempts[0].problem and len(second.attempts) == 2


def test_deletions_and_renames_are_committed(h: Harness) -> None:
    def rename(_: CodeRequest) -> None:
        h.ws.files["NEW"] = h.ws.files.pop("README")

    h.coder.script = [rename]
    h.start()
    assert h.ws.commits["c1"] == {"NEW": "hi"} and h.ws.is_clean()


def test_secrets_are_never_committed(h: Harness) -> None:
    def write(request: CodeRequest) -> None:
        h.coder.write(request)
        h.ws.files[".env"] = "KEY=1"

    h.coder.script = [write]
    run = h.start()
    assert run.status == RunStatus.COMPLETED and h.ws.files[".env"] == "KEY=1"
    assert ".env" not in h.ws.commits[h.ws.head()]
    assert ".env" in run.steps[0].note and run.steps[1].note == ""


def test_a_step_that_only_writes_secrets_does_not_pass() -> None:
    h = Harness(("a",), max_attempts=1)
    h.coder.script = [lambda _: h.ws.files.update({".env": "KEY=1"})]
    h.ui.decisions = [Decision.STOP]
    run = h.start()
    assert run.status == RunStatus.PAUSED and "secrets" in h.ui.problems[0] and not h.ws.messages


@pytest.mark.parametrize("during", ["coder", "checks", "review", "prompt"])
def test_switching_branches_mid_run_pauses(during: str) -> None:
    h = Harness(max_attempts=1)

    def switch() -> None:
        h.ws.branch = "main"  # like git, takes uncommitted changes along

    def coder(request: CodeRequest) -> None:
        h.coder.write(request)
        if during == "coder":
            switch()

    def check() -> bool:
        if h.coder.requests and during == "checks":
            switch()
        return not (h.coder.requests and during == "prompt")

    def failed(*args: Any) -> Decision:
        switch()
        return Decision.SKIP

    def review(*args: Any) -> Review:
        if during == "review":
            switch()
        return Review(True)

    assert h.reviewer
    h.coder.script, h.checker.default = [coder], check
    h.reviewer.review = review  # type: ignore[method-assign]
    h.ui.step_failed = failed  # type: ignore[method-assign]
    with pytest.raises(OrchestratorError) as error:
        h.start()
    run = h.saved()
    assert run.branch in error.value.message and f"git switch {run.branch}" in error.value.hint
    assert run.status == RunStatus.PAUSED and h.ws.branches["main"] == "c0" and h.ws.files["a"] == "x"

    h.ws.branch, during = run.branch, ""
    assert_complete(h, h.resume(), {"a": "xx", "b": "x"})


def test_skip_keeps_a_copy() -> None:
    h = Harness(max_attempts=1)
    failing_until(h, 1)

    def failed(*args: Any) -> Decision:
        h.ws.files["mine"] = "idea"
        return Decision.SKIP

    h.ui.step_failed = failed  # type: ignore[method-assign]
    run = h.start()
    assert h.ws.stashes == [{"README": "hi", "a": "x", "mine": "idea"}]
    assert run.steps[0].note.endswith("git stash apply stash1")


def test_skipping_an_idle_step_leaves_the_users_files_alone() -> None:
    h = Harness(max_attempts=1)
    h.checker.default = user_edits(h, mine="idea")
    h.coder.script = [h.coder.write, idle]
    h.ui.decisions = [Decision.SKIP]
    assert h.start().status == RunStatus.COMPLETED
    assert h.ws.files["mine"] == "idea" and not h.ws.stashes


def test_work_from_a_killed_coder_is_still_the_coders(h: Harness) -> None:
    def dies(request: CodeRequest) -> None:
        h.ws.files["a"] = "x"
        raise Kill

    h.coder.script = [dies, idle]
    with pytest.raises(Kill):
        h.start()
    h.ws.files["a"] = "x"
    assert_complete(h, h.resume())


# ---------------------------------------------------------------- input and options


def test_strange_characters_in_a_plan_are_cleaned(h: Harness) -> None:
    h.planner.titles = ["bad\ud800\x00 title\x1b", "\x00"]
    run = h.start()
    assert [s.title for s in run.steps] == ["bad? title", "Step 2"]
    "".join(h.run_commits()).encode()


def test_options_are_saved_and_the_marker_is_not_left_behind(h: Harness) -> None:
    run = h.engine.start("task", {"max_attempts": 5})
    assert run.options == h.saved().options == {"max_attempts": 5}


def test_a_run_cannot_start_from_another_run(h: Harness) -> None:
    h.start()
    with pytest.raises(OrchestratorError) as error:
        h.start()
    assert "accept" in error.value.hint and len(h.store.data) == 1


def test_checks_are_probed_only_after_approval(h: Harness) -> None:
    order: list[str] = []
    h.checker.prepare = lambda: order.append("prepare")  # type: ignore[attr-defined]
    h.checker.default = lambda: not order.append("run")
    h.ui.approve = lambda run: order.append("approve") or run.steps
    h.start()
    assert order[:3] == ["approve", "prepare", "run"]


# ---------------------------------------------------------------- crash everywhere


def scenario() -> Harness:
    """Step a fails once, step b passes, step c is skipped. Work done is judged by content."""
    h = Harness(("a", "b", "c"), max_attempts=2)

    def write(request: CodeRequest) -> None:
        h.ws.files[request.step.title] = "good" if request.feedback else "bad"
        if request.step.title == "b":
            h.ws.files["b"] = "good"

    h.coder.write = write  # type: ignore[method-assign]
    # c never works, whatever the feedback
    h.checker.default = lambda: h.ws.files.get("a") != "bad" and "c" not in h.ws.files
    h.ui.decisions = [Decision.SKIP] * 5
    return h


def finish_and_verify(h: Harness) -> None:
    run = h.resume() if h.store.data else h.start()
    assert_complete(h, run, {"a": "good", "b": "good"})
    assert [s.status.value for s in run.steps] == ["passed", "passed", "skipped"]
    assert [m.splitlines()[0] for m in h.run_commits()] == ["a", "b"]


def _count(attribute: str) -> int:
    h = scenario()
    h.start()
    return h.fuse.count if attribute == "ticks" else h.store.saves


@pytest.mark.parametrize("save", range(1, _count("saves") + 1))
def test_failed_save_then_resume(save: int) -> None:
    h = scenario()
    h.store.fail_save = save
    with pytest.raises(OSError):
        h.start()
    if h.saved().status == RunStatus.COMPLETED:
        pytest.fail("a failed save must not report completion")
    finish_and_verify(h)


@pytest.mark.parametrize("error", [Kill, KeyboardInterrupt])
@pytest.mark.parametrize("tick", range(1, _count("ticks") + 1))
def test_crash_around_every_side_effect_then_resume(tick: int, error: type[BaseException]) -> None:
    h = scenario()
    h.fuse.at, h.fuse.error = tick, error
    if error is Kill:
        with pytest.raises(Kill):
            h.start()
    else:
        assert h.start().status == RunStatus.PAUSED
    if h.store.data and h.saved().status == RunStatus.COMPLETED:
        return  # died just after the final save: nothing left to do
    finish_and_verify(h)


def test_crashing_again_and_again() -> None:
    """Die at the Nth side effect of every session, so resume itself is interrupted too. Commits must
    never repeat; and if a session is long enough for step c's whole round, the run must finish."""
    longest_round = 32
    for gap in range(1, _count("ticks")):
        h = scenario()
        h.ui.decisions *= 20
        for _ in range(60):
            h.fuse.at = h.fuse.count + gap
            try:
                run = h.resume() if h.store.data else h.start()
            except Kill:
                if h.store.data and h.saved().status == RunStatus.COMPLETED:
                    break
                continue
            assert run.status == RunStatus.COMPLETED
            break
        else:
            assert gap < longest_round, f"no progress when dying every {gap} side effects"
            assert [m.splitlines()[0] for m in h.run_commits()] in ([], ["a"], ["a", "b"])
            continue
        assert h.ws.files == {"README": "hi", "a": "good", "b": "good"}
        assert [m.splitlines()[0] for m in h.run_commits()] == ["a", "b"]
