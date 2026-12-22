import io

import pytest
from rich.console import Console

from orchestrator.core.contracts import (
    Attempt,
    CheckResult,
    Decision,
    Review,
    Run,
    RunStatus,
    Step,
    StepStatus,
)
from orchestrator.ui import ConsoleUI


def make_ui(answers=(), *, encoding="utf-8", terminal=False, **kwargs):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors="strict", write_through=True)
    console = Console(file=stream, force_terminal=terminal, width=100, highlight=False)
    replies = iter(answers)

    def reply():
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    ui = ConsoleUI(console, input_func=reply, **kwargs)
    return ui, lambda: raw.getvalue().decode(encoding)


def make_run(*titles, status=RunStatus.PLANNED):
    steps = [Step(id=i, title=t) for i, t in enumerate(titles, 1)]
    return Run("id1", "task", "main", "a" * 40, "orchestrator/id1", status=status, steps=steps)


@pytest.mark.parametrize(("answers", "expected"), [([""], ["a", "b"]), (["q"], None), ([], None)])
def test_approve_plan_start_or_cancel(answers, expected):
    ui, _ = make_ui(answers)
    steps = ui.approve_plan(make_run("a", "b"))
    assert (steps and [s.title for s in steps]) == expected


def test_edit_plan():
    ui, out = make_ui(
        ["e", "delete 9", "delete 2", "change 1", "A!", "add", "d", "move 3 1", "nonsense", "done", ""]
    )
    ui.checks = ["pytest -q"]
    run = make_run("a", "b", "c")
    steps = ui.approve_plan(run)
    assert [(s.id, s.title) for s in steps] == [(1, "d"), (2, "A!"), (3, "c")]
    assert [s.title for s in run.steps] == ["a", "b", "c"]  # the original is untouched
    assert "pytest -q" in out()


def test_empty_plan_cannot_start():
    ui, out = make_ui(["e", "delete 1", "done", "add x", "done", ""])
    assert [s.title for s in ui.approve_plan(make_run("a"))] == ["x"]
    assert "empty" in out()


def test_yes_approves_without_asking():
    ui, out = make_ui(yes=True)
    assert len(ui.approve_plan(make_run("a"))) == 1
    assert "nothing is tested" in out()


def test_step_failed_answers():
    run = make_run("a")
    ui, _ = make_ui(["?", "s"])
    assert ui.step_failed(run, run.steps[0], "boom") == Decision.SKIP
    ui, _ = make_ui([""] * 0)
    assert ui.step_failed(run, run.steps[0], "boom") == Decision.STOP
    ui, _ = make_ui(["r"])
    assert ui.step_failed(run, run.steps[0], "boom") == Decision.RETRY


def test_step_failed_with_yes():
    run = make_run("a")
    step = run.steps[0]
    ui, out = make_ui(yes=True)
    assert ui.step_failed(run, step, "Nothing changed: no edits") == Decision.SKIP
    assert "skipped" in out()
    assert not ui.stopped
    assert ui.step_failed(run, step, "Check failed: pytest") == Decision.STOP
    assert ui.stopped


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "utf-8"])
@pytest.mark.parametrize("terminal", [False, True])
def test_hostile_text_on_any_console(encoding, terminal):
    nasty = "[red]not markup[/] [/oops] :smile: \u2713 \U0001f600 \u65e5 \x1b[2Jx\\"
    ui, out = make_ui(encoding=encoding, terminal=terminal, yes=True)
    run = make_run(nasty, status=RunStatus.COMPLETED)
    step = run.steps[0]
    step.status, step.note = StepStatus.PASSED, nasty
    ui.approve_plan(run)
    for kind, data in [
        ("planning", {}),
        ("attempt_started", {"number": 1, "coder": "builtin"}),
        ("checks_started", {"commands": [nasty]}),
        ("checks_finished", {"results": [CheckResult(nasty, False, 1, nasty)]}),
        ("review_finished", {"review": Review(False, nasty)}),
        ("attempt_failed", {"problem": nasty}),
        ("step_passed", {}),
        ("run_finished", {}),
    ]:
        ui._event(kind, run, step, data)  # not event(): that would swallow failures
        if ui._live:
            ui._live.refresh()
    ui.summary(run, nasty)
    ui.show_run(run)
    ui.history([run])
    text = out()
    assert "[red]not markup[/]" in text
    assert ":smile:" in text
    assert "\x1b[2J" not in text.replace("\x1b[2K", "") or terminal


def test_event_never_raises():
    ui, _ = make_ui()
    ui.event("checks_finished", results=[object()])
    ui.event("something new")


def test_prompt_stops_live_display():
    ui, _ = make_ui([""], terminal=True)
    ui.activity("working")
    assert ui._live is not None
    ui.ask("?")
    assert ui._live is None


def test_summary_is_truthful():
    run = make_run("one", "two", "three", status=RunStatus.PAUSED)
    run.steps[0].status = StepStatus.PASSED
    run.steps[0].attempts = [Attempt(1, review=Review(None))]
    run.steps[1].status = StepStatus.SKIPPED
    run.baseline = [CheckResult("npm test", False, 1, "")]
    ui, out = make_ui()
    ui.summary(run)
    text = out()
    assert "Not finished: 1 passed, 1 skipped, 1 not done" in text
    assert "no usable opinion" in text
    assert "Was already failing before this run: npm test" in text
    assert "Nothing was tested automatically" in text
    assert "orchestrator resume" in text
    assert "orchestrator accept" not in text
