"""Everything the user sees. All model, tool and user text is printed as `Text`, never as markup."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from orchestrator.core.contracts import (
    CheckResult,
    Decision,
    OrchestratorError,
    Run,
    RunStatus,
    Step,
    StepStatus,
)

_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")

_STATUS_STYLE = {
    RunStatus.COMPLETED: "green",
    RunStatus.ACCEPTED: "green",
    RunStatus.FAILED: "red",
    RunStatus.PAUSED: "yellow",
    RunStatus.DISCARDED: "dim",
}


def _can_encode(encoding: str, text: str) -> bool:
    try:
        text.encode(encoding)
    except (UnicodeError, LookupError):
        return False
    return True


class ConsoleUI:
    def __init__(
        self,
        console: Console | None = None,
        *,
        yes: bool = False,
        interactive: bool = True,
        input_func: Callable[[], str] | None = None,
    ) -> None:
        self.console = console or Console(highlight=False)
        self.yes = yes
        self.interactive = interactive
        self.checks: list[str] = []  # what will be run, shown with the plan
        self.review = True
        self.stopped = False  # the user chose to stop, as opposed to pressing Ctrl-C
        self._input = input_func or input
        unicode_ok = _can_encode(self.console.encoding, "✓✗•→")
        self.ok_mark = "✓" if unicode_ok else "OK"
        self.bad_mark = "✗" if unicode_ok else "X"
        self._todo_mark = "•" if unicode_ok else "-"
        self._skip_mark = "-"
        self._spinner_name = "dots" if unicode_ok else "line"
        self._live: Live | None = None
        self._run: Run | None = None
        self._current: int | None = None
        self._activity = ""
        self._since = time.monotonic()
        self._spinner = Spinner(self._spinner_name)

    # ------------------------------------------------------------ output

    def clean(self, value: object) -> str:
        """Strip terminal escapes and replace characters this console cannot show."""
        text = _CONTROL.sub("", str(value).replace("\r\n", "\n"))
        encoding = self.console.encoding
        try:
            return text.encode(encoding, "replace").decode(encoding)
        except LookupError:
            return text.encode("ascii", "replace").decode("ascii")

    def say(self, message: object = "", style: str = "") -> None:
        self.console.print(Text(self.clean(message), style=style))

    def mark(self, ok: bool, message: object) -> None:
        symbol = self.ok_mark if ok else self.bad_mark
        self.console.print(
            Text.assemble((f"  {symbol} ", "green" if ok else "red"), self.clean(message))
        )

    def error(self, error: OrchestratorError) -> None:
        self.close()
        self.say(error.message, "red")
        if error.hint:
            self.say(f"Try: {error.hint}")

    # ------------------------------------------------------------ input

    def ask(self, prompt: str) -> str:
        self.close()  # a running Live display would overwrite the prompt
        self.console.print(Text(self.clean(prompt)), end=" ")
        return self._input().strip()

    def confirm(self, prompt: str, default: bool = False) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        try:
            answer = self.ask(f"{prompt} {suffix}").lower()
        except EOFError:
            return False
        if not answer:
            return default
        return answer in ("y", "yes")

    # ------------------------------------------------------------ live display

    def activity(self, text: str) -> None:
        """Show what is happening now, with a running timer (plain line when not a terminal)."""
        self._activity = text
        self._since = time.monotonic()
        if not self.console.is_terminal or self.console.is_dumb_terminal:
            self.say(f"  {text}...")
            return
        if self._live is None:
            self._live = Live(
                console=self.console,
                get_renderable=self._render,
                transient=True,
                refresh_per_second=8,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self._live.start()
        self._live.refresh()

    def close(self) -> None:
        if self._live is not None:
            live, self._live = self._live, None
            live.stop()

    def _step_line(self, number: int, step: Step) -> Text:
        mark, style = {
            StepStatus.PASSED: (self.ok_mark, "green"),
            StepStatus.FAILED: (self.bad_mark, "red"),
            StepStatus.SKIPPED: (self._skip_mark, "yellow"),
            StepStatus.RUNNING: (">", "cyan"),
            StepStatus.PENDING: (self._todo_mark, "dim"),
        }[step.status]
        if step.id == self._current and step.status == StepStatus.PENDING:
            mark, style = ">", "cyan"
        line = Text.assemble((f" {mark:>2} ", style), f"{number}. {self.clean(step.title)}")
        line.no_wrap = True
        line.overflow = "ellipsis"
        return line

    def _render(self) -> RenderableType:
        lines: list[RenderableType] = []
        if self._run is not None:
            lines = [self._step_line(i, s) for i, s in enumerate(self._run.steps, 1)]
        seconds = int(time.monotonic() - self._since)
        elapsed = f"{seconds // 60}:{seconds % 60:02d}"
        self._spinner.update(
            text=Text(f"{self.clean(self._activity)}  {elapsed}  (Ctrl-C to pause)")
        )
        lines.append(self._spinner)
        return Group(*lines)

    # ------------------------------------------------------------ UI protocol

    def event(
        self, kind: str, run: Run | None = None, step: Step | None = None, **data: Any
    ) -> None:
        try:
            self._event(kind, run, step, data)
        except Exception:  # noqa: BLE001, S110 - progress must never break a run
            pass

    def _event(self, kind: str, run: Run | None, step: Step | None, data: dict[str, Any]) -> None:
        if run is not None:
            self._run = run
        if step is not None:
            self._current = step.id
        if kind == "planning":
            self.activity("Planning (local models can take a few minutes)")
        elif kind == "baseline":
            self.say("Running the checks once before making any change")
        elif kind == "run_started":
            if run is not None:
                self.say(f"Working on branch {run.branch}")
        elif kind == "step_started" and step is not None:
            self.say()
            self.say(f"Step {self._position(step)}: {step.title}", "bold")
        elif kind == "attempt_started":
            self.activity(f"Attempt {data.get('number', 1)}: {data.get('coder', 'coder')} is writing code")
        elif kind == "coder_finished":
            result = data.get("result")
            if result is not None and not result.ok:
                self.mark(False, f"Coder problem: {_first_line(result.error or result.summary)}")
        elif kind == "checks_started":
            commands = data.get("commands") or []
            self.activity(f"Running checks: {', '.join(commands)}" if commands else "Checking the changes")
        elif kind == "checks_finished":
            for check in data.get("results") or []:
                if step is not None:
                    self._check_line(check)
                elif not check.ok:  # no step means this is the run before any change
                    self.say(f"  Already failing before any change: {check.command}", "yellow")
        elif kind == "review_started":
            self.activity("Reviewing the changes")
        elif kind == "review_finished":
            review = data.get("review")
            if review is None or review.approved is None:
                why = f": {review.feedback}" if review is not None and review.feedback else ""
                self.say(f"  Reviewer gave no opinion (this is not an approval){why}", "yellow")
            elif review.approved:
                self.mark(True, "Reviewer approved")
            else:
                self.say(f"  Reviewer concern: {review.feedback}", "yellow")
        elif kind == "attempt_failed":
            self.say(f"  Not good enough yet: {_first_line(data.get('problem', ''))}", "yellow")
        elif kind == "step_passed" and step is not None:
            self.mark(True, f"Step {self._position(step)} done")
            if step.note:
                self.say(f"  Note: {step.note}", "yellow")
        elif kind == "step_skipped" and step is not None:
            note = f": {_first_line(step.note.removeprefix('Skipped: '))}" if step.note else ""
            self.say(f"  Step {self._position(step)} SKIPPED{note}", "yellow")
            self._stash_line(step)
        elif kind == "run_finished":
            self.close()

    def _position(self, step: Step) -> int:
        steps = self._run.steps if self._run else []
        return next((i for i, s in enumerate(steps, 1) if s.id == step.id), step.id)

    def _check_line(self, check: CheckResult) -> None:
        if check.ok:
            self.mark(True, check.command)
        elif check.preexisting:
            self.say(f"  {check.command}: still failing, as it did before this run", "yellow")
        else:
            self.mark(False, f"{check.command} failed")

    # ------------------------------------------------------------ plan

    def show_steps(self, steps: list[Step]) -> None:
        for number, step in enumerate(steps, 1):
            self.say(f"  {number}. {step.title}")
            if step.detail:
                self.say(f"     {step.detail}", "dim")

    def show_checks(self) -> None:
        if self.checks:
            self.say(f"Each step is checked with: {', '.join(self.checks)}")
        else:
            self.say(
                "No test commands found: only Python/JSON syntax is checked, nothing is tested.", "yellow"
            )
        if not self.review:
            self.say("Model review is off.", "yellow")

    def approve_plan(self, run: Run) -> list[Step] | None:
        self.close()
        steps = list(run.steps)
        self.say()
        self.say("Plan", "bold")
        self.show_steps(steps)
        self.say()
        self.show_checks()
        if self.yes:
            return steps
        while True:
            try:
                answer = self.ask("[Enter] start, e edit, q cancel:").lower()
                if answer == "":
                    return steps
                if answer in ("q", "quit", "cancel"):
                    return None
                if answer in ("e", "edit"):
                    steps = self._edit(steps)
            except EOFError:
                return None

    def _edit(self, steps: list[Step]) -> list[Step]:
        steps = [Step(id=s.id, title=s.title, detail=s.detail) for s in steps]
        self.say("Commands: delete N, change N, add, move N M, done")
        while True:
            command, _, rest = self.ask("edit>").partition(" ")
            command, rest = command.lower(), rest.strip()
            numbers = [int(p) for p in rest.split() if p.isdecimal()]
            valid = all(1 <= n <= len(steps) for n in numbers)
            if command == "done":
                if steps:
                    break
                self.say("The plan is empty. Add a step first.", "yellow")
                continue
            if command in ("delete", "del", "d") and len(numbers) == 1 and valid:
                del steps[numbers[0] - 1]
            elif command in ("change", "c") and len(numbers) == 1 and valid:
                title = self.ask("New text:")
                if title:
                    steps[numbers[0] - 1] = Step(id=0, title=title)
            elif command in ("add", "a"):
                title = rest or self.ask("New step:")
                if title:
                    steps.append(Step(id=0, title=title))
            elif command in ("move", "m") and len(numbers) == 2 and valid:
                steps.insert(numbers[1] - 1, steps.pop(numbers[0] - 1))
            else:
                self.say("Use: delete N, change N, add, move N M, done", "yellow")
                continue
            self.show_steps(steps)
        for number, step in enumerate(steps, 1):
            step.id = number
        self.show_steps(steps)
        return steps

    # ------------------------------------------------------------ failures

    def step_failed(self, run: Run, step: Step, problem: str) -> Decision:
        self.close()
        self._run = run
        self.say()
        self.say(f"Step {self._position(step)} did not succeed: {step.title}", "red")
        for line in problem.strip().splitlines()[:8]:
            self.say(f"  {line[:200]}")
        if self.yes:
            if problem.startswith("Nothing changed"):  # the engine's wording for an untouched tree
                self.say("Nothing was changed, so this step is being skipped (--yes).", "yellow")
                return Decision.SKIP
            self.say("Stopping here (--yes never skips a step that changed files).", "yellow")
            return self._stop()
        if not self.interactive:
            return self._stop()
        choices = {
            "r": Decision.RETRY,
            "retry": Decision.RETRY,
            "s": Decision.SKIP,
            "skip": Decision.SKIP,
            "q": Decision.STOP,
            "stop": Decision.STOP,
        }
        while True:
            try:
                answer = self.ask("r retry, s skip this step, q stop:").lower()
            except EOFError:
                return self._stop()
            if answer in choices:
                return self._stop() if choices[answer] == Decision.STOP else choices[answer]

    def _stop(self) -> Decision:
        self.stopped = True
        return Decision.STOP

    # ------------------------------------------------------------ reports

    def summary(self, run: Run, diffstat: str = "") -> None:
        self.close()
        passed = [s for s in run.steps if s.status == StepStatus.PASSED]
        skipped = [s for s in run.steps if s.status == StepStatus.SKIPPED]
        left = len(run.steps) - len(passed) - len(skipped)
        self.say()
        title = "Finished" if run.status == RunStatus.COMPLETED else "Not finished"
        counts = f"{len(passed)} passed, {len(skipped)} skipped"
        if left:
            counts += f", {left} not done"
        self.say(f"{title}: {counts}", "bold green" if run.status == RunStatus.COMPLETED else "bold yellow")
        for step in skipped:
            note = f" ({_first_line(step.note.removeprefix('Skipped: '))})" if step.note else ""
            self.say(f"  Skipped: {step.title}{note}", "yellow")
            self._stash_line(step)
        for step in passed:
            concern = self._concern(step)
            if concern:
                self.say(f"  {step.title}: {concern}", "yellow")
        for check in run.baseline:
            if not check.ok:
                self.say(f"  Was already failing before this run: {check.command}", "yellow")
        ran = (c.command for s in passed for a in s.attempts for c in a.checks)
        if passed and all(command == "syntax check" for command in ran):
            self.say("  Nothing was tested automatically.", "yellow")
        if diffstat.strip():
            self.say()
            self.say("Files changed:")
            self.say(diffstat.rstrip())
        self.say()
        self.say("What to do next:", "bold")
        self.say(f"  (You are on {run.branch}; {run.base_branch} is untouched.)", "dim")
        if run.status == RunStatus.COMPLETED:
            self.say(f"  See the changes:   git diff {run.base_commit[:10]} {run.branch}")
            self.say("  Keep them:         orchestrator accept")
            self.say("  Throw them away:   orchestrator discard")
        else:
            self.say("  Continue:          orchestrator resume")
            self.say("  See the details:   orchestrator show")
            self.say("  Throw it away:     orchestrator discard")

    def _stash_line(self, step: Step) -> None:
        """The last line of a skip note says how to get the dropped changes back."""
        line = step.note.strip().split("\n")[-1]
        if "git stash apply" in line:
            self.say(f"  {line}", "yellow")

    def _concern(self, step: Step) -> str:
        if step.note:
            return step.note
        review = step.attempts[-1].review if step.attempts else None
        if review is None:
            return ""
        if review.approved is None:
            return "the reviewer gave no usable opinion"
        return "" if review.approved else review.feedback

    def show_run(self, run: Run) -> None:
        self.say(run.task, "bold")
        self.say(f"Run {run.id}  [{run.status.value}]", _STATUS_STYLE.get(run.status, ""))
        self.say(f"Branch {run.branch} (from {run.base_branch})")
        for number, step in enumerate(run.steps, 1):
            self.say()
            self.say(f"{number}. {step.title}  [{step.status.value}]")
            if step.note:
                self.say(f"   Note: {step.note}", "yellow")
            for attempt in step.attempts:
                files = ", ".join(attempt.changed_files) or "no files changed"
                self.say(f"   Attempt {attempt.number} ({attempt.coder}): {files}", "dim")
                for check in attempt.checks:
                    self._check_line(check)
                if attempt.problem:
                    self.say(f"   Problem: {attempt.problem.strip()[:600]}", "yellow")

    def history(self, runs: list[Run]) -> None:
        table = Table("Run", "Status", "Steps", "Task")
        for run in runs:
            done = sum(s.status == StepStatus.PASSED for s in run.steps)
            table.add_row(
                Text(self.clean(run.id)),
                Text(run.status.value, style=_STATUS_STYLE.get(run.status, "")),
                Text(f"{done}/{len(run.steps)}"),
                Text(self.clean(_first_line(run.task, 60))),
            )
        self.console.print(table)


def _first_line(text: str, limit: int = 200) -> str:
    lines = text.strip().splitlines()
    return lines[0][:limit] if lines else ""
