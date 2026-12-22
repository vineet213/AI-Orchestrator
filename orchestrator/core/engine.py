"""The run loop: plan, then code, check, review and commit each step.

Crash safety rests on three habits:
* state is saved after every transition, and an attempt is saved before its coder runs;
* the run branch is created only after the baseline is saved, so an existing branch implies a baseline;
* just before committing, `step.commit` is saved as `COMMITTING + <parent hash>`. If a resume finds that
  marker and HEAD has moved, the commit happened and only the final save was lost.

The user may be working in the same folder. Files are compared before and after each coder pass, and only
those the coder changed are committed; anything else stays in the working tree, uncommitted.
"""

from __future__ import annotations

import re
import unicodedata
from contextlib import suppress
from datetime import datetime
from typing import Any

from orchestrator.core.contracts import (
    UI,
    Attempt,
    CheckResult,
    CheckRunner,
    Coder,
    CodeRequest,
    CodeResult,
    Config,
    Decision,
    OrchestratorError,
    Review,
    Run,
    RunStatus,
    RunStore,
    Step,
    StepStatus,
    Workspace,
    now,
)
from orchestrator.protect import is_secret

COMMITTING = "committing-after:"
RESUMABLE = {RunStatus.PAUSED, RunStatus.FAILED, RunStatus.RUNNING, RunStatus.PLANNED}
FINISHED = {StepStatus.PASSED, StepStatus.SKIPPED}
OUTPUT_TAIL = 3000
RUN_PREFIX = "orchestrator/"
# Key in `Run.options` for the files as they were before the coder pass in progress. Saved, so that after a
# crash we still know what the coder changed. The other options are command-line overrides.
BEFORE = "_before"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def slugify(text: str, limit: int = 40) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    if len(slug) > limit:
        cut = slug[: limit + 1]
        slug = cut.rsplit("-", 1)[0] if "-" in cut else slug[:limit]
    return slug or "task"


class Engine:
    def __init__(
        self,
        config: Config,
        workspace: Workspace,
        store: RunStore,
        planner: Any,
        coder: Coder,
        reviewer: Any | None,
        checker: CheckRunner,
        ui: UI,
        fallback_coder: Coder | None = None,
        context: str = "",
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.store = store
        self.planner = planner
        self.coder = coder
        self.reviewer = reviewer if config.review else None
        self.checker = checker
        self.ui = ui
        self.fallback_coder = fallback_coder
        self.context = context

    # ------------------------------------------------------------ entry points

    def start(self, task: str, options: dict[str, Any] | None = None) -> Run:
        self.workspace.ensure_ready()
        task = _clean(task)
        base_branch, base_commit = self.workspace.current_branch(), self.workspace.head()
        if base_branch.startswith(RUN_PREFIX):
            raise OrchestratorError(
                f"You are on {base_branch}, which belongs to an earlier run.",
                "Run `orchestrator accept` or `orchestrator discard`, or `git switch` to your own branch.",
            )
        self._event("planning")
        steps = self.planner.plan(task, self.context)
        if not steps:
            raise _empty_plan()
        _clean_steps(steps)

        run_id = self._new_id(task)
        run = Run(
            id=run_id,
            task=task,
            base_branch=base_branch,
            base_commit=base_commit,
            branch=f"{RUN_PREFIX}{run_id}",
            steps=steps,
            options=dict(options or {}),
        )
        approved = self.ui.approve_plan(run)
        if approved is None:
            run.status = RunStatus.DISCARDED
            return run
        if not approved:
            raise _empty_plan()
        run.steps = list(approved)
        for number, step in enumerate(run.steps, 1):
            step.id = number
        _clean_steps(run.steps)  # again, since the user may have typed new ones
        return self._drive(run, fresh=True)

    def resume(self, run: Run) -> Run:
        if run.status not in RESUMABLE:
            raise OrchestratorError(
                f"Run {run.id} is {run.status.value}, so there is nothing to resume.",
                "Start a new run, or use `orchestrator history` to find an unfinished one.",
            )
        return self._drive(run, fresh=False)

    def _drive(self, run: Run, fresh: bool) -> Run:
        try:
            if fresh:
                self._save(run)
            if fresh or not self._enter_branch(run):
                self._create_branch(run)
            else:
                self._prepare_checks()
            run.status = RunStatus.RUNNING
            self._save(run)
            self._event("run_started", run)
            self._execute(run)
        except KeyboardInterrupt:
            self._pause(run)
        except Exception:
            # The original error matters more, and the last saved state is still resumable.
            with suppress(Exception):
                self._pause(run)
            raise
        return run

    # ------------------------------------------------------------ branch

    def _enter_branch(self, run: Run) -> bool:
        """Get onto an existing run branch. False means it was never created."""
        if self.workspace.current_branch() == run.branch:
            return True
        self._require_clean(run, f"If they belong to this run, `git switch {run.branch}` takes them along. ")
        try:
            self.workspace.checkout(run.branch)
        except OrchestratorError as error:
            if any(step.attempts for step in run.steps):
                raise OrchestratorError(
                    f"Could not switch to {run.branch}, which holds this run's work: {error.message}",
                    error.hint or "If the branch was deleted, start a new run.",
                ) from error
            return False
        return True

    def _create_branch(self, run: Run) -> None:
        self._require_clean(run)
        if self.workspace.current_branch() != run.base_branch:
            self.workspace.checkout(run.base_branch)
        run.base_commit = self.workspace.head()
        self._prepare_checks()
        self._event("baseline", run)
        run.baseline = self._run_checks(run)
        self._save(run)
        self.workspace.create_branch(run.branch)

    def _prepare_checks(self) -> None:
        """Let the checker probe the project. That runs the repo's code, so only after approval."""
        prepare = getattr(self.checker, "prepare", None)
        if prepare is not None:
            prepare()

    def _require_branch(self, run: Run) -> None:
        """The user may switch branches at any moment; nothing may be changed on the wrong one."""
        branch = self.workspace.current_branch()
        if branch != run.branch:
            raise OrchestratorError(
                f"The branch was changed from {run.branch} to {branch} during the run, so it was paused.",
                f"Run `git switch {run.branch}`, then `orchestrator resume {run.id}`.",
            )

    def _require_clean(self, run: Run, advice: str = "") -> None:
        if not self.workspace.is_clean():
            raise OrchestratorError(
                f"There are uncommitted changes on {self.workspace.current_branch()}.",
                f"{advice}Commit or stash them, then run `orchestrator resume {run.id}`.",
            )

    # ------------------------------------------------------------ steps

    def _execute(self, run: Run) -> None:
        for step in run.steps:
            if step.status in FINISHED:
                continue
            if not self._run_step(run, step):
                run.status = RunStatus.PAUSED
                self._save(run)
                return
        run.status = RunStatus.COMPLETED
        self._save(run)
        self._event("run_finished", run)

    def _run_step(self, run: Run, step: Step) -> bool:
        """Work on one step until it passes or is skipped. False means the user chose to stop."""
        step.status = StepStatus.RUNNING
        if BEFORE in run.options:  # the last session died while the coder was working
            self._record_changes(run, step)
        if self._recover_commit(run, step):
            return True
        self._save(run)
        self._event("step_started", run, step)

        coder = self.coder
        while True:
            for _ in range(max(1, self.config.max_attempts)):
                attempt, idle = self._attempt(run, step, coder)
                if not attempt.problem:
                    unread = attempt.review is not None and attempt.review.approved is None
                    self._commit(run, step, "The reviewer gave no usable opinion." if unread else "")
                    return True
                if idle and self.fallback_coder is not None:
                    coder = self.fallback_coder

            # Only a rejected review sets both: failed checks skip the reviewer.
            if attempt.review is not None and attempt.review.approved is False:
                self._commit(run, step, f"Unresolved reviewer concern: {attempt.problem}")
                return True

            step.status = StepStatus.FAILED
            self._save(run)
            decision = self.ui.step_failed(run, step, attempt.problem)
            if decision == Decision.SKIP:
                step.note = f"Skipped: {attempt.problem}" + self._drop_changes(run, step)
                step.status = StepStatus.SKIPPED
                self._save(run)
                self._event("step_skipped", run, step)
                return True
            if decision != Decision.RETRY:
                return False
            step.status = StepStatus.RUNNING
            self._save(run)

    def _drop_changes(self, run: Run, step: Step) -> str:
        """Undo a skipped step, keeping a copy: the user may have been editing too."""
        if not self._step_files(step):
            return ""
        self._require_branch(run)
        saved = self.workspace.stash_changes(f"orchestrator: skipped step {step.id} of {run.id}")
        self.workspace.reset_changes()
        return f"\nChanges were set aside. Get them back with: git stash apply {saved}" if saved else ""

    def _attempt(self, run: Run, step: Step, coder: Coder) -> tuple[Attempt, bool]:
        """One coder pass plus verification. The flag says the coder left the files untouched."""
        self._require_branch(run)
        request = CodeRequest(
            task=run.task,
            step=step,
            done=[s.title for s in run.steps if s.status == StepStatus.PASSED],
            context=self.context,
            feedback=_feedback(step),
        )
        attempt = Attempt(number=len(step.attempts) + 1, coder=coder.name)
        step.attempts.append(attempt)
        run.options[BEFORE] = self.workspace.snapshot()
        self._save(run)
        self._event("attempt_started", run, step, number=attempt.number, coder=coder.name)

        try:
            result = coder.run(request)
        except BaseException:
            with suppress(Exception):
                self._record_changes(run, step)
            raise
        self._record_changes(run, step)
        attempt.summary = result.summary
        self._save(run)
        self._event("coder_finished", run, step, result=result)

        attempt.problem = self._verify(run, step, attempt, result)
        self._save(run)
        if attempt.problem:
            self._event("attempt_failed", run, step, problem=attempt.problem)
        return attempt, not attempt.changed_files

    def _record_changes(self, run: Run, step: Step) -> None:
        """Note which files differ from before the coder pass: those are the coder's."""
        before, after = run.options.pop(BEFORE), self.workspace.snapshot()
        if step.attempts:
            step.attempts[-1].changed_files = sorted(
                name for name in {*before, *after} if before.get(name) != after.get(name)
            )

    def _step_files(self, step: Step) -> list[str]:
        """The coder's uncommitted work on this step, over all its attempts."""
        touched = {name for attempt in step.attempts for name in attempt.changed_files}
        return sorted(touched.intersection(self.workspace.changed_files()))

    def _verify(self, run: Run, step: Step, attempt: Attempt, result: CodeResult) -> str:
        """Return why the attempt is not good enough, or an empty string."""
        if not result.ok:
            return f"The coder failed: {result.error or result.summary or 'no reason given'}"
        self._require_branch(run)
        files = self._step_files(step)
        if not files:
            return "Nothing changed: the coder finished without editing any file."
        if all(is_secret(name) for name in files):
            return f"Only files that look like secrets changed; those are never committed: {', '.join(files)}"

        diff = self.workspace.diff(paths=files)  # taken before the checks, which may leave files behind
        attempt.checks = self._run_checks(run, step)
        self._save(run)
        problem = _check_problem(attempt.checks)
        if problem or self.reviewer is None:
            return problem

        self._event("review_started", run, step)
        review: Review = self.reviewer.review(run, step, diff, attempt.checks)
        attempt.review = review
        self._event("review_finished", run, step, review=review)
        if review.approved is False:
            return review.feedback.strip() or "The reviewer rejected the change without saying why."
        return ""

    def _run_checks(self, run: Run, step: Step | None = None) -> list[CheckResult]:
        if step is not None:
            self._require_branch(run)
        self._event("checks_started", run, step, commands=list(self.checker.commands))
        results = self.checker.run()
        if step is not None:
            known = {check.command for check in run.baseline if not check.ok}
            for check in results:
                check.preexisting = not check.ok and check.command in known
        self._event("checks_finished", run, step, results=results)
        return results

    # ------------------------------------------------------------ commit

    def _commit(self, run: Run, step: Step, note: str) -> None:
        self._require_branch(run)
        files = self._step_files(step)
        secret = ", ".join(name for name in files if is_secret(name))
        warning = f"Not committed, because it looks like it holds secrets: {secret}" if secret else ""
        step.note = note if warning in note else f"{note}\n{warning}".strip()
        step.commit = COMMITTING + self.workspace.head()
        self._save(run)
        paths = [name for name in files if not is_secret(name)]
        self._mark_passed(run, step, self.workspace.commit(_commit_message(run, step), paths))

    def _mark_passed(self, run: Run, step: Step, commit: str) -> None:
        step.commit = commit
        step.status = StepStatus.PASSED
        self._save(run)
        self._event("step_passed", run, step)

    def _recover_commit(self, run: Run, step: Step) -> bool:
        """Finish a step that was interrupted around its commit. True if it is now passed."""
        if not (step.commit or "").startswith(COMMITTING):
            return False
        parent = (step.commit or "")[len(COMMITTING) :]
        head = self.workspace.head()
        pending = [name for name in self._step_files(step) if not is_secret(name)]
        if not pending and head != parent:
            self._mark_passed(run, step, head)
            return True
        if pending:
            # Already accepted but not committed. The files may have been touched since, so check them
            # again, but do not send finished work back to the coder.
            attempt = step.attempts[-1]
            attempt.checks = self._run_checks(run, step)
            attempt.problem = _check_problem(attempt.checks)
            if not attempt.problem:
                self._commit(run, step, step.note)
                return True
        step.commit = None
        step.note = ""
        return False

    # ------------------------------------------------------------ helpers

    def _pause(self, run: Run) -> None:
        run.status = RunStatus.PAUSED
        for step in run.steps:
            if step.status == StepStatus.RUNNING:
                step.status = StepStatus.PENDING
        self._save(run)

    def _save(self, run: Run) -> None:
        run.updated_at = now()
        self.store.save(run)

    def _event(self, kind: str, run: Run | None = None, step: Step | None = None, **data: Any) -> None:
        with suppress(Exception):  # a display problem must not break a run
            self.ui.event(kind, run, step, **data)

    def _new_id(self, task: str) -> str:
        base = f"{datetime.now():%Y%m%d-%H%M}-{slugify(task)}"
        taken = {run.id for run in self.store.list()}
        candidate, number = base, 2
        while candidate in taken:
            candidate, number = f"{base}-{number}", number + 1
        return candidate


def _clean(text: str) -> str:
    """Drop what git, JSON files or a terminal cannot take: lone surrogates, NUL, control characters."""
    return _CONTROL.sub("", text.replace("\r\n", "\n").encode("utf-8", "replace").decode("utf-8"))


def _clean_steps(steps: list[Step]) -> None:
    for number, step in enumerate(steps, 1):
        step.title = " ".join(_clean(step.title).split()) or f"Step {number}"
        step.detail = _clean(step.detail)


def _empty_plan() -> OrchestratorError:
    return OrchestratorError(
        "The plan has no steps.", "Describe the task in more detail, or try a larger model."
    )


def _check_problem(checks: list[CheckResult]) -> str:
    parts = []
    for check in checks:
        if check.ok or check.preexisting:
            continue
        how = "timed out or could not start" if check.exit_code is None else f"exit code {check.exit_code}"
        output = check.output.strip()[-OUTPUT_TAIL:]
        parts.append(f"Check failed: {check.command} ({how})\n{output}".strip())
    return "\n\n".join(parts)


def _feedback(step: Step) -> str:
    """The latest problem. If that attempt never got as far as being verified, the last verified problem
    is still in the working tree, so include it too."""
    parts: list[str] = []
    for attempt in reversed(step.attempts):
        if not attempt.problem:
            continue
        verified = bool(attempt.checks or attempt.review)
        if verified or not parts:
            parts.append(attempt.problem)
        if verified:
            break
    return "\n\nStill unresolved from an earlier attempt:\n".join(parts)


def _commit_message(run: Run, step: Step) -> str:
    title = " ".join(step.title.split()) or f"Step {step.id}"
    subject = title if len(title) <= 72 else title[:69].rstrip() + "..."
    body = [
        step.detail.strip(),
        step.note,
        f"Task: {run.task.strip()}\nStep {step.id} of {len(run.steps)}, run {run.id}",
    ]
    return _clean("\n\n".join([subject, *(part for part in body if part)]))
