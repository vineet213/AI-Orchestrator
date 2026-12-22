"""Shared types. Every module depends on these and on nothing else across boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OrchestratorError(Exception):
    """An expected problem. `message` says what happened, `hint` says what to do."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


# ---------------------------------------------------------------- run state


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunStatus(str, Enum):
    PLANNED = "planned"
    RUNNING = "running"
    PAUSED = "paused"  # interrupted or stopped by the user; can be resumed
    COMPLETED = "completed"  # every step passed or was explicitly skipped
    FAILED = "failed"  # a step failed and nobody could decide; can be resumed
    ACCEPTED = "accepted"  # merged into the base branch
    DISCARDED = "discarded"


@dataclass
class CheckResult:
    command: str
    ok: bool
    exit_code: int | None  # None when it timed out or could not start
    output: str  # tail, already trimmed
    preexisting: bool = False  # was already failing before the run, so does not block


@dataclass
class Review:
    approved: bool | None  # None = the reviewer gave no usable opinion
    feedback: str = ""


@dataclass
class Attempt:
    number: int
    coder: str = ""  # "opencode" or "builtin"
    summary: str = ""  # what the coder said, trimmed
    changed_files: list[str] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)
    review: Review | None = None
    problem: str = ""  # why this attempt was not good enough; fed to the next one


@dataclass
class Step:
    id: int
    title: str
    detail: str = ""
    status: StepStatus = StepStatus.PENDING
    attempts: list[Attempt] = field(default_factory=list)
    commit: str | None = None
    note: str = ""  # e.g. an unresolved reviewer concern, or why it was skipped


@dataclass
class Run:
    id: str  # sortable and human-readable: 20261222-1743-add-login-page
    task: str
    base_branch: str
    base_commit: str
    branch: str  # orchestrator/<id>
    status: RunStatus = RunStatus.PLANNED
    steps: list[Step] = field(default_factory=list)
    baseline: list[CheckResult] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)  # command-line overrides, reused by resume
    created_at: str = field(default_factory=now)
    updated_at: str = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        data = dict(data)
        data["status"] = RunStatus(data["status"])
        data["baseline"] = [CheckResult(**c) for c in data.get("baseline", [])]
        steps = []
        for raw in data.get("steps", []):
            raw = dict(raw)
            raw["status"] = StepStatus(raw["status"])
            attempts = []
            for a in raw.get("attempts", []):
                a = dict(a)
                a["checks"] = [CheckResult(**c) for c in a.get("checks", [])]
                a["review"] = Review(**a["review"]) if a.get("review") else None
                attempts.append(Attempt(**a))
            raw["attempts"] = attempts
            steps.append(Step(**raw))
        data["steps"] = steps
        return cls(**data)


# ---------------------------------------------------------------- config


@dataclass
class RoleConfig:
    provider: str = "ollama"  # key into Config.providers
    model: str = ""  # empty = pick a sensible installed model


@dataclass
class ProviderConfig:
    type: str  # "ollama" or "openai" (any OpenAI-compatible server)
    base_url: str
    api_key_env: str = ""  # name of the environment variable, never the key itself


@dataclass
class Config:
    providers: dict[str, ProviderConfig] = field(
        default_factory=lambda: {"ollama": ProviderConfig("ollama", "http://127.0.0.1:11434")}
    )
    planner: RoleConfig = field(default_factory=RoleConfig)
    coder: RoleConfig = field(default_factory=RoleConfig)
    reviewer: RoleConfig = field(default_factory=RoleConfig)
    coder_backend: str = "auto"  # auto | opencode | builtin
    allow_shell: bool = False  # let OpenCode run shell commands itself
    checks: list[str] | None = None  # None = detect, [] = none
    review: bool = True
    max_attempts: int = 3
    max_steps: int = 8
    context_tokens: int = 16384  # Ollama silently truncates at a small default without this
    model_timeout: int = 600
    coder_timeout: int = 1200
    check_timeout: int = 600


# ---------------------------------------------------------------- interfaces


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


class Provider(Protocol):
    name: str  # provider key, e.g. "ollama"
    model: str  # resolved model name, never empty

    def check(self) -> None:
        """Raise OrchestratorError if unreachable or the model is missing."""

    def chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> str:
        """Return the reply text. With `schema`, ask for JSON matching it (still a string;
        callers must parse defensively)."""


@dataclass
class CodeRequest:
    task: str
    step: Step
    done: list[str]  # titles of finished steps
    context: str  # short repo map
    feedback: str = ""  # why the previous attempt failed


@dataclass
class CodeResult:
    ok: bool  # the coder ran properly; says nothing about whether the code is right
    summary: str = ""
    error: str = ""


class Coder(Protocol):
    name: str

    def check(self) -> None: ...

    def run(self, request: CodeRequest) -> CodeResult: ...


class CheckRunner(Protocol):
    commands: list[str]  # resolved commands; may be empty

    def run(self) -> list[CheckResult]: ...


class Workspace(Protocol):
    def ensure_ready(self, allow_changes: bool = False) -> None:
        """Raise OrchestratorError unless this is a git repo with a commit, an identity
        and (by default) no uncommitted changes. Also hides .orchestrator/ via .git/info/exclude."""

    def current_branch(self) -> str: ...

    def head(self) -> str: ...

    def is_clean(self) -> bool: ...

    def create_branch(self, name: str) -> None: ...

    def checkout(self, name: str) -> None: ...

    def changed_files(self) -> list[str]:
        """Uncommitted changes including new files, relative paths with forward slashes."""

    def diff(self, max_chars: int = 24000) -> str:
        """Uncommitted changes including new files, trimmed with a visible marker."""

    def commit(self, message: str, paths: list[str] | None = None) -> str:
        """Commit `paths` (or everything not ignored), skipping the repo's hooks. Never commits
        files that look like secrets. Raise unless on an orchestrator/* branch. Return the hash."""

    def reset_changes(self) -> None:
        """Drop uncommitted changes and new non-ignored files. Only ever called on a
        run branch; must raise if the current branch is not orchestrator/*."""

    def merge_into(self, base: str, branch: str) -> None:
        """Merge branch into base and end on base. On conflict abort, restore, raise."""

    def delete_branch(self, name: str) -> None: ...


class RunStore(Protocol):
    def save(self, run: Run) -> None:
        """Atomic: a crash mid-write must not corrupt the previous state."""

    def load(self, run_id: str) -> Run:
        """Accepts a unique prefix or 'latest'."""

    def list(self) -> list[Run]:
        """Newest first. Unreadable files are skipped, not fatal."""


# ---------------------------------------------------------------- ui


class Decision(str, Enum):
    RETRY = "retry"
    SKIP = "skip"
    STOP = "stop"


class UI(Protocol):
    def approve_plan(self, run: Run) -> list[Step] | None:
        """Return the approved, possibly edited steps, or None to cancel."""

    def step_failed(self, run: Run, step: Step, problem: str) -> Decision: ...

    def event(self, kind: str, run: Run | None = None, step: Step | None = None, **data: Any) -> None:
        """Progress. Must never raise. Kinds: planning, baseline, run_started, step_started,
        attempt_started(number, coder), coder_finished(result), checks_started(commands),
        checks_finished(results), review_started, review_finished(review), attempt_failed(problem),
        step_passed, step_skipped, run_finished."""
