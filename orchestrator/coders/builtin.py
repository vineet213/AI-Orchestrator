"""A coder that needs nothing but a model: it sends file contents and applies the edits in the reply."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path

from orchestrator.coders.edits import Edit, EditError, apply_edits, parse_edits, resolve_path
from orchestrator.core.contracts import CodeRequest, CodeResult, Message, OrchestratorError, Provider
from orchestrator.workspace.files import FileRules, list_files

SYSTEM = """You are a careful programmer. You change files in a repository by replying with edit blocks.

To create a file, or rewrite a small one completely:

FILE: src/greet.py
```
def greet(name):
    return f"Hello {name}"
```
END FILE

To change part of an existing file (repeat the SEARCH/REPLACE part for each change):

EDIT: src/app.py
<<<<<<< SEARCH
    print("hi")
=======
    print(greet("Sam"))
>>>>>>> REPLACE

To delete a file:

DELETE: src/old.py

Rules:
- Do only the current step. Keep all other code as it is.
- SEARCH must be complete lines copied exactly from the file, enough of them to match one place only.
- FILE must contain the entire file. Never leave code out or write "rest of the code".
- Paths are relative to the repository root.
- Never touch .env, key or credential files, or files that git ignores. For settings, write .env.example.
- Write working, complete code. Do not explain it."""

_CHARS_PER_TOKEN = 3  # low on purpose: code has more tokens per character than prose
_MAX_FILE_BYTES = 400_000
_MAX_SCANNED = 3000
_SKIP_DIRS = {
    ".git",
    ".orchestrator",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    "target",
}
_SKIP_NAMES = re.compile(
    r"(?:\.lock|-lock\.(?:json|yaml)|\.min\.(?:js|css)|\.map|\.svg|\.ipynb)$|^go\.sum$", re.IGNORECASE
)
_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        """the and for with that this from into use uses using add make file files code should must when then than are
        not all any its can will has have new step create update change implement write support function class test
        tests run return import def self true false none error line""",
    )
)


class BuiltinCoder:
    name = "builtin"

    def __init__(self, repo: Path, provider: Provider, context_tokens: int = 16384) -> None:
        self.repo = Path(repo)
        self.provider = provider
        self.budget = context_tokens * _CHARS_PER_TOKEN

    def check(self) -> None:
        self.provider.check()

    def run(self, request: CodeRequest) -> CodeResult:
        # The rest of the context window is for the reply and, if needed, one correction.
        files = _FileContext(self.repo, request, self.budget * 2 // 5)
        prompt = describe_request(request, self.budget // 10)
        messages = [
            Message("system", SYSTEM),
            Message("user", f"{prompt}\n\n{files.text}\n\nReply with the edit blocks for the current step."),
        ]
        problem = ""
        for _ in range(2):
            try:
                reply = self.provider.chat(messages)
            except OrchestratorError as exc:
                return CodeResult(False, error=f"{exc.message} {exc.hint}".strip())
            try:
                edits = parse_edits(reply)
                self._reject_unseen(edits, files)
                changed = apply_edits(self.repo, edits)
                return CodeResult(True, summary=_summary(edits, changed))
            except EditError as exc:
                problem = str(exc)
                messages += [
                    Message("assistant", _clip(reply, self.budget // 5)),
                    Message(
                        "user",
                        f"Nothing was changed, because your reply could not be used:\n{problem}\n\n"
                        "Send all the edit blocks again, corrected, in the required format.",
                    ),
                ]
        return CodeResult(False, error=f"The model's edits could not be used: {problem}")

    def _reject_unseen(self, edits: list[Edit], files: _FileContext) -> None:
        """Do not let the model rewrite a file whose content it has never seen."""
        problems = []
        created = set()
        for edit in edits:
            path, real = resolve_path(self.repo, edit.path)
            if edit.kind == "delete":
                created.add(path)
            if edit.kind != "write" or path in created or path in files.complete or not real.is_file():
                continue
            text = _read(real)
            if not text or not text.strip():
                continue
            advice = f"{path} already exists and you have not seen all of it. Use EDIT to change it."
            problems.append(f"{advice} It contains:\n{files.show(path, text, self.budget // 10)}")
        if problems:
            raise EditError("\n\n".join(problems))


def describe_request(request: CodeRequest, section_limit: int = 8000) -> str:
    step = request.step
    parts = [f"Overall task:\n{_clip(request.task, section_limit)}"]
    if request.context:
        parts.append(f"Repository:\n{_clip(request.context, section_limit)}")
    if request.done:
        parts.append("Already finished:\n" + "\n".join(f"- {title}" for title in request.done))
    parts.append(
        f"Current step, the only one to do now:\n{step.title}\n{_clip(step.detail, section_limit)}".rstrip()
    )
    if request.feedback:
        parts.append(
            f"The previous attempt was not good enough. Fix this:\n{_clip(request.feedback, section_limit)}"
        )
    return "\n\n".join(parts)


class _FileContext:
    """The files worth showing: those that are named, then those that share words with the step."""

    def __init__(self, repo: Path, request: CodeRequest, budget: int) -> None:
        self.complete: set[str] = set()
        self.rules = FileRules(repo)
        step = request.step
        recent = [path for attempt in step.attempts for path in attempt.changed_files]
        focus = f"{step.title}\n{step.detail}\n{request.feedback}"
        self.words = _keywords(f"{focus}\n{request.task}")
        paths = _list_files(repo)
        named = _named(paths, focus) + [p for p in recent if p in paths] + _named(paths, request.task)
        named = list(dict.fromkeys(named))
        ranked = self._rank(repo, [p for p in paths if p not in named])[:6]

        blocks = []
        for path in named + ranked:
            text = self._visible(repo, path)
            if text is None:
                continue
            # A keyword match is a guess, so it must not crowd out the rest.
            limit = budget if path in named else min(budget, budget // 3 + 400)
            block = self.show(path, text, limit)
            if block and len(block) <= budget:
                blocks.append(block)
                budget -= len(block)
        self.text = (
            "Current files:\n\n" + "\n\n".join(blocks) if blocks else "There are no relevant files yet."
        )

    def _visible(self, repo: Path, path: str) -> str | None:
        return _read(repo / path) if self.rules.may_read(path) else None

    def show(self, path: str, text: str, limit: int) -> str:
        fence = "`" * max([3, *(len(run) + 1 for run in re.findall(r"^\s*(`{3,})", text, re.MULTILINE))])
        body = text if text.endswith("\n") else text + "\n"
        block = f"FILE: {path}\n{fence}\n{body}{fence}\nEND FILE"
        if len(block) <= limit:
            self.complete.add(path)
            return block
        parts = self._excerpt(text.split("\n"), limit - len(path) - 120)
        if not parts:
            return ""
        shown = "\n".join(f"Lines {start}-{end}:\n{fence}\n{part}\n{fence}" for start, end, part in parts)
        return f"PART OF {path} (too long to show, so change it only with EDIT):\n{shown}"

    def _excerpt(self, lines: list[str], limit: int) -> list[tuple[int, int, str]]:
        """The lines around the best keyword matches, in file order."""
        scores = [len(self.words & _keywords(line)) for line in lines]
        order = sorted(range(len(lines)), key=lambda n: (-scores[n], n))
        keep: set[int] = set()
        used = 0
        for n in [0, *order]:
            window = [m for m in range(max(0, n - 12), min(len(lines), n + 25)) if m not in keep]
            cost = sum(len(lines[m]) + 1 for m in window) + 30
            if used + cost > limit:
                break
            keep.update(window)
            used += cost
        parts = []
        start = None
        for n in range(len(lines) + 1):
            if n in keep and start is None:
                start = n
            elif n not in keep and start is not None:
                parts.append((start + 1, n, "\n".join(lines[start:n])))
                start = None
        return parts

    def _rank(self, repo: Path, paths: list[str]) -> list[str]:
        found: dict[str, Counter[str]] = {}
        for path in paths[:_MAX_SCANNED]:
            text = self._visible(repo, path)
            if text is not None and text.strip():
                found[path] = Counter(w for w in _words(text) if w in self.words)
        spread = Counter(word for counts in found.values() for word in counts)
        scores = {}
        for path, counts in found.items():
            rarity = {w: math.log(1 + len(found) / (1 + spread[w])) for w in self.words}
            in_path = self.words & _keywords(path)
            score = sum(min(n, 4) * rarity[w] for w, n in counts.items()) + sum(
                6 * rarity[w] for w in in_path
            )
            if score > 0:
                scores[path] = score
        return sorted(scores, key=lambda p: (-scores[p], p))


def _words(text: str) -> list[str]:
    """Lower-case words, also split out of camelCase and snake_case names."""
    return [w.lower() for w in re.findall(r"[A-Z]?[a-z]{2,}|[A-Z]{3,}|[^\W\d_a-zA-Z]{2,}", text)]


def _keywords(text: str) -> set[str]:
    return {w for w in _words(text) if len(w) > 2 and w not in _STOPWORDS}


def _named(paths: list[str], text: str) -> list[str]:
    """Files mentioned by path, or by a file name that has an extension."""
    mentioned = {
        m.lower().removeprefix("./") for m in re.findall(r"[\w./\\@\[\]-]+", text.replace("\\", "/"))
    }
    mentioned |= {m.rstrip(".") for m in mentioned}
    exact = [p for p in paths if p.lower() in mentioned]
    by_name = [p for p in paths if "." in p.rsplit("/", 1)[-1] and p.rsplit("/", 1)[-1].lower() in mentioned]
    return list(dict.fromkeys(exact + by_name[:5]))


def _list_files(repo: Path) -> list[str]:
    paths = list_files(repo)
    if paths is None:
        paths = []
        for folder, folders, names in os.walk(repo):
            folders[:] = [f for f in folders if f not in _SKIP_DIRS]
            paths += [(Path(folder) / name).relative_to(repo).as_posix() for name in names]
    return sorted(
        {p for p in paths if p and not _SKIP_NAMES.search(p) and not _SKIP_DIRS & set(p.split("/")[:-1])}
    )


def _read(path: Path) -> str | None:
    """The text, or None for anything that is not a reasonably small text file."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
            return None
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    return None if "\0" in text else text.replace("\r\n", "\n")


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters left out ...]\n{text[-half:]}"


def _summary(edits: list[Edit], changed: list[str]) -> str:
    deleted = {e.path for e in edits if e.kind == "delete"}
    return "Changed " + ", ".join(f"{path} (deleted)" if path in deleted else path for path in changed)
