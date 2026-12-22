"""Turn a model's reply into file edits and apply them all, or none.

The format the model is asked for:

    FILE: path            EDIT: path               DELETE: path
    ```                   <<<<<<< SEARCH
    whole new content     lines to find
    ```                   =======
    END FILE              lines to put there
                          >>>>>>> REPLACE

Small models get the details wrong, so parsing forgives layout mistakes. It never guesses where a
file ends or which text to replace: those raise EditError, worded so the model can correct itself.
Deleting is not forgiven at all: only a plain `DELETE: path` line outside <think> blocks counts.
"""

from __future__ import annotations

import ast
import difflib
import re
import unicodedata
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from orchestrator.protect import is_protected
from orchestrator.workspace.files import FileRules


class EditError(Exception):
    """The reply cannot be used. The message is meant for the model."""


@dataclass
class Edit:
    kind: str  # "write" | "replace" | "delete"
    path: str
    content: str = ""  # write: the whole file; replace: the new lines
    search: str = ""


# ---------------------------------------------------------------- parsing

_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*([^`]*?)[ \t]*$")
_SEARCH = re.compile(r"^\s*<{5,9}\s*SEARCH\b", re.IGNORECASE)
_REPLACE = re.compile(r"^\s*>{5,9}\s*REPLACE\b", re.IGNORECASE)
_DIVIDER = re.compile(r"^\s*={7}\s*$")
_LOOSE_DIVIDER = re.compile(r"^\s*={5,9}\s*$")
_END = re.compile(r"^\s*\**END[ _]?(?:OF[ _])?FILE\b[^\w]*$", re.IGNORECASE)
_HEADER = re.compile(
    r"^(?:\d+\.\s)?[\s#*>`-]*(?:(?:NEW|CREATE|UPDATE|EDIT)[ _]FILE|FILE(?:[ _]?(?:NAME|PATH))?|EDIT)"
    r"\**\s*:\s*(?P<path>.+?)\s*$",
    re.IGNORECASE,
)
_DELETE = re.compile(r"^DELETE:[ \t]*(?P<path>\S.*?)[ \t]*$")
# Used where file content may be in the way: `file: x.yml` is also ordinary YAML.
_STRICT_HEADER = re.compile(r"^(?:FILE|EDIT|DELETE): \S")
_COMMENT = re.compile(r"^\s*(?:#|//|--|;|%|/\*|<!--)\s*(?P<body>.*?)\s*(?:\*/|-->)?\s*$")
# Not when quoted, as in "I strip `<think>` tags".
_THINK = re.compile(r"(?!(?<=[`'\"])</?think(?:ing)?>[`'\"])<(?P<end>/)?think(?:ing)?>", re.IGNORECASE)
_THINK_END = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
_INTRO = re.compile(  # "Create a new file named `app.py`:" and "Here is the complete app.py:"
    r"^\W*(?:(?:step\s*)?\d+[.:)]\s*)?\W*(?:(?:first|then|next|now|finally|second|third),?\s+)?(?:let's\s+)?"
    r"(?:create|here(?:'s| is))\s+(?:(?:a|an|the|your|new|main|complete|full|updated|python|empty|simple|basic|file|"
    r"script|module|named|called|code|contents?|of|for)\s+)*"
    r"(?P<path>\S+?)(?:\s+(?:file|with the following (?:code|contents?)|with this (?:code|content)))*[*`]*:?[*`]*\s*$",
    re.IGNORECASE,
)
_TITLE = re.compile(  # "1. **`app.py`** - Main application"
    r"^\s*(?:#+|\d+[.)])\s+(?:\d+[.)]\s+)?(?:\*\*`|\*\*|`)(?P<path>[^\s*`]+)[`*]+\s*(?:[-\u2013\u2014:]\s.*)?$"
)
_PROSE = (".md", ".mdx", ".markdown", ".rst")  # files that often hold code blocks of their own
# A line of ``` is never valid at the start of a line in these.
_NEVER_FENCED = re.compile(r"(?:\.(?:json|ya?ml|css)|(?:^|/)requirements[\w-]*\.txt)$", re.IGNORECASE)
_SHELL = {"bash", "sh", "shell", "console", "powershell", "bat", "cmd", "output"}


def parse_edits(reply: str) -> list[Edit]:
    return _Parser(reply.replace("\r\n", "\n").replace("\r", "\n").split("\n")).parse()


class _Parser:
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.edits: list[Edit] = []
        self.path: str | None = None  # the file that a SEARCH block without its own header belongs to
        self.awaiting: str | None = None  # an EDIT header that has had no SEARCH block yet
        self.in_fence = False  # inside a fence that wraps SEARCH blocks
        self.unnamed = 0

    def parse(self) -> list[Edit]:
        i = 0
        while i < len(self.lines):
            i = self._next(i)
        self._check_awaiting()
        if not self.edits:
            if self.unnamed:
                raise EditError(
                    "There is a code block without a file name. Put `FILE: path` on the line before it."
                )
            raise EditError("The reply contains no FILE, EDIT or DELETE block.")
        return self.edits

    def _next(self, i: int) -> int:
        """Handle what starts at line i and return the line to go on from."""
        line = self.lines[i]
        tag = _THINK.search(line)
        if tag:
            return self._drop_thought(i, tag)
        if _SEARCH.match(line):
            return self._search_block(i)
        header = _header(line)
        if header:
            return self._header(i, *header)
        fence = _FENCE.match(line)
        if fence:
            if self.in_fence and not fence[3] and not _bare_path(self._previous(i)):
                self.in_fence = False
                return i + 1
            return self._fence(i, fence)
        self.path = _bare_path(line) or self.path
        return i + 1

    def _drop_thought(self, i: int, tag: re.Match[str]) -> int:
        """Blank out a <think> block. File contents never get here, so theirs are safe."""
        if tag["end"]:
            # Some chat templates swallow the opening tag, so all of the reply so far was a thought.
            self.edits.clear()
            self.path = self.awaiting = None
            self.in_fence, self.unnamed = False, 0
            self.lines[:i] = [""] * i
            self.lines[i] = self.lines[i][tag.end() :]
            return i
        before, start = self.lines[i][: tag.start()], tag.end()
        for n in range(i, len(self.lines)):
            close = _THINK_END.search(self.lines[n], start)
            if close:
                after = self.lines[n][close.end() :]
                self.lines[i:n] = [""] * (n - i)
                self.lines[n] = after
                break
            start = 0
        else:
            self.lines[i:] = [""] * (len(self.lines) - i)
        if before.strip():
            self.lines.insert(i, before)
        return i

    def _header(self, i: int, kind: str, path: str) -> int:
        self._check_awaiting()
        self.path = path
        if kind == "delete":
            self.edits.append(Edit("delete", path))
            return i + 1
        if kind == "edit":
            self.awaiting = path
            return i + 1
        start = self._skip_blank(i + 1)
        if self._search_after(start) is not None:
            return start
        return self._file_block(start, path)

    def _check_awaiting(self) -> None:
        if self.awaiting:
            raise EditError(
                f"EDIT: {self.awaiting} is not followed by a SEARCH/REPLACE block. "
                f"To give the whole file, use FILE: {self.awaiting} instead."
            )

    def _fence(self, i: int, fence: re.Match[str]) -> int:
        """A code block with no FILE header. It may still say its path somewhere."""
        path = _info_path(fence[3])
        start = self._skip_blank(i + 1)
        search = self._search_after(i)
        if search is not None:
            between = self.lines[start] if start < search else ""
            self.path = path or _comment_path(between) or _bare_path(between) or self.path
            self.in_fence = True
            return search
        header = _header(self.lines[start]) if start < len(self.lines) else None
        if header and header[0] == "file" and self._header_in_file(i, start, fence):
            return self._file_block(i, header[1], skip_to=start + 1)
        if header:
            self.in_fence = True  # the whole reply is wrapped in a fence
            return start
        path = path or _bare_path(self._previous(i)) or _intro_path(self._previous(i))
        if path and (fence[3].lower() not in _SHELL or path.endswith((".sh", ".ps1", ".bat", ".cmd"))):
            return self._file_block(i, path)
        if fence[3].lower() not in _SHELL and start < len(self.lines):
            path = _comment_path(self.lines[start])
            if path:
                return self._file_block(i, path, skip_to=start + 1)
        self.unnamed += 1
        end = self._close(i, fence)[0]
        for n in range(i + 1, end):
            if _DELETE.match(self.lines[n]):
                continue  # it may be the text of a document, and a wrong guess loses a file
            if (
                _STRICT_HEADER.match(self.lines[n])
                or _SEARCH.match(self.lines[n])
                or _THINK.search(self.lines[n])
            ):
                return n  # that was a stray fence, not a block
        return end + 1

    def _header_in_file(self, i: int, start: int, fence: re.Match[str]) -> bool:
        """Whether the fence at i holds just one file, whose FILE line was put inside it."""
        body = self._skip_blank(start + 1)
        close, closed = self._close(i, fence)
        if (
            not closed
            or body >= close
            or _FENCE.match(self.lines[body])
            or self._search_after(body) is not None
        ):
            return False
        return not any(_STRICT_HEADER.match(line) for line in self.lines[body:close])

    def _file_block(self, start: int, path: str, skip_to: int | None = None) -> int:
        opening = start if start < len(self.lines) and _FENCE.match(self.lines[start]) else None
        if opening is None and not path.lower().endswith(_PROSE):
            opening = self._fence_after_intro(start)
        if opening is None:
            return self._unfenced_file(start, path)

        fence = _FENCE.match(self.lines[opening])
        assert fence
        if fence[3].lower() in ("diff", "patch") and not path.endswith((".diff", ".patch")):
            raise EditError(f"{path}: do not send a diff. Send the whole file, or SEARCH/REPLACE blocks.")
        first = skip_to or opening + 1

        marked = self._marked_end(opening, fence)
        if marked:
            end, after = marked
        else:
            end, closed = self._close(opening, fence)
            if not closed:
                raise EditError(
                    f"The block for {path} never ends, so the reply may have been cut off. Close it with "
                    "a ``` line and END FILE. If the file is long, use EDIT with SEARCH/REPLACE blocks."
                )
            if self._unclear_end(end, fence, path) and not _is_whole(path, self.lines[first:end]):
                raise EditError(
                    f"It is unclear where {path} ends, because there are more ``` lines after it. "
                    "Wrap the file in ```` (four backticks) and write END FILE after it."
                )
            after = end + 1
        self._add_file(path, _dedent(self.lines[first:end], fence[1]))
        return after

    def _unfenced_file(self, start: int, path: str) -> int:
        limit = next(
            (n for n in range(start, len(self.lines)) if _STRICT_HEADER.match(self.lines[n])), len(self.lines)
        )
        end = next((n for n in range(start, limit) if _END.match(self.lines[n])), None)
        if end is None and limit == len(self.lines):
            raise EditError(
                f"The content of {path} has no end. Put it between ``` lines and write END FILE after it."
            )
        if end is None and self.lines[limit].startswith("DELETE"):
            rest = (n for n in range(limit + 1, len(self.lines)) if _END.match(self.lines[n]))
            if next(rest, None) is not None:
                raise EditError(
                    f"It is unclear whether the DELETE line belongs to {path}. "
                    "Put the content between ``` lines and write END FILE after it."
                )
        stop = limit if end is None else end
        body = self.lines[start:stop]
        while body and not body[-1].strip():
            body.pop()
        self._add_file(path, body)
        return stop if end is None else stop + 1

    def _add_file(self, path: str, body: list[str]) -> None:
        self.edits.append(Edit("write", path, content=_join(body)))

    def _fence_after_intro(self, start: int) -> int | None:
        """`FILE: x` then a sentence such as "Here is the code:", then the fence."""
        seen = 0
        for n in range(start, len(self.lines)):
            if _FENCE.match(self.lines[n]):
                return n
            seen += bool(self.lines[n].strip())
            if seen > 2 or _END.match(self.lines[n]) or _header(self.lines[n]):
                return None
        return None

    def _marked_end(self, opening: int, fence: re.Match[str]) -> tuple[int, int] | None:
        """Find END FILE. Returns (end of content, line after the marker)."""
        marker = next((n for n in range(opening + 1, len(self.lines)) if _END.match(self.lines[n])), None)
        if marker is None:
            return None
        close, closed = self._close(opening, fence)
        if not closed:
            return marker, marker + 1
        if marker < close and self._skip_blank(marker + 1) == close:
            return marker, close + 1  # the marker was put inside the fence
        if any(_header(self.lines[n]) for n in range(close + 1, marker)):
            return None  # the marker belongs to a later file
        last = marker - 1
        while not self.lines[last].strip():
            last -= 1
        closing = _FENCE.match(self.lines[last])
        return (last, marker + 1) if last > opening and closing and _closes(closing, fence) else None

    def _close(self, opening: int, fence: re.Match[str]) -> tuple[int, bool]:
        """Find the closing fence, allowing for nested ```lang blocks at the same indentation."""
        depth = 0
        for n in range(opening + 1, len(self.lines)):
            other = _FENCE.match(self.lines[n])
            if not other or not _same_level(other, fence):
                continue
            if other[3]:
                depth += 1
            elif depth:
                depth -= 1
            else:
                return n, True
        return len(self.lines), False

    def _unclear_end(self, close: int, fence: re.Match[str], path: str) -> bool:
        """Fences that follow may belong to the file, unless they are complete ```lang blocks."""
        later = []
        for n in range(close + 1, len(self.lines)):
            if _header(self.lines[n]):
                break
            other = _FENCE.match(self.lines[n])
            if other and _same_level(other, fence):
                named = _bare_path(self._previous(n)) or _intro_path(self._previous(n))
                if named and not later and not path.lower().endswith(_PROSE):
                    break  # the next file, whose name is a title and not a FILE line
                later.append(other[3])
        if self.in_fence and later and not later[-1]:
            later.pop()  # closes the fence around the whole reply
        return bool(later) and (not later[0] or len(later) % 2 == 1)

    def _search_block(self, i: int) -> int:
        if not self.path:
            raise EditError(
                "A SEARCH/REPLACE block has no file name. Put `EDIT: path` on the line before it."
            )
        end = i + 1
        while end < len(self.lines) and not _REPLACE.match(self.lines[end]):
            if _SEARCH.match(self.lines[end]):
                end = len(self.lines)
                break
            end += 1
        if end >= len(self.lines):
            raise EditError(f"A SEARCH block for {self.path} has no `>>>>>>> REPLACE` line at its end.")
        body = self.lines[i + 1 : end]
        dividers = [n for n, line in enumerate(body) if _DIVIDER.match(line)] or [
            n for n, line in enumerate(body) if _LOOSE_DIVIDER.match(line)
        ]
        if len(dividers) != 1:
            problem = "no ======= line" if not dividers else "more than one ======= line"
            raise EditError(f"A SEARCH/REPLACE block for {self.path} has {problem}. It needs exactly one.")
        split = dividers[0]
        search, new = (_join(part) for part in (body[:split], body[split + 1 :]))
        self.edits.append(Edit("replace", self.path, content=new, search=search))
        self.awaiting = None
        return end + 1

    def _search_after(self, i: int) -> int | None:
        """The line of a SEARCH marker at i, past at most a fence and a path line."""
        for _ in range(3):
            if i >= len(self.lines):
                return None
            line = self.lines[i]
            if _SEARCH.match(line):
                return i
            if not (_FENCE.match(line) or _bare_path(line) or _comment_path(line)):
                return None
            i = self._skip_blank(i + 1)
        return None

    def _skip_blank(self, i: int) -> int:
        while i < len(self.lines) and not self.lines[i].strip():
            i += 1
        return i

    def _previous(self, i: int) -> str:
        i -= 1
        while i >= 0 and not self.lines[i].strip():
            i -= 1
        return self.lines[i] if i >= 0 else ""


def _is_whole(path: str, lines: list[str]) -> bool:
    """Whether the content cannot have been cut off at a ``` line of its own."""
    if _NEVER_FENCED.search(path):
        return True
    if not path.endswith(".py"):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(_join(lines))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


def _dedent(lines: list[str], indent: str) -> list[str]:
    """A block inside a numbered list is indented as a whole; that is not part of the file."""
    if not all(line.startswith(indent) or not line.strip() for line in lines):
        return lines
    return [line[len(indent) :] for line in lines]


def _join(lines: list[str]) -> str:
    return "".join(line + "\n" for line in lines)


def _same_level(other: re.Match[str], fence: re.Match[str]) -> bool:
    return other[1] == fence[1] and other[2][0] == fence[2][0] and len(other[2]) >= len(fence[2])


def _closes(other: re.Match[str], fence: re.Match[str]) -> bool:
    return not other[3] and _same_level(other, fence)


def _header(line: str) -> tuple[str, str] | None:
    delete = _DELETE.match(line)
    if delete:
        path = delete["path"]
        return ("delete", path) if path == _clean_path(path) and _is_one_path(path) else None
    match = _HEADER.match(line)
    path = _clean_path(match["path"]) if match else None
    if not match or not path or not _is_one_path(path):
        return None
    return "edit" if "EDIT" in line[: match.start("path")].upper() else "file", path


def _is_one_path(path: str) -> bool:
    return " " not in path or _looks_like_path(path)


def _clean_path(text: str) -> str:
    text = re.sub(r"\s+\([^()]*\)\s*$", "", text.strip().strip("*").strip())  # "app.py (new)"
    quoted = re.match(r"^([`'\"])(.+?)\1:?$", text)
    text = quoted[2] if quoted else text.strip("`*'\"")
    return text.strip().rstrip(":").strip()


def _looks_like_path(text: str) -> bool:
    if not text or "://" in text or len(text) > 200 or re.search(r"[<>|?*\":(){}=,;]", text):
        return False
    name = re.split(r"[\\/]", text)[-1]
    return bool(re.search(r"^[^.]*(?:\.[\w-]+)*\.[A-Za-z]\w{0,13}$", name))


def _bare_path(line: str) -> str | None:
    """A line that is only a path, perhaps decorated: `### src/app.py`, **src/app.py**:"""
    path = _clean_path(re.sub(r"^\s*(?:#+|[-*>]|\d+\.)\s+", "", line))
    known = path in ("Makefile", "Dockerfile")
    return path if known or (" " not in path and _looks_like_path(path)) else None


def _intro_path(line: str) -> str | None:
    match = _INTRO.match(line) or _TITLE.match(line)
    path = _clean_path(match["path"]) if match else ""
    return path if _looks_like_path(path) or path in ("Makefile", "Dockerfile") else None


def _comment_path(line: str) -> str | None:
    comment = _COMMENT.match(line)
    if not comment:
        return None
    path = _clean_path(
        re.sub(r"^(?:file ?name|file ?path|file|path)\s*:\s*", "", comment["body"], flags=re.IGNORECASE)
    )
    return path if " " not in path and _looks_like_path(path) else None


def _info_path(info: str) -> str | None:
    """```python src/app.py, ```src/app.py, ```python:src/app.py, ```python title="src/app.py" """
    for word in reversed(info.split()):
        word = _clean_path(re.sub(r"^\w+=", "", word))
        word = re.sub(r"^[A-Za-z+#]{2,}:", "", word)
        if _looks_like_path(word):
            return word
    return None


# ---------------------------------------------------------------- paths


def resolve_path(repo: Path, raw: str) -> tuple[str, Path]:
    """Return (relative path with forward slashes, real path), or raise if it is off limits.

    The errors go back to the model, so they never quote what is in a file."""
    text = raw.strip().replace("\\", "/")
    if not text or any(unicodedata.category(c) in ("Cc", "Cs") for c in text):
        raise EditError(f"{raw!r} is not a valid path.")
    if text.startswith(("/", "~")) or ":" in text:
        raise EditError(f"{raw}: use a path relative to the repository root.")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or text.endswith("/"):
        raise EditError(f"{raw} is a folder, not a file.")
    _check_parts(raw, parts)

    root = repo.resolve()
    try:
        real = root.joinpath(*parts).resolve()
        inside = real.relative_to(root)
    except (ValueError, OSError, RuntimeError):
        raise EditError(f"{raw} leads outside the repository.") from None
    _check_parts(raw, list(inside.parts))  # a link may lead back into .git
    refusal = FileRules(root).refusal(inside.as_posix(), real)
    if refusal:
        raise EditError(f"{raw}: {refusal}.")
    return "/".join(parts), real


def _check_parts(raw: str, parts: list[str]) -> None:
    # Windows ignores trailing dots and spaces, and macOS ignores invisible characters.
    visible = ["".join(c for c in part if unicodedata.category(c) != "Cf") for part in parts]
    for part, name in zip(parts, visible):
        name = name.rstrip(" .").lower()
        if not name:
            raise EditError(f"{raw}: '..' is not allowed. Use a path inside the repository.")
        if re.match(r"(?:git|orches)~\d", name):
            raise EditError(f"{raw}: files in {part} must not be changed.")
    if is_protected("/".join(visible)):
        raise EditError(f"{raw}: this file is protected. Leave it out of your answer.")


# ---------------------------------------------------------------- applying


@dataclass
class _File:
    path: str
    real: Path
    original: bytes | None  # None: does not exist
    lines: list[str] | None  # current content with line endings; None: does not exist
    bom: bool = False
    newline: str = "\n"

    def encoded(self) -> bytes | None:
        if self.lines is None:
            return None
        return (b"\xef\xbb\xbf" if self.bom else b"") + "".join(self.lines).encode("utf-8")


def apply_edits(repo: Path, edits: list[Edit]) -> list[str]:
    """Apply every edit and return the changed paths. On any problem nothing changes."""
    files: dict[Path, _File] = {}
    problems: list[str] = []
    for edit in edits:
        try:
            path, real = resolve_path(repo, edit.path)
            if edit.kind == "delete" and (repo / path).is_symlink():
                raise EditError(f"DELETE: {path} is a link and must not be deleted.")
            if real not in files:
                files[real] = _load(path, real)
            _APPLY[edit.kind](files[real], edit)
        except EditError as exc:
            problems.append(str(exc))
    if problems:
        raise EditError("\n".join(dict.fromkeys(problems)))
    changed = [f for f in files.values() if f.encoded() != f.original]
    if not changed:
        raise EditError("These edits change nothing: the files already look like that.")
    _write_all(changed)
    return [f.path for f in changed]


def _load(path: str, real: Path) -> _File:
    if real.is_dir():
        raise EditError(f"{path} is a folder, not a file.")
    if not real.exists():
        parent = next(p for p in real.parents if p.exists())
        if not parent.is_dir():
            raise EditError(f"{path}: {parent.name} is a file, so nothing can be created inside it.")
        return _File(path, real, None, None)
    try:
        original = real.read_bytes()
        text = original.decode("utf-8")
    except UnicodeDecodeError:
        raise EditError(f"{path} is not a UTF-8 text file and cannot be edited.") from None
    except OSError as exc:
        raise EditError(f"{path} cannot be read: {exc.strerror}.") from None
    if "\0" in text:
        raise EditError(f"{path} is a binary file and cannot be edited.")
    crlf = text.count("\r\n")
    newline = "\r\n" if crlf > text.count("\n") - crlf else "\n"
    bom = text.startswith("\ufeff")
    return _File(path, real, original, _split(text.removeprefix("\ufeff")), bom, newline)


def _split(text: str) -> list[str]:
    # str.splitlines would also split on form feeds and other characters that are not line ends.
    *full, last = text.split("\n")
    return [line + "\n" for line in full] + ([last] if last else [])


def _write(file: _File, edit: Edit) -> None:
    new = _split(edit.content.removeprefix("\ufeff"))
    old = file.lines or []
    if old:
        _reject_placeholders(file, new)
    had, has = (sum(1 for line in lines if line.strip()) for lines in (old, new))
    if had >= 50 and has < had * 0.3:
        raise EditError(
            f"{file.path} has {had} lines but your version has only {has}, so most of it would be lost. "
            "Use EDIT with SEARCH/REPLACE blocks to change parts of it."
        )
    file.lines = [_with_newline(line, file.newline) for line in new]


def _delete(file: _File, edit: Edit) -> None:
    if file.lines is None:
        raise EditError(f"DELETE: {file.path} does not exist.")
    file.lines = None


def _replace(file: _File, edit: Edit) -> None:
    search, new = _split(edit.search), _split(edit.content)
    if not any(line.strip() for line in search):
        if file.lines and any(line.strip() for line in file.lines):
            raise EditError(f"{file.path}: the SEARCH part is empty. Copy the lines to replace into it.")
        return _write(file, Edit("write", file.path, edit.content))
    if file.lines is None:
        raise EditError(f"EDIT: {file.path} does not exist. To create it, use FILE: {file.path}")
    _reject_placeholders(file, new)

    found = _find(file, search, new) or _find(file, *_trim_blank(search, new))
    if not found:
        raise EditError(_not_found(file, search))
    start, stop, new = found
    old = file.lines
    replacement = [_with_newline(line, file.newline) for line in new]
    if stop == len(old) and replacement and not old[-1].endswith("\n"):
        replacement[-1] = replacement[-1].rstrip("\r\n")
    file.lines = old[:start] + replacement + old[stop:]


_APPLY: dict[str, Callable[[_File, Edit], None]] = {"write": _write, "delete": _delete, "replace": _replace}


def _with_newline(line: str, newline: str) -> str:
    return line.rstrip("\r\n") + newline


def _find(file: _File, search: list[str], new: list[str]) -> tuple[int, int, list[str]] | None:
    """Return (start, stop, replacement), trying the strictest comparison first."""
    lines = [line.rstrip("\r\n") for line in file.lines or []]
    wanted = [line.rstrip("\r\n") for line in search]
    size = len(wanted)
    starts = range(len(lines) - size + 1)

    def only(matches: list[int]) -> int | None:
        if len(matches) > 1:
            where = ", ".join(str(n + 1) for n in matches[:5])
            raise EditError(
                f"{file.path}: the SEARCH text occurs {len(matches)} times (at lines {where}). "
                "Add more surrounding lines so that it matches one place only."
            )
        return matches[0] if matches else None

    at = only([n for n in starts if lines[n : n + size] == wanted])
    if at is not None:
        return at, at + size, new
    lines = [line.rstrip() for line in lines]
    wanted = [line.rstrip() for line in wanted]
    at = only([n for n in starts if lines[n : n + size] == wanted])
    if at is not None:
        return at, at + size, new
    shifts = {n: shift for n in starts if (shift := _indent_shift(lines[n : n + size], wanted))}
    at = only(list(shifts))
    if at is None:
        return None
    return at, at + size, _shift(file, new, *shifts[at])


def _indent_shift(lines: list[str], wanted: list[str]) -> tuple[str, str] | None:
    """(indent to remove, indent to add) that turns `wanted` into `lines`, if it is the same for all."""
    shift = None
    for line, want in zip(lines, wanted):
        if not line or not want:
            if line != want:
                return None
            continue
        if line.endswith(want):
            this = ("", line[: len(line) - len(want)])
        elif want.endswith(line):
            this = (want[: len(want) - len(line)], "")
        else:
            return None
        if "".join(this).strip() or (shift is not None and this != shift):
            return None
        shift = this
    return shift


def _shift(file: _File, new: list[str], remove: str, add: str) -> list[str]:
    result = []
    for line in new:
        if not line.strip():
            result.append(line)
        elif line.startswith(remove):
            result.append(add + line[len(remove) :])
        else:
            raise EditError(
                f"{file.path}: SEARCH and REPLACE are indented differently from the file. "
                "Copy the indentation exactly as it is in the file."
            )
    return result


def _trim_blank(search: list[str], new: list[str]) -> tuple[list[str], list[str]]:
    """Drop blank lines around SEARCH, and the same ones around REPLACE."""
    search, new = list(search), list(new)
    for end in (0, -1):
        while search and not search[end].strip():
            search.pop(end)
            if new and not new[end].strip():
                new.pop(end)
    return search, new


def _not_found(file: _File, search: list[str]) -> str:
    message = (
        f"{file.path}: the SEARCH text was not found. Copy complete lines exactly as they are in the file."
    )
    lines = [line.rstrip() for line in file.lines or []]
    first = next(line.strip() for line in search if line.strip())
    close = difflib.get_close_matches(first, [line.strip() for line in lines], n=1, cutoff=0.6)
    if close:
        at = next(n for n, line in enumerate(lines) if line.strip() == close[0])
        shown = "\n".join(lines[at : at + min(len(search) + 2, 20)])
        message += f" The closest place, at line {at + 1}, is:\n{shown}"
    return message


_LEFT_OUT = r"(?:rest|remainder|existing|remaining|unchanged|other|same|previous|omitted)"
_THINGS = r"(?:code|file|contents?|imports?|methods?|functions?|class|implementation|logic)"
_PLACEHOLDER = re.compile(
    rf"""^\s*(?:
        (?:\#+|//+|--|;|%|/\*+|<!--|\{{/\*|\*)\s*(?:
            (?:\.{{3,}}|…)\s*                                              # nothing but dots
          | (?:the\s)?{_LEFT_OUT}\b.{{0,40}}(?:\.{{3,}}|…)\s*              # existing code...
          | (?:the\s)?{_LEFT_OUT}\b.{{0,40}}\b(?:unchanged|(?:the\s)?same|as\sbefore|omitted|(?:goes|stays)\shere)\W*
          | (?:the\s)?(?:rest\sof|existing|remaining|unchanged)\s(?:(?:the|your|this)\s)?{_THINGS}(?:\shere)?\W*
        )(?:\*/\}}?|-->)?
      | (?:\#+|//+|--|;|%|/\*+|<!--|\{{/\*|\*)?\s*(?:\.{{3,}}|…)(?:\s+\W?|\()(?:the\s)?{_LEFT_OUT}\b.*
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


def _reject_placeholders(file: _File, new: list[str]) -> None:
    known = {line.strip() for line in file.lines or []}
    for line in new:
        if line.strip() not in known and _PLACEHOLDER.match(line):
            raise EditError(
                f"{file.path}: `{line.strip()}` stands in for code you left out, and that code would be lost. "
                "Write it in full, or use EDIT with SEARCH/REPLACE blocks for only the part that changes."
            )


def _write_all(files: list[_File]) -> None:
    done: list[_File] = []
    folders: list[Path] = []
    try:
        for file in files:
            missing = [p for p in file.real.parents if not p.exists()]
            for folder in reversed(missing):
                folder.mkdir()
                folders.append(folder)
            done.append(file)
            _store(file.real, file.encoded())
    except BaseException as exc:
        for file in reversed(done):
            try:
                _store(file.real, file.original)
            except OSError:
                pass  # it could not be written in the first place
        for folder in reversed(folders):
            try:
                folder.rmdir()
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise EditError(f"{done[-1].path if done else 'A file'} could not be written: {exc}") from exc
        raise


def _store(path: Path, data: bytes | None) -> None:
    if data is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(data)
