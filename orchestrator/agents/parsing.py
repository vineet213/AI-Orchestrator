"""Get structured data out of whatever a small model actually wrote."""

from __future__ import annotations

import json
import re
from typing import Any

_STRING_OR_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])')
_NUMBERED = re.compile(r"^\s{0,3}(\d+)[.)]\s+(.+)$")
_MAX_STARTS = 200


def _without_trailing_commas(text: str) -> str:
    return _STRING_OR_TRAILING_COMMA.sub(lambda m: m.group(1) or "", text)


def json_values(text: str) -> list[Any]:
    """Every outermost JSON object or array in the text, in order, fenced or not."""
    decoder = json.JSONDecoder(strict=False)
    values: list[Any] = []
    end = 0
    starts = [m.start() for m in re.finditer(r"[{\[]", text)]
    for start in starts[:_MAX_STARTS]:
        if start < end:
            continue
        tail = text[start:]
        try:
            value, length = decoder.raw_decode(tail)
        except (ValueError, RecursionError):
            tail = _without_trailing_commas(tail)
            try:
                value, length = decoder.raw_decode(tail)
            except (ValueError, RecursionError):
                continue
        values.append(value)
        # Removed commas make `length` slightly short, which only matters inside this value.
        end = start + length
    return values


def numbered_list(text: str) -> list[tuple[str, str]]:
    """(title, detail) pairs from a plain "1. ..." list; detail is the indented text below."""
    items: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _NUMBERED.match(line)
        if match and int(match.group(1)) == len(items) + 1:
            items.append((match.group(2).replace("**", "").strip(), []))
        elif items and line[:1] in (" ", "\t") and line.strip():
            items[-1][1].append(line.strip().lstrip("-* "))
    return [(title, " ".join(detail)) for title, detail in items]
