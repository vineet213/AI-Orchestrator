"""Which files the model may not see or touch. One rule set, used everywhere."""

from __future__ import annotations

import fnmatch

_SECRET = (
    ".env", ".env.*", "*.env", ".envrc", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "credentials", "credentials.*", "credentials*.json",
    "secrets.*", "service-account*.json", ".npmrc", ".pypirc", ".netrc", "_netrc", ".git-credentials",
)  # fmt: skip
_SAFE = (".example", ".sample", ".template", ".dist", ".pub")
_INTERNAL_DIRS = {".git", ".orchestrator"}
_INTERNAL_FILES = {".orchestrator.yaml", ".orchestrator.yml", "opencode.json", "opencode.jsonc"}


def _parts(path: str) -> list[str]:
    # Windows ignores trailing dots and spaces, and everything after a colon names a stream.
    return [p.split(":")[0].rstrip(". ").lower() for p in path.replace("\\", "/").split("/") if p not in ("", ".")]


def is_secret(path: str) -> bool:
    """Files likely to hold credentials: never shown to a model, edited by one or committed."""
    parts = _parts(path)
    if not parts:
        return False
    name = parts[-1]
    if name.endswith(_SAFE):
        return False
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _SECRET)


def is_internal(path: str) -> bool:
    """Git's and our own files: a model that could edit these could switch off its own checks."""
    parts = _parts(path)
    return bool(parts) and (any(p in _INTERNAL_DIRS for p in parts) or parts[-1] in _INTERNAL_FILES)


def is_protected(path: str) -> bool:
    return is_secret(path) or is_internal(path)
