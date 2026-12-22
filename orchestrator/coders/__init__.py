"""Coders change files in the repository. `create_coder` picks the one to use."""

from __future__ import annotations

import shutil
from pathlib import Path

from orchestrator.coders.builtin import BuiltinCoder
from orchestrator.coders.opencode import OpenCodeCoder
from orchestrator.core.contracts import Coder, Config, OrchestratorError, Provider

__all__ = ["BuiltinCoder", "OpenCodeCoder", "create_coder"]


def create_coder(config: Config, repo: Path, provider: Provider) -> tuple[Coder, Coder | None]:
    """Return the coder and, in auto mode with OpenCode, the built-in one to fall back on."""
    backend = config.coder_backend
    if backend not in ("auto", "opencode", "builtin"):
        raise OrchestratorError(f"Unknown coder '{backend}'.", "Use auto, opencode or builtin.")
    builtin = BuiltinCoder(repo, provider, config.context_tokens)
    if backend == "builtin" or (backend == "auto" and not shutil.which("opencode")):
        return builtin, None
    settings = config.providers.get(provider.name)
    if settings is None:
        raise OrchestratorError(
            f"The coder uses the provider '{provider.name}', which is not configured.",
            "Add it under `providers` in the config file.",
        )
    opencode = OpenCodeCoder(
        repo,
        provider.name,
        settings.type,
        settings.base_url,
        provider.model,
        settings.api_key_env,
        config.coder_timeout,
        config.allow_shell,
    )
    return opencode, builtin if backend == "auto" else None
