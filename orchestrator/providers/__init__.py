"""Model providers, plus the few helpers both of them share."""

from __future__ import annotations

import ipaddress
import re
from typing import Any

import httpx

from orchestrator.core.contracts import Config, OrchestratorError, Provider, RoleConfig

CONNECT_TIMEOUT = 10.0
NETWORK_ERRORS = (httpx.HTTPError, httpx.InvalidURL)
# Only leading blocks: the same tags further down can be real file content.
_THINK = re.compile(r"\A(?:\s*<think>.*?(?:</think>|\Z))+", re.DOTALL)


def create_provider(role: RoleConfig, config: Config) -> Provider:
    from .ollama import OllamaProvider
    from .openai_compatible import OpenAICompatibleProvider

    settings = config.providers.get(role.provider)
    if settings is None:
        known = ", ".join(config.providers) or "none"
        raise OrchestratorError(
            f"Unknown provider '{role.provider}'.", f"Define it under `providers:`. Known: {known}."
        )
    kinds = {"ollama": OllamaProvider, "openai": OpenAICompatibleProvider}
    if settings.type not in kinds:
        raise OrchestratorError(
            f"Provider '{role.provider}' has unknown type '{settings.type}'.", "Use `ollama` or `openai`."
        )
    return kinds[settings.type](role.provider, settings, role.model, config)


def is_loopback(url: str) -> bool:
    try:
        host = httpx.URL(url).host
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except (ValueError, httpx.InvalidURL):
        return False


def make_client(base_url: str, timeout: float, headers: dict[str, str] | None = None) -> httpx.Client:
    # A proxy from the environment cannot reach this machine's own servers.
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT),
        headers=headers,
        trust_env=not is_loopback(base_url),
    )


def error_text(response: httpx.Response) -> str:
    """The server's own explanation of a failed request, shortened."""
    try:
        response.read()
        body: Any = response.json()
    except ValueError:
        body = response.text
    except httpx.HTTPError:
        return ""
    if isinstance(body, dict):
        body = body.get("error") or body.get("message") or body
    if isinstance(body, dict):
        body = body.get("message") or body
    return str(body).strip()[:300]


def clean_reply(text: str, model: str) -> str:
    text = _THINK.sub("", text).strip()
    if not text:
        raise OrchestratorError(
            f"The model '{model}' returned an empty reply.",
            "Try again, or choose another model. A larger `context_tokens` can also help.",
        )
    return text
