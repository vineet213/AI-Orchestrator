"""Any server that speaks the OpenAI chat completions API."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from orchestrator.core.contracts import Config, Message, OrchestratorError, ProviderConfig

from . import NETWORK_ERRORS, clean_reply, error_text, make_client

RETRIES = 3
MAX_WAIT = 60.0
LIST_TIMEOUT = 15.0


def _retry_after(response: httpx.Response, attempt: int) -> float:
    value = response.headers.get("retry-after", "")
    try:
        wait = float(value)
    except ValueError:
        try:
            wait = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            wait = 2.0**attempt
    return min(max(wait, 0.0), MAX_WAIT)


class OpenAICompatibleProvider:
    def __init__(self, name: str, settings: ProviderConfig, model: str, config: Config) -> None:
        self.name = name
        self.base_url = settings.base_url.rstrip("/")
        self.api_key_env = settings.api_key_env
        self.timeout = config.model_timeout
        self._model = model

    @property
    def model(self) -> str:
        if not self._model:
            ids = self._models()
            if not ids:
                raise OrchestratorError(
                    f"No model is set for provider '{self.name}'.", "Set `model:` in your config."
                )
            self._model = ids[0]
        return self._model

    def check(self) -> None:
        wanted = self.model
        ids = self._models()
        if ids and wanted not in ids:
            raise OrchestratorError(
                f"Provider '{self.name}' does not offer the model '{wanted}'.",
                f"Choose one of: {', '.join(ids[:15])}.",
            )

    def chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> str:
        model = self.model
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "temperature": 0.1,
        }
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema},
            }
        headers = self._headers()
        deadline = time.monotonic() + self.timeout
        attempt = 0
        try:
            with make_client(self.base_url, self.timeout, headers) as client:
                while True:
                    url = f"{self.base_url}/chat/completions"
                    with client.stream("POST", url, json=body) as response:
                        status = response.status_code
                        if status == 200:
                            return clean_reply(self._read(response, deadline), model)
                        if status in (400, 422) and body.pop("response_format", None):
                            continue
                        wait = _retry_after(response, attempt)
                        retry = status == 429 or status >= 500
                        if not retry or attempt >= RETRIES or time.monotonic() + wait > deadline:
                            raise self._rejected(response)
                    time.sleep(wait)
                    attempt += 1
        except httpx.ReadTimeout:
            raise self._too_slow() from None
        except NETWORK_ERRORS as exc:
            raise self._unreachable(exc) from None
        except (ValueError, AttributeError, KeyError, IndexError, TypeError):
            raise OrchestratorError(
                f"Provider '{self.name}' sent a reply that could not be read.",
                f"Check that {self.base_url} is an OpenAI-compatible API (it usually ends in /v1).",
            ) from None

    def _read(self, response: httpx.Response, deadline: float) -> str:
        if "application/json" in response.headers.get("content-type", ""):
            # Some servers ignore `stream` and answer in one piece.
            response.read()
            data = response.json()
            self._raise_in_body(data)
            return data["choices"][0]["message"]["content"] or ""
        parts: list[str] = []
        finished = False
        for line in response.iter_lines():
            if time.monotonic() > deadline:
                raise self._too_slow()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                finished = True
                break
            data = json.loads(payload)
            self._raise_in_body(data)
            for choice in (data.get("choices") or [])[:1]:
                parts.append((choice.get("delta") or {}).get("content") or "")
                finished = finished or bool(choice.get("finish_reason"))
        if not finished:
            raise OrchestratorError(
                f"Provider '{self.name}' stopped in the middle of a reply.", "Try again."
            )
        return "".join(parts)

    def _raise_in_body(self, data: dict[str, Any]) -> None:
        if data.get("error"):
            raise OrchestratorError(
                f"Provider '{self.name}' failed: {self._redact(str(data['error']))[:300]}", "Try again."
            )

    def _headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise OrchestratorError(
                f"The environment variable {self.api_key_env} is not set.",
                f"Set {self.api_key_env} to the API key for provider '{self.name}' and try again.",
            )
        if not key.isascii() or not key.isprintable():
            raise OrchestratorError(
                f"The environment variable {self.api_key_env} holds characters an API key cannot have.",
                "Copy the key again.",
            )
        return {"Authorization": f"Bearer {key}"}

    def _models(self) -> list[str]:
        headers = self._headers()
        try:
            with make_client(self.base_url, LIST_TIMEOUT, headers) as client:
                response = client.get(f"{self.base_url}/models")
            if response.status_code in (404, 405):
                return []  # listing is optional
            if response.status_code != 200:
                raise self._rejected(response)
            return [m["id"] for m in response.json().get("data") or [] if m.get("id")]
        except NETWORK_ERRORS as exc:
            raise self._unreachable(exc) from None
        except (ValueError, AttributeError, TypeError):
            return []

    def _redact(self, text: str) -> str:
        key = os.environ.get(self.api_key_env, "").strip() if self.api_key_env else ""
        return text.replace(key, "***") if key else text

    def _rejected(self, response: httpx.Response) -> OrchestratorError:
        status = response.status_code
        if status in (401, 403):
            hint = f"Check the API key in {self.api_key_env or 'api_key_env (not configured)'}."
        elif status == 404:
            hint = "Check the model name and `base_url` (it usually ends in /v1)."
        elif status == 429:
            hint = "You are rate limited. Wait a while, or use another model."
        else:
            hint = "Try again later, or check the provider's status."
        detail = self._redact(error_text(response))
        return OrchestratorError(f"Provider '{self.name}' returned HTTP {status}: {detail}", hint)

    def _unreachable(self, exc: Exception) -> OrchestratorError:
        return OrchestratorError(
            f"Cannot reach provider '{self.name}' at {self.base_url} ({type(exc).__name__}).",
            "Check that the server is running and `base_url` is right.",
        )

    def _too_slow(self) -> OrchestratorError:
        return OrchestratorError(
            f"Provider '{self.name}' did not finish within {self.timeout} seconds.",
            "Use a faster model or raise `timeouts: {model: ...}`.",
        )
