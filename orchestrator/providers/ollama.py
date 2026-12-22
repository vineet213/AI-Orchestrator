"""Ollama through its native API."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from orchestrator.core.contracts import Config, Message, OrchestratorError, ProviderConfig

from . import NETWORK_ERRORS, clean_reply, error_text, make_client

PREFERRED = ("qwen3-coder", "qwen2.5-coder", "devstral", "deepseek-coder", "codellama", "codestral")
SUGGESTED = "qwen2.5-coder:7b"
TAGS_TIMEOUT = 15.0


def _with_tag(name: str) -> str:
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def _is_embedding(model: dict[str, Any]) -> bool:
    name = str(model.get("name", "")).lower()
    family = str((model.get("details") or {}).get("family", "")).lower()
    return "embed" in name or "minilm" in name or "bge-" in name or "bert" in family


def pick_model(models: list[dict[str, Any]]) -> str:
    """Best installed coding model, or "" if there is nothing usable."""

    def rank(model: dict[str, Any]) -> tuple[int, int]:
        name = model["name"].lower()
        family = next((i for i, p in enumerate(PREFERRED) if p in name), len(PREFERRED))
        return family, -int(model.get("size") or 0)

    usable = [m for m in models if not _is_embedding(m)]
    return min(usable, key=rank)["name"] if usable else ""


class OllamaProvider:
    def __init__(self, name: str, settings: ProviderConfig, model: str, config: Config) -> None:
        self.name = name
        self.base_url = settings.base_url.rstrip("/")
        self.context_tokens = config.context_tokens
        self.timeout = config.model_timeout
        self._model = model

    @property
    def model(self) -> str:
        if not self._model:
            installed = self._installed()
            self._model = pick_model(installed)
            if not self._model:
                raise self._missing("Ollama has no usable model installed.", SUGGESTED, installed)
        return self._model

    def check(self) -> None:
        wanted = self.model
        installed = self._installed()
        if _with_tag(wanted) not in {_with_tag(m["name"]) for m in installed}:
            raise self._missing(f"The model '{wanted}' is not installed in Ollama.", wanted, installed)

    def chat(self, messages: list[Message], schema: dict[str, Any] | None = None) -> str:
        model = self.model
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"num_ctx": self.context_tokens, "temperature": 0.1},
        }
        if schema is not None:
            body["format"] = schema
        deadline = time.monotonic() + self.timeout
        parts: list[str] = []
        try:
            # The read timeout equals the total limit because loading a model can take minutes.
            url = f"{self.base_url}/api/chat"
            client = make_client(self.base_url, self.timeout)
            with client, client.stream("POST", url, json=body) as response:
                if response.status_code != 200:
                    raise self._rejected(response, model)
                for line in response.iter_lines():
                    if time.monotonic() > deadline:
                        raise self._too_slow()
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise OrchestratorError(
                            f"Ollama failed: {str(chunk['error'])[:300]}",
                            "A smaller model or a lower `context_tokens` may help.",
                        )
                    parts.append((chunk.get("message") or {}).get("content") or "")
                    if chunk.get("done"):
                        return clean_reply("".join(parts), model)
        except httpx.ReadTimeout:
            raise self._too_slow() from None
        except NETWORK_ERRORS as exc:
            raise self._unreachable(exc) from None
        except (ValueError, AttributeError):
            raise OrchestratorError(
                "Ollama sent a reply that could not be read.", f"Check what is running at {self.base_url}."
            ) from None
        raise OrchestratorError(
            "Ollama stopped in the middle of a reply.",
            "Check the Ollama log; the model may not fit in memory.",
        )

    def _installed(self) -> list[dict[str, Any]]:
        try:
            with make_client(self.base_url, TAGS_TIMEOUT) as client:
                response = client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return [m for m in response.json().get("models") or [] if m.get("name")]
        except NETWORK_ERRORS as exc:
            raise self._unreachable(exc) from None
        except (ValueError, AttributeError):
            raise self._unreachable(ValueError("not an Ollama server")) from None

    def _unreachable(self, exc: Exception) -> OrchestratorError:
        return OrchestratorError(
            f"Cannot talk to Ollama at {self.base_url} ({type(exc).__name__}: {exc}).",
            "Start Ollama (`ollama serve` or open the app), or install it from https://ollama.com.",
        )

    def _too_slow(self) -> OrchestratorError:
        return OrchestratorError(
            f"The model did not finish within {self.timeout} seconds.",
            "Use a smaller model or raise `timeouts: {model: ...}`.",
        )

    def _rejected(self, response: httpx.Response, model: str) -> OrchestratorError:
        detail = error_text(response)
        if response.status_code == 404:
            hint = f"Run `ollama pull {model}`."
        else:
            hint = "Check the Ollama log, and that Ollama is up to date."
        return OrchestratorError(f"Ollama returned HTTP {response.status_code}: {detail}", hint)

    def _missing(self, message: str, pull: str, installed: list[dict[str, Any]]) -> OrchestratorError:
        names = ", ".join(m["name"] for m in installed) or "nothing"
        return OrchestratorError(message, f"Run `ollama pull {pull}`. Installed: {names}.")
