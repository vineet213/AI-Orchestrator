"""A coder that hands the step to the OpenCode CLI, configured entirely from here."""

from __future__ import annotations

import json
import os
import re
import shutil
from itertools import product
from pathlib import Path
from typing import Any

from orchestrator.coders.builtin import describe_request
from orchestrator.core.contracts import CodeRequest, CodeResult, OrchestratorError
from orchestrator.process import run_process

_AGENT = "orchestrator"
_EDIT_TOOLS = {"write", "edit", "multiedit", "patch", "apply_patch"}
_SUMMARY_LIMIT = 2000
_INSTRUCTIONS = (
    "Do the current step by editing the files in this repository with your tools. Do only that step. "
    "Do not commit. Checks are run for you afterwards. Finish with one or two sentences on what you changed."
)


class OpenCodeCoder:
    name = "opencode"

    def __init__(
        self,
        repo: Path,
        provider_name: str,
        provider_type: str,
        base_url: str,
        model: str,
        api_key_env: str = "",
        timeout: float = 1200,
        allow_shell: bool = False,
        executable: str | None = None,
    ) -> None:
        self.repo = Path(repo)
        # A prefix, because OpenCode treats names such as "openai" specially.
        self.provider_id = "orchestrator-" + re.sub(r"[^\w-]", "-", provider_name)
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        if provider_type == "ollama" and not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.allow_shell = allow_shell
        self.executable = executable or "opencode"

    def check(self) -> None:
        if not shutil.which(self.executable):
            raise OrchestratorError(
                "OpenCode is not installed, or not on your PATH.",
                "Install it with `npm install -g opencode-ai`, or use the built-in coder with `--coder builtin`.",
            )

    def run(self, request: CodeRequest) -> CodeResult:
        full_model = f"{self.provider_id}/{self.model}"
        result = run_process(
            [
                *(self.executable, "run", "--format", "json", "--agent", _AGENT),
                *("-m", full_model, "--dir", os.path.abspath(self.repo)),
            ],
            cwd=self.repo,
            timeout=self.timeout,
            stdin=f"{_INSTRUCTIONS}\n\n{describe_request(request)}\n",
            env={
                "OPENCODE_CONFIG_CONTENT": json.dumps(self.config()),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_MODELS_FETCH": "1",  # we define the model, so no need to go online
            },
        )
        texts, errors, edits = _parse_events(result.stdout)
        count = f"({edits} file edit{'' if edits == 1 else 's'})"
        summary = f"{' '.join(texts)[-_SUMMARY_LIMIT:]} {count}".strip()
        if result.timed_out:
            error = f"OpenCode did not finish within {self.timeout:g} seconds."
        elif result.exit_code != 0 or errors:
            detail = "; ".join(errors) or _last_lines(result.stderr or result.stdout)
            error = f"OpenCode failed with model {self.model}: {detail or f'exit code {result.exit_code}'}"
        else:
            return CodeResult(True, summary=summary)
        return CodeResult(False, summary=summary, error=error)

    def config(self) -> dict[str, Any]:
        options = {"baseURL": self.base_url}
        if self.api_key_env:
            options["apiKey"] = f"{{env:{self.api_key_env}}}"  # OpenCode reads the variable itself
        full_model = f"{self.provider_id}/{self.model}"
        permission = self._permissions()
        return {
            "$schema": "https://opencode.ai/config.json",
            "share": "disabled",
            "autoupdate": False,
            "model": full_model,
            "small_model": full_model,  # else a user's own setting could send the prompt elsewhere
            "enabled_providers": [self.provider_id],
            "provider": {
                self.provider_id: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": self.provider_name,
                    "options": options,
                    "models": {self.model: {"name": self.model}},
                }
            },
            "permission": permission,
            # The repo's own opencode.json is merged with this and could allow the shell again.
            # An agent that only we define is applied last, so its rules win.
            "agent": {_AGENT: {"mode": "primary", "description": "One step", "permission": permission}},
        }

    def _permissions(self) -> dict[str, Any]:
        # The last matching rule wins, so the general ones come first.
        edit = {"*": "allow"}
        git_spellings = ["." + "".join(c) for c in product("gG", "iI", "tT")]  # macOS ignores case
        for name in [*git_spellings, ".orchestrator"]:
            for pattern in (name, f"{name}/*", f"*/{name}", f"*/{name}/*"):
                edit[pattern] = "deny"
        for link in _links_out(self.repo):  # OpenCode does not follow links when it checks a path
            edit[link] = edit[f"{link}/*"] = "deny"
        return {
            "*": "deny",
            **dict.fromkeys(("read", "glob", "grep", "list", "todowrite", "skill", "invalid"), "allow"),
            "edit": edit,
            "bash": "allow" if self.allow_shell else "deny",
            "webfetch": "deny",
            "websearch": "deny",
            "task": "deny",
            "external_directory": "deny",
        }


def _links_out(repo: Path) -> list[str]:
    root = repo.resolve()
    found = []
    for folder, folders, names in os.walk(root):
        for name in folders + names:
            path = Path(folder, name)
            if not path.is_symlink():
                continue
            try:
                inside = path.resolve().relative_to(root)
            except (ValueError, OSError, RuntimeError):
                inside = None
            if inside is None or {".git", ".orchestrator"} & set(inside.parts):
                found.append(path.relative_to(root).as_posix())
        folders[:] = [
            f for f in folders if f not in (".git", ".orchestrator", "node_modules", ".venv", "venv")
        ]
    return found


def _parse_events(output: str) -> tuple[list[str], list[str], int]:
    texts: list[str] = []
    errors: list[str] = []
    edits = 0
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        part = event.get("part") if isinstance(event.get("part"), dict) else {}
        if event.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"].strip())
        elif event.get("type") == "error":
            errors.append(_error_text(event.get("error")))
        elif event.get("type") == "tool_use" and part.get("tool") in _EDIT_TOOLS:
            state = part.get("state")
            edits += isinstance(state, dict) and state.get("status") == "completed"
    return [t for t in texts if t], errors, edits


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        data = error.get("data")
        message = data.get("message") if isinstance(data, dict) else error.get("message")
        return str(message or error.get("name") or "unknown error")
    return str(error or "unknown error")


def _last_lines(text: str) -> str:
    clean = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    return "\n".join([line.strip() for line in clean.splitlines() if line.strip()][-5:])[-800:]
