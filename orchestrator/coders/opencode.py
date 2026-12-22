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
from orchestrator.protect import _INTERNAL_FILES, _SAFE, _SECRET, is_protected, is_secret
from orchestrator.workspace.files import FileRules, ignored_paths, protected_files

_AGENT = "orchestrator"
_EDIT_TOOLS = {"write", "edit", "multiedit", "patch", "apply_patch"}
_SUMMARY_LIMIT = 2000
_MAX_IGNORED = 100  # the rules travel in an environment variable, which Windows limits to 32 KB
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
        # OpenCode gives "gpt-" models a patch tool that can move a file onto a forbidden path unasked,
        # so it gets another name for them. The `model` option puts the real one back in each request.
        self.model_key = model.replace("gpt-", "gpt_")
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
        full_model = f"{self.provider_id}/{self.model_key}"
        result = run_process(
            [
                *(self.executable, "run", "--format", "json", "--agent", _AGENT),
                *("-m", full_model, "--dir", os.path.abspath(self.repo)),
            ],
            cwd=self.repo,
            timeout=self.timeout,
            stdin=f"{_INSTRUCTIONS}\n\n{describe_request(request)}\n",
            env={
                "OPENCODE_CONFIG_CONTENT": json.dumps(self.config(), separators=(",", ":")),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                # The repo's opencode.json and .opencode could load plugins or put any file in the prompt,
                # and the model could write them for the next step.
                "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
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
        full_model = f"{self.provider_id}/{self.model_key}"
        model: dict[str, Any] = {"name": self.model}
        if self.model_key != self.model:
            model["options"] = {"model": self.model}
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
                    "models": {self.model_key: model},
                }
            },
            "instructions": self._instructions(),
            # The user's own config is merged with this and could allow the shell again.
            # An agent that only we define is applied last, so its rules win.
            "permission": {"*": "deny"},
            "agent": {
                _AGENT: {"mode": "primary", "description": "One step", "permission": self._permissions()}
            },
        }

    def _instructions(self) -> list[str]:
        """The repo's guide for agents, which OpenCode skips along with the project config."""
        rules = FileRules(self.repo)
        for name in ("AGENTS.md", "CLAUDE.md", "CONTEXT.md"):
            path = rules.root / name
            if path.is_file() and rules.may_read(name):
                return [str(path)]
        return []

    def _permissions(self) -> dict[str, Any]:
        files = {"*": "allow", **_name_rules()}
        for path in _blocked_paths(self.repo):
            files[path] = files[f"{path}/*"] = "deny"
        ignored = {
            pattern: "deny"
            for path in ignored_paths(self.repo)[:_MAX_IGNORED]
            for pattern in (path, path + "*")
        }
        # A search can be told to look into ignored files, and rules cannot limit it to some files.
        secrets = any(map(is_secret, protected_files(self.repo)))
        return {
            "*": "deny",
            **dict.fromkeys(("glob", "list", "todowrite", "skill", "invalid"), "allow"),
            "grep": "deny" if secrets else "allow",
            "read": files,
            "edit": {**files, **ignored},  # git could not bring these back
            "bash": "allow" if self.allow_shell else "deny",
            "webfetch": "deny",
            "websearch": "deny",
            "task": "deny",
            "external_directory": "deny",
        }


def _name_rules() -> dict[str, str]:
    """`orchestrator.protect` as OpenCode patterns, where * also matches slashes.

    The last matching rule wins. macOS ignores case but the patterns do not, hence the spellings."""
    rules = {}
    for name in _SECRET:
        for spelling in (name, name.upper()):
            rules[spelling] = rules[f"*/{spelling}"] = "deny"
    for ending in _SAFE:
        rules[f"*{ending}"] = "allow"
    git_spellings = ["." + "".join(c) for c in product("gG", "iI", "tT")]
    for name in [*git_spellings, ".orchestrator", ".ORCHESTRATOR"]:
        for pattern in (name, f"{name}/*", f"*/{name}", f"*/{name}/*"):
            rules[pattern] = "deny"
    for name in sorted(_INTERNAL_FILES):
        for spelling in (name, name.upper()):
            rules[spelling] = rules[f"*/{spelling}"] = "deny"
    return rules


def _blocked_paths(repo: Path) -> list[str]:
    """Links that leave the repo or lead to a protected file, which OpenCode does not follow when it
    checks a path, and other names of protected files."""
    rules = FileRules(repo)
    found = []
    for folder, folders, names in os.walk(rules.root):
        for name in folders + names:
            path = Path(folder, name)
            relative = path.relative_to(rules.root).as_posix()
            if is_protected(relative):
                continue  # its name is enough
            if (path.is_symlink() or name in names) and not rules.may_read(relative):
                found.append(relative)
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
