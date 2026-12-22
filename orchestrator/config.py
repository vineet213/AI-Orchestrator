"""Layered configuration: defaults < user file < repo file < command line."""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path
from typing import Any, NoReturn

import yaml

from orchestrator.core.contracts import Config, OrchestratorError, ProviderConfig

REPO_FILE = ".orchestrator.yaml"
ROLES = ("planner", "coder", "reviewer")
BACKENDS = ("auto", "opencode", "builtin")
TYPES = ("ollama", "openai")
TOP_KEYS = (
    "model", "roles", "providers", "coder", "checks", "review", "allow_shell",
    "max_attempts", "max_steps", "context_tokens", "timeouts",
)  # fmt: skip
OVERRIDE_KEYS = ("model", "coder", "checks", "max_attempts", "review")
INT_MINIMUM = {"max_attempts": 1, "max_steps": 1, "context_tokens": 1024}
TIMEOUTS = ("model", "coder", "check")
_SECRET = re.compile(
    r"(sk-|sk_live_|gsk_|hf_|ghp_|gho_|github_pat_|AIza|xai-|nvapi-|csk-)[A-Za-z0-9_\-]{16,}"
)
_SECRET_KEYS = {"apikey", "key", "token", "secret", "password", "accesstoken"}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

DEFAULT_FILE = """\
# Orchestrator settings. Everything is optional: remove the '#' to change something.

# model: qwen2.5-coder:7b       # one model for every role; empty picks an installed one
# coder: auto                   # auto | opencode | builtin
# checks:                       # commands that must pass; leave out to auto-detect, [] for none
#   - pytest -q
# review: true
# max_attempts: 3
# max_steps: 8
# context_tokens: 16384
# timeouts: {model: 600, coder: 1200, check: 600}

# Per role:
# roles:
#   planner: {model: qwen2.5-coder:7b}

# Only in your user config file, never in a repository's .orchestrator.yaml:
# allow_shell: false
# providers:
#   openrouter:
#     type: openai
#     base_url: https://openrouter.ai/api/v1
#     api_key_env: OPENROUTER_API_KEY    # the variable's name, not the key
# roles:
#   reviewer: {provider: openrouter, model: some-model}
"""


def user_config_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path.home() / ".config"
    return base / "orchestrator" / "config.yaml"


def ollama_url(host: str) -> str:
    """Turn an OLLAMA_HOST value into a URL a client can connect to."""
    host = host.strip().rstrip("/")
    scheme, separator, rest = host.partition("://")
    if not separator:
        scheme, rest = "http", host
    netloc, slash, path = rest.partition("/")
    if netloc.count(":") > 1 and not netloc.startswith("["):
        netloc = f"[{netloc}]"  # bare IPv6 address
    match = re.fullmatch(r"(\[[^\]]*\]|[^:]*)(?::(\d*))?", netloc)
    name, port = (match.group(1), match.group(2)) if match else (netloc, None)
    if name in ("", "0.0.0.0", "[::]"):
        name = "127.0.0.1"
    if not port and not separator:
        port = "11434"
    return f"{scheme}://{name}{f':{port}' if port else ''}{slash}{path}"


def write_default_config(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(DEFAULT_FILE)
    except FileExistsError:
        raise OrchestratorError(f"{path} already exists.", "Edit it, or delete it first.") from None
    except OSError as exc:
        raise OrchestratorError(f"Cannot write {path}: {exc.strerror}.", "Check the folder.") from None


def load_config(repo: Path, overrides: dict[str, Any] | None = None) -> Config:
    config = Config()
    if os.environ.get("OLLAMA_HOST", "").strip():
        config.providers["ollama"].base_url = ollama_url(os.environ["OLLAMA_HOST"])
    role_sources: dict[str, str] = {}
    user_file = user_config_path()
    repo_file = Path(repo) / REPO_FILE
    for path, trusted in ((user_file, True), (repo_file, False)):
        _apply(config, _read(path), str(path), trusted, role_sources)
    _apply_overrides(config, overrides or {})
    for role in ROLES:
        provider = getattr(config, role).provider
        if provider not in config.providers:
            _fail(
                role_sources.get(role, "config"),
                f"roles.{role}.provider names '{provider}', which is not defined",
                f"Closest is '{_closest(provider, config.providers)}'. "
                f"Define new providers in {user_file}.",
            )
    return config


def _fail(source: str, problem: str, hint: str) -> NoReturn:
    raise OrchestratorError(f"{source}: {problem}.", hint)


def _closest(word: str, options: Any) -> str:
    return difflib.get_close_matches(word, list(options), n=1, cutoff=0.0)[0]


def _read(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig", errors="replace"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" near line {mark.line + 1}" if mark else ""
        _fail(str(path), f"not valid YAML{where}", "Check indentation, colons and quotes.")
    except OSError as exc:
        _fail(str(path), f"cannot be read ({exc.strerror})", "Check the file's permissions.")
    if data is None:
        return {}
    if not isinstance(data, dict):
        _fail(str(path), "must contain `key: value` settings", "Example: `model: qwen2.5-coder:7b`.")
    _reject_secrets(data, str(path), "")
    return data


def _reject_secrets(value: Any, source: str, where: str) -> None:
    hint = (
        "Remove it (and replace the key if it was committed). Put the key in an environment variable "
        "and write its name: `api_key_env: MY_PROVIDER_API_KEY`."
    )
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key)
            if name.lower().replace("_", "").replace("-", "") in _SECRET_KEYS or _SECRET.fullmatch(name):
                _fail(source, f"looks like it holds a literal API key under '{where or 'the top level'}'", hint)
            _reject_secrets(item, source, f"{where}.{name}" if where else name)
    elif isinstance(value, list):
        for item in value:
            _reject_secrets(item, source, where)
    elif isinstance(value, str) and _SECRET.fullmatch(value.strip()):
        _fail(source, f"'{where}' looks like a literal API key", hint)


def _known(data: dict[str, Any], allowed: tuple[str, ...], source: str, where: str) -> dict[str, Any]:
    """Reject unknown keys; drop keys left empty."""
    for key in data:
        if key not in allowed:
            _fail(
                source,
                f"unknown key '{where}{key}'",
                f"Did you mean '{where}{_closest(str(key), allowed)}'?",
            )
    return {k: v for k, v in data.items() if v is not None}


def _mapping(value: Any, source: str, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(source, f"'{key}' must be a group of `name: value` settings", f"Indent them under `{key}:`.")
    return value


def _string(value: Any, source: str, key: str) -> str:
    if not isinstance(value, str):
        _fail(source, f"'{key}' must be text", f"Example: `{key.rsplit('.', 1)[-1]}: name`.")
    return value.strip()


def _boolean(value: Any, source: str, key: str) -> bool:
    if not isinstance(value, bool):
        _fail(source, f"'{key}' must be true or false", f"Write `{key}: true` or `{key}: false`.")
    return value


def _integer(value: Any, source: str, key: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(source, f"'{key}' must be a whole number, at least {minimum}", f"Example: `{key}: {minimum}`.")
    return value


def _choice(value: Any, source: str, key: str, options: tuple[str, ...]) -> str:
    if value not in options:
        _fail(
            source,
            f"'{key}' must be one of {', '.join(options)}",
            f"Did you mean '{_closest(str(value), options)}'?",
        )
    return value


def _checks(value: Any, source: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(c, str) and c.strip() for c in value):
        _fail(source, "'checks' must be a list of commands", "Example: `checks: [pytest -q]`, or `[]`.")
    return list(value)


def _set_model(config: Config, model: str) -> None:
    for role in ROLES:
        getattr(config, role).model = model


def _apply(
    config: Config, data: dict[str, Any], source: str, trusted: bool, role_sources: dict[str, str]
) -> None:
    data = _known(data, TOP_KEYS, source, "")
    if not trusted:
        _guard_repo_file(data, source)
    if "model" in data:
        _set_model(config, _string(data["model"], source, "model"))
    if "providers" in data:
        for name, raw in _mapping(data["providers"], source, "providers").items():
            _apply_provider(config, str(name), raw, source)
    if "roles" in data:
        roles = _known(_mapping(data["roles"], source, "roles"), ROLES, source, "roles.")
        for role, raw in roles.items():
            where = f"roles.{role}."
            raw = _known(_mapping(raw, source, where[:-1]), ("provider", "model"), source, where)
            target = getattr(config, role)
            if "provider" in raw:
                target.provider = _string(raw["provider"], source, where + "provider")
                role_sources[role] = source
            if "model" in raw:
                target.model = _string(raw["model"], source, where + "model")
    if "coder" in data:
        config.coder_backend = _choice(data["coder"], source, "coder", BACKENDS)
    if "checks" in data:
        config.checks = _checks(data["checks"], source)
    for key in ("review", "allow_shell"):
        if key in data:
            setattr(config, key, _boolean(data[key], source, key))
    for key, minimum in INT_MINIMUM.items():
        if key in data:
            setattr(config, key, _integer(data[key], source, key, minimum))
    if "timeouts" in data:
        raw = _known(_mapping(data["timeouts"], source, "timeouts"), TIMEOUTS, source, "timeouts.")
        for key, value in raw.items():
            setattr(config, f"{key}_timeout", _integer(value, source, f"timeouts.{key}", 1))


def _guard_repo_file(data: dict[str, Any], source: str) -> None:
    hint = (
        f"A repository's config arrives with cloned code, so it cannot do this. Remove it there and, "
        f"if you want it, put it in {user_config_path()}."
    )
    if "providers" in data:
        _fail(source, "'providers' (servers and API key variables) is not allowed here", hint)
    roles = data.get("roles")
    for role, raw in roles.items() if isinstance(roles, dict) else ():
        if isinstance(raw, dict) and "provider" in raw:
            _fail(source, f"'roles.{role}.provider' (where your code is sent) is not allowed here", hint)
    if data.get("allow_shell"):
        _fail(source, "'allow_shell' cannot be enabled here", hint)


def _apply_provider(config: Config, name: str, raw: Any, source: str) -> None:
    where = f"providers.{name}."
    raw = _known(_mapping(raw, source, where[:-1]), ("type", "base_url", "api_key_env"), source, where)
    old = config.providers.get(name)
    kind = old.type if old else ""
    url = old.base_url if old else ""
    env = old.api_key_env if old else ""
    if "type" in raw:
        kind = _choice(raw["type"], source, where + "type", TYPES)
    if "base_url" in raw:
        url = _string(raw["base_url"], source, where + "base_url")
        if not url.startswith(("http://", "https://")):
            _fail(source, f"'{where}base_url' must start with http:// or https://", "Fix the address.")
    if "api_key_env" in raw:
        env = _string(raw["api_key_env"], source, where + "api_key_env")
        if not _ENV_NAME.fullmatch(env):
            _fail(
                source,
                f"'{where}api_key_env' must be the name of an environment variable, not a key",
                "Example: `api_key_env: OPENROUTER_API_KEY`.",
            )
    for key, value in (("type", kind), ("base_url", url)):
        if not value:
            _fail(source, f"'{where}{key}' is missing", f"A new provider needs `type` and `base_url` ({key}).")
    config.providers[name] = ProviderConfig(kind, url, env)


def _apply_overrides(config: Config, overrides: dict[str, Any]) -> None:
    source = "command line"
    data = _known(overrides, OVERRIDE_KEYS, source, "")
    if data.get("model"):
        _set_model(config, _string(data["model"], source, "model"))
    if data.get("coder"):
        config.coder_backend = _choice(data["coder"], source, "coder", BACKENDS)
    if "checks" in data:
        config.checks = _checks(data["checks"], source)
    if "max_attempts" in data:
        config.max_attempts = _integer(data["max_attempts"], source, "max_attempts", 1)
    if "review" in data:
        config.review = _boolean(data["review"], source, "review")
