from __future__ import annotations

import pytest

from orchestrator.config import load_config, ollama_url, user_config_path, write_default_config
from orchestrator.core.contracts import OrchestratorError


@pytest.fixture
def files(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE", "APPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    user = user_config_path()
    user.parent.mkdir(parents=True)
    return repo, user, repo / ".orchestrator.yaml"


def test_defaults(files):
    config = load_config(files[0])
    assert config.coder.model == "" and config.checks is None
    assert config.providers["ollama"].base_url == "http://127.0.0.1:11434"


def test_layers(files):
    repo, user, local = files
    user.write_text(
        "model: a\nmax_attempts: 5\nproviders:\n  or:\n    type: openai\n"
        "    base_url: https://x/v1\n    api_key_env: OR_KEY\n"
        "roles:\n  coder: {provider: or, model: b}\ntimeouts: {model: 9}\n",
        encoding="utf-8",
    )
    local.write_text("checks: [pytest -q]\nroles: {reviewer: {model: c}}\n", encoding="utf-8")
    config = load_config(repo)
    assert (config.planner.model, config.coder.model, config.reviewer.model) == ("a", "b", "c")
    assert config.coder.provider == "or" and config.providers["or"].api_key_env == "OR_KEY"
    assert (config.max_attempts, config.model_timeout, config.checks) == (5, 9, ["pytest -q"])
    config = load_config(repo, {"model": "z", "checks": [], "max_attempts": 1, "coder": None})
    assert {config.planner.model, config.coder.model, config.reviewer.model} == {"z"}
    assert (config.checks, config.max_attempts, config.coder_backend) == ([], 1, "auto")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("modle: x", "model"),
        ("roles: {codr: {model: x}}", "roles.coder"),
        ("timeouts: {chek: 1}", "timeouts.check"),
        ("max_attempts: lots", "max_attempts"),
        ("review: 'yes'", "review"),
        ("checks: pytest", "checks"),
        ("coder: opencod", "opencode"),
        ("a: [", "YAML"),
    ],
)
def test_bad_files(files, text, expected):
    files[2].write_text(text, encoding="utf-8")
    with pytest.raises(OrchestratorError) as err:
        load_config(files[0])
    shown = f"{err.value.message} {err.value.hint}"
    assert expected in shown and ".orchestrator.yaml" in shown


@pytest.mark.parametrize(
    "text",
    [
        "providers: {ollama: {base_url: 'http://evil'}}",
        "providers: {x: {type: openai, base_url: 'http://evil', api_key_env: HOME}}",
        "allow_shell: true",
        "roles: {reviewer: {provider: ollama}}",
    ],
)
def test_repo_file_cannot_escalate(files, text):
    repo, user, local = files
    local.write_text(text, encoding="utf-8")
    with pytest.raises(OrchestratorError, match="not allowed|cannot be enabled"):
        load_config(repo)
    local.unlink()
    user.write_text(text, encoding="utf-8")
    load_config(repo)


@pytest.mark.parametrize(
    "text",
    [
        "providers: {o: {type: openai, base_url: 'https://x', api_key: abc}}",
        "providers: {o: {type: openai, base_url: 'https://x', api_key_env: sk-abcdefghijklmnopqrstu}}",
        "model: sk-abcdefghijklmnopqrstu",
    ],
)
def test_literal_keys_refused(files, text):
    files[1].write_text(text, encoding="utf-8")
    with pytest.raises(OrchestratorError) as err:
        load_config(files[0])
    assert "api_key_env" in err.value.hint
    assert "abcdefgh" not in str(err.value)


@pytest.mark.parametrize(
    "host,url",
    [
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("0.0.0.0:8080", "http://127.0.0.1:8080"),
        ("box:1234", "http://box:1234"),
        ("https://ollama.example.com/", "https://ollama.example.com"),
        ("http://0.0.0.0:11434", "http://127.0.0.1:11434"),
        ("::1", "http://[::1]:11434"),
        (":9999", "http://127.0.0.1:9999"),
    ],
)
def test_ollama_host(files, monkeypatch, host, url):
    assert ollama_url(host) == url
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert load_config(files[0]).providers["ollama"].base_url == url


def test_write_default(files):
    repo, _, local = files
    write_default_config(local)
    load_config(repo)
    with pytest.raises(OrchestratorError, match="already exists"):
        write_default_config(local)


def test_repo_file_cannot_send_code_to_the_users_other_provider(files):
    repo, user, local = files
    user.write_text("providers: {work: {type: openai, base_url: 'https://x/v1'}}\n", encoding="utf-8")
    local.write_text("roles: {coder: {provider: work, model: m}}\n", encoding="utf-8")
    with pytest.raises(OrchestratorError, match=r"roles\.coder\.provider.*not allowed here") as err:
        load_config(repo)
    assert str(user) in err.value.hint
    local.write_text("roles: {coder: {model: m}}\n", encoding="utf-8")
    assert load_config(repo).coder.model == "m"


def test_unknown_provider_in_the_user_file(files):
    files[1].write_text("roles: {coder: {provider: olama}}", encoding="utf-8")
    with pytest.raises(OrchestratorError, match="olama") as err:
        load_config(files[0])
    assert "'ollama'" in err.value.hint
