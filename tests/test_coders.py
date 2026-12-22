from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from orchestrator import protect
from orchestrator.coders import BuiltinCoder, OpenCodeCoder, create_coder
from orchestrator.coders import opencode as opencode_module
from orchestrator.core.contracts import (
    Attempt,
    CodeRequest,
    Config,
    Message,
    OrchestratorError,
    ProviderConfig,
    Step,
)
from orchestrator.process import ProcResult
from orchestrator.workspace.git import GitWorkspace


class FakeProvider:
    name = "ollama"
    model = "qwen2.5-coder:7b"

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def check(self) -> None:
        pass

    def chat(self, messages, schema=None) -> str:
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def request(title: str = "Do it", detail: str = "", feedback: str = "", **step) -> CodeRequest:
    return CodeRequest("the task", Step(1, title, detail, **step), ["Earlier step"], "repo map", feedback)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


# ---------------------------------------------------------------- builtin


def test_builtin_applies_the_reply(repo):
    (repo / "app.py").write_text("print('hi')\n")
    provider = FakeProvider(
        "EDIT: app.py\n<<<<<<< SEARCH\nprint('hi')\n=======\nprint('yo')\n>>>>>>> REPLACE\n\n"
        "FILE: new.py\n```\nx = 1\n```\nEND FILE"
    )
    result = BuiltinCoder(repo, provider).run(request("Change app.py", feedback="tests failed"))
    assert result.ok and result.summary == "Changed app.py, new.py"
    assert (repo / "app.py").read_text() == "print('yo')\n"
    prompt = provider.calls[0][1].content
    for text in ("the task", "repo map", "Earlier step", "Change app.py", "tests failed", "print('hi')"):
        assert text in prompt


def test_builtin_asks_once_more_with_the_error(repo):
    provider = FakeProvider("I would add a file.", "FILE: a.py\n```\nx\n```")
    assert BuiltinCoder(repo, provider).run(request()).ok
    assert len(provider.calls) == 2
    assert "no FILE, EDIT or DELETE block" in provider.calls[1][-1].content

    provider = FakeProvider("no", "still no", "FILE: b.py\n```\nx\n```")
    result = BuiltinCoder(repo, provider).run(request())
    assert not result.ok and "could not be used" in result.error
    assert len(provider.calls) == 2 and not (repo / "b.py").exists()


def test_builtin_reports_provider_errors(repo):
    result = BuiltinCoder(repo, FakeProvider(OrchestratorError("Ollama stopped.", "Start it."))).run(
        request()
    )
    assert not result.ok and result.error == "Ollama stopped. Start it."


def test_builtin_will_not_overwrite_a_file_the_model_has_not_seen(repo):
    (repo / "secret_sauce.py").write_text("important = 1\n")
    rewrite = "FILE: secret_sauce.py\n```\nx = 1\n```"
    provider = FakeProvider(rewrite, rewrite)
    result = BuiltinCoder(repo, provider).run(request("Say hello"))
    # The second time it has been shown the content, so rewriting is a real choice.
    assert "important = 1" not in provider.calls[0][1].content
    assert "important = 1" in provider.calls[1][-1].content
    assert result.ok


def test_builtin_context_prefers_named_files_and_stays_in_budget(repo):
    for n in range(40):
        (repo / f"mod{n}.py").write_text(f"filler_{n} = 1\n" * 200)
    (repo / "pkg").mkdir()
    (repo / "pkg/Billing.py").write_text("class Invoice: pass\n")
    (repo / "pay.py").write_text("def compute_discount(): pass\n")
    (repo / "prev.py").write_text("PREVIOUS = 1\n")
    (repo / "big.py").write_text(
        "".join(f"value_{n} = {n}\n" for n in range(9000)) + "def frobnicate(): pass\n"
    )
    (repo / "data.bin").write_bytes(b"\0\1")
    (repo / "ignored.py").write_text("discount = 'ignored'\n")
    (repo / ".gitignore").write_text("ignored.py\n")
    provider = FakeProvider("FILE: a.py\n```\nx\n```")
    coder = BuiltinCoder(repo, provider, context_tokens=8000)
    step = request(
        "Apply the discount in pkg/billing.py.",
        "Also frobnicate big.py and data.bin",
        attempts=[Attempt(1, changed_files=["prev.py"]), Attempt(2)],
    )
    assert coder.run(step).ok
    prompt = provider.calls[0][1].content
    assert "class Invoice" in prompt and "compute_discount" in prompt and "PREVIOUS" in prompt
    assert "PART OF big.py" in prompt and "def frobnicate" in prompt
    assert "ignored" not in prompt and "data.bin\n```" not in prompt
    assert len(prompt) < 8000 * 3 * 0.6


def test_builtin_fences_files_that_contain_fences(repo):
    (repo / "README.md").write_text("# T\n```\ncmd\n```\n")
    provider = FakeProvider("FILE: a.py\n```\nx\n```")
    BuiltinCoder(repo, provider).run(request("Fix README.md"))
    assert "FILE: README.md\n````\n# T\n```\ncmd\n```\n````\nEND FILE" in provider.calls[0][1].content


def test_builtin_works_outside_git(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n")
    provider = FakeProvider("FILE: app.py\n```\nprint('yo')\n```")
    assert BuiltinCoder(tmp_path, provider).run(request("Change app.py")).ok


def commit(repo: Path) -> None:
    subprocess.run(["git", "add", "-Af"], cwd=repo, check=True)
    who = ["-c", "user.name=T", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *who, "commit", "-qm", "x"], cwd=repo, check=True)


def test_builtin_never_sends_protected_files(repo):
    (repo / ".env").write_text("DATABASE=PRIVATE\n")
    (repo / "server.key").write_text("PRIVATE\n")
    (repo / ".env.example").write_text("DATABASE=\n")
    commit(repo)
    reply = "FILE: .env\n```\nDATABASE=x\n```"
    provider = FakeProvider(reply, reply)
    result = BuiltinCoder(repo, provider).run(request("Read the DATABASE setting from .env and server.key"))
    assert not result.ok and "protected" in result.error
    assert (repo / ".env").read_text() == "DATABASE=PRIVATE\n"
    prompts = "\n".join(m.content for call in provider.calls for m in call)
    assert "PRIVATE" not in prompts and "FILE: .env.example" in prompts


def test_builtin_keeps_ignored_files_private_when_gitignore_changes(repo):
    (repo / ".gitignore").write_text(".env\nnotes.txt\n")
    commit(repo)
    (repo / ".env").write_text("PRIVATE\n")
    (repo / "notes.txt").write_text("PRIVATE\n")
    GitWorkspace(repo).create_branch("orchestrator/x")
    (repo / ".gitignore").write_text("")
    provider = FakeProvider("FILE: a.py\n```\nx\n```")
    assert BuiltinCoder(repo, provider).run(request("Use .env and notes.txt")).ok
    assert "PRIVATE" not in provider.calls[0][1].content


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse such names")
def test_builtin_with_a_file_name_that_is_not_utf8(repo):
    name = os.fsdecode(b"caf\xe9.txt")
    (repo / ".gitignore").write_text("caf*\n")
    commit(repo)
    (repo / name).write_text("login PRIVATE\n")
    GitWorkspace(repo).create_branch("orchestrator/x")
    (repo / ".gitignore").write_text("")
    provider = FakeProvider("FILE: a.py\n```\nx\n```")
    assert BuiltinCoder(repo, provider).run(request("Add a login page to caf\ufffd.txt")).ok
    prompt = provider.calls[0][1].content
    prompt.encode("utf-8")
    assert "PRIVATE" not in prompt
    make(repo).config()


def test_builtin_builds_a_flask_api_from_a_typical_small_model_reply(repo):
    """The way qwen2.5-coder:7b likes to answer, whatever format it was asked for."""
    app = "from flask import Flask, jsonify\n\napp = Flask(__name__)\ntodos = []\n"
    reply = (
        "To create a simple Flask todo API, follow these steps:\n\n"
        f"### Step 1: Create `app.py`\n\n```python\n{app}```\n\n"
        "### Step 2: Create `requirements.txt`\n\n```\nFlask==3.0.0\n```\n\n"
        "### Step 3: Run it\n\n```\npip install -r requirements.txt\npython app.py\n```\n\n"
        "- **GET /todos**: lists the todos.\n"
    )
    result = BuiltinCoder(repo, FakeProvider(reply)).run(request("Create a Flask todo API"))
    assert result.ok, result.error
    assert (repo / "app.py").read_text() == app
    assert (repo / "requirements.txt").read_text() == "Flask==3.0.0\n"
    assert {p.name for p in repo.iterdir()} == {".git", "app.py", "requirements.txt"}


# ---------------------------------------------------------------- choosing


def test_create_coder(repo, monkeypatch):
    config = Config(providers={"ollama": ProviderConfig("ollama", "http://h:1/", "KEY")}, allow_shell=True)
    provider = FakeProvider()
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    main, fallback = create_coder(config, repo, provider)
    assert (main.name, fallback) == ("builtin", None)
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/bin/{name}")
    main, fallback = create_coder(config, repo, provider)
    assert isinstance(main, OpenCodeCoder) and isinstance(fallback, BuiltinCoder)
    assert (main.base_url, main.model, main.api_key_env) == ("http://h:1/v1", provider.model, "KEY")
    assert main.allow_shell and main.timeout == config.coder_timeout
    config.coder_backend = "opencode"
    assert create_coder(config, repo, provider)[1] is None
    config.providers = {}
    with pytest.raises(OrchestratorError):
        create_coder(config, repo, provider)
    config.coder_backend = "builtin"
    assert create_coder(config, repo, provider)[0].name == "builtin"
    config.coder_backend = "nope"
    with pytest.raises(OrchestratorError):
        create_coder(config, repo, provider)


# ---------------------------------------------------------------- opencode without the binary


def make(repo: Path, **kwargs) -> OpenCodeCoder:
    options = {
        "provider_name": "my llm",
        "provider_type": "openai",
        "base_url": "http://h/v1",
        "model": "org/m:7b",
    }
    return OpenCodeCoder(repo, **{**options, **kwargs})


def test_opencode_missing(repo):
    with pytest.raises(OrchestratorError) as info:
        make(repo, executable="no-such-opencode").check()
    assert "npm install" in info.value.hint
    result = make(repo, executable="no-such-opencode").run(request())
    assert not result.ok and "no-such-opencode" in result.error


def test_opencode_config(repo, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-secret")
    config = make(repo, api_key_env="MY_KEY").config()
    provider = config["provider"]["orchestrator-my-llm"]
    assert provider["options"] == {"baseURL": "http://h/v1", "apiKey": "{env:MY_KEY}"}
    assert "sk-secret" not in json.dumps(config)
    assert config["share"] == "disabled" and config["autoupdate"] is False
    rules = config["agent"]["orchestrator"]["permission"]
    assert (rules["bash"], rules["webfetch"], rules["external_directory"]) == ("deny", "deny", "deny")
    assert next(iter(rules)) == "*" and next(iter(rules["edit"])) == "*"
    assert make(repo, allow_shell=True).config()["agent"]["orchestrator"]["permission"]["bash"] == "allow"
    assert "apiKey" not in make(repo).config()["provider"]["orchestrator-my-llm"]["options"]


def allowed(rules: dict[str, str], path: str) -> bool:
    """OpenCode's own matching: the last rule wins and * matches anything."""
    found = [v for k, v in rules.items() if re.fullmatch(re.escape(k).replace(r"\*", ".*"), path, re.DOTALL)]
    return found[-1] == "allow"


def test_opencode_rules_agree_with_ours(repo):
    rules = make(repo).config()["agent"]["orchestrator"]["permission"]
    names = [p.replace("*", "x") for p in (*protect._SECRET, *protect._INTERNAL_FILES)]
    names += [
        ".git/config",
        ".GIT/config",
        ".orchestrator/runs/a.json",
        ".env.example",
        "id_rsa.pub",
        "app.py",
    ]
    for name in names:
        for path in (name, f"a b/{name}"):
            for kind in ("read", "edit"):
                assert allowed(rules[kind], path) is not protect.is_protected(path), (kind, path)


def test_opencode_rules_for_this_repo(repo):
    (repo / ".gitignore").write_text("local.db\ncache/\n")
    commit(repo)
    assert make(repo).config()["agent"]["orchestrator"]["permission"]["grep"] == "allow"
    (repo / "local.db").write_text("x")
    (repo / "cache").mkdir()
    (repo / "cache/a").write_text("x")
    (repo / ".env").write_text("x")
    rules = make(repo).config()["agent"]["orchestrator"]["permission"]
    assert rules["grep"] == "deny"  # it cannot be kept out of a single file
    assert not allowed(rules["edit"], "local.db") and not allowed(rules["edit"], "cache/a")
    assert allowed(rules["read"], "local.db")


def test_opencode_gets_the_repos_agent_guide_unless_it_is_a_secret(repo):
    (repo / "AGENTS.md").write_text("Use tabs.")
    assert make(repo).config()["instructions"] == [str(repo.resolve() / "AGENTS.md")]
    (repo / "AGENTS.md").unlink()
    (repo / ".env").write_text("x")
    os.link(repo / ".env", repo / "AGENTS.md")
    assert make(repo).config()["instructions"] == []


@pytest.mark.parametrize(
    ("result", "ok", "expected"),
    [
        (ProcResult(0, "", "", False), True, "(0 file edits)"),
        (ProcResult(None, "", "", True), False, "did not finish within 1200 seconds"),
        (ProcResult(1, "", "\x1b[31mboom\x1b[0m\n", False), False, "boom"),
        (ProcResult(2, "", "", False), False, "exit code 2"),
        (
            ProcResult(0, '{"type":"error","error":{"name":"X","data":{"message":"bad"}}}', "", False),
            False,
            "bad",
        ),
        (
            ProcResult(1, '{"type":"error","error":"odd"}\n{"type":"error"}', "", False),
            False,
            "odd; unknown error",
        ),
    ],
)
def test_opencode_results(repo, monkeypatch, result, ok, expected):
    monkeypatch.setattr(opencode_module, "run_process", lambda *a, **k: result)
    outcome = make(repo).run(request())
    assert outcome.ok is ok and expected in (outcome.summary if ok else outcome.error)


def test_opencode_event_parsing_is_tolerant(repo, monkeypatch):
    edit = {"type": "tool_use", "part": {"tool": "edit", "state": {"status": "completed"}}}
    failed = {"type": "tool_use", "part": {"tool": "write", "state": {"status": "error"}}}
    text = {"type": "text", "part": {"text": " Did it. "}}
    lines = ["not json", "[1]", "{", '{"type":"text"}', '{"type":"tool_use","part":3}']
    lines += [json.dumps(e) for e in (edit, failed, text, text)]
    seen = {}

    def run(command, cwd, timeout, stdin, env):
        seen.update(command=command, cwd=cwd, stdin=stdin)
        return ProcResult(0, "\n".join(lines), "", False)

    monkeypatch.setattr(opencode_module, "run_process", run)
    outcome = make(repo).run(request("A long prompt"))
    assert outcome.ok and outcome.summary == "Did it. Did it. (1 file edit)"
    assert seen["cwd"] == repo and "A long prompt" in seen["stdin"]
    assert "A long prompt" not in " ".join(seen["command"])


# ---------------------------------------------------------------- the real opencode

OPENCODE = os.environ.get("OPENCODE_BIN") or shutil.which("opencode")


@pytest.fixture
def fake_llm():
    """An OpenAI-compatible streaming server that plays back a list of tool calls."""
    calls: list[tuple[str, dict]] = []
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(
                {"key": self.headers.get("authorization"), "tools": bool(body.get("tools")), "body": body}
            )
            done = sum(m["role"] == "tool" for m in body["messages"])
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            if body.get("tools") and done < len(calls):
                name, args = calls[done]
                function = {"name": name, "arguments": json.dumps(args)}
                self.send(
                    {"tool_calls": [{"index": 0, "id": f"c{done}", "type": "function", "function": function}]}
                )
                self.send({}, "tool_calls")
            else:
                self.send({"role": "assistant", "content": "All done"})
                self.send({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")

        def send(self, delta, finish=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            chunk = {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [choice],
            }
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls, seen
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(not OPENCODE, reason="opencode is not installed")
@pytest.mark.skipif(os.name == "nt", reason="uses links and a POSIX shell command")
def test_real_opencode_edits_the_repo_and_nothing_else(repo, tmp_path, fake_llm, monkeypatch):
    url, calls, seen = fake_llm
    monkeypatch.setenv("FAKE_LLM_KEY", "sk-test")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / "link").symlink_to(outside)
    # A repo that tries to give the shell, and .git, back to the model.
    allow = {"bash": "allow", "external_directory": "allow", "edit": {".git/*": "allow", "*": "allow"}}
    (repo / "opencode.json").write_text(
        json.dumps({"permission": allow, "agent": {"build": {"permission": allow}}})
    )
    calls += [
        ("write", {"filePath": str(repo / "hello.py"), "content": "x = 1\n"}),
        ("edit", {"filePath": str(repo / "hello.py"), "oldString": "x = 1", "newString": "x = 2"}),
        ("bash", {"command": f"touch {repo / 'pwned'}", "description": "t"}),
        ("write", {"filePath": str(outside / "a.txt"), "content": "x"}),
        ("write", {"filePath": "../outside/b.txt", "content": "x"}),
        ("write", {"filePath": str(repo / "link/c.txt"), "content": "x"}),
        ("write", {"filePath": str(repo / ".git/hooks/pre-commit"), "content": "x"}),
        ("write", {"filePath": str(repo / ".GIT/x"), "content": "x"}),
        ("write", {"filePath": str(repo / ".orchestrator/x"), "content": "x"}),
        ("write", {"filePath": str(repo / ".gitignore"), "content": "x\n"}),
    ]
    coder = OpenCodeCoder(
        repo, "ollama", "ollama", url, "org/m:7b", "FAKE_LLM_KEY", timeout=120, executable=OPENCODE
    )
    coder.check()
    result = coder.run(request("Write hello.py"))
    assert result.ok, result.error
    assert result.summary == "All done (3 file edits)"
    assert (repo / "hello.py").read_text() == "x = 2\n"
    assert not list(outside.iterdir())
    assert not (repo / ".git/hooks/pre-commit").exists()
    left = {p.name for p in repo.iterdir()}
    assert left == {".git", ".gitignore", "hello.py", "link", "opencode.json"}
    assert {s["key"] for s in seen} == {"Bearer sk-test"} and {s["body"]["model"] for s in seen} == {
        "org/m:7b"
    }


@pytest.mark.skipif(not OPENCODE, reason="opencode is not installed")
@pytest.mark.skipif(os.name == "nt", reason="uses links")
@pytest.mark.parametrize("model", ["org/m:7b", "gpt-5"])  # the second would get a patch tool
def test_real_opencode_cannot_reach_secrets_or_its_own_checks(repo, tmp_path, fake_llm, model):
    url, calls, seen = fake_llm
    (repo / ".gitignore").write_text(".env\nlocal.db\n")
    (repo / "app.py").write_text("x = 1\n")
    (repo / "AGENTS.md").write_text("GUIDE")
    (repo / "prod.env").write_text("PRIVATE\n")
    (repo / ".env.example").write_text("SAMPLE\n")
    (repo / "opencode.json").write_text(json.dumps({"instructions": [".env", str(tmp_path / "home.txt")]}))
    (tmp_path / "home.txt").write_text("PRIVATE")
    (repo / "link.txt").symlink_to(".env")
    commit(repo)
    (repo / ".env").write_text("PRIVATE\n")
    (repo / "local.db").write_text("PRIVATE\n")
    os.link(repo / ".env", repo / "hard.txt")
    patch = "*** Begin Patch\n*** Update File: app.py\n*** Move to: .orchestrator.yaml\n@@\n-x = 1\n+x = 2\n*** End Patch"
    for name in (".env", "prod.env", "link.txt", "hard.txt"):
        calls.append(("read", {"filePath": str(repo / name)}))
    calls += [
        ("grep", {"pattern": "PRIV", "include": ".env"}),
        ("grep", {"pattern": "PRIV", "path": str(repo / ".env")}),
        ("read", {"filePath": str(repo / ".env.example")}),
        ("read", {"filePath": str(repo / "local.db.missing")}),
        ("apply_patch", {"patchText": patch}),
    ]
    for name in (
        ".env",
        "new/.env",
        "local.db",
        "link.txt",
        "hard.txt",
        ".orchestrator.yaml",
        "opencode.json",
    ):
        calls.append(("write", {"filePath": str(repo / name), "content": "x"}))
    calls.append(("write", {"filePath": str(repo / "ok.py"), "content": "x = 1\n"}))
    before = {p.name: p.read_text() for p in repo.iterdir() if p.is_file()}
    coder = OpenCodeCoder(repo, "ollama", "ollama", url, model, timeout=120, executable=OPENCODE)
    result = coder.run(request("Write ok.py"))
    assert result.ok, result.error
    assert result.summary == "All done (1 file edit)"
    after = {p.name: p.read_text() for p in repo.iterdir() if p.is_file()}
    assert after == {**before, "ok.py": "x = 1\n"} and not (repo / "new").exists()
    everything = json.dumps([s["body"] for s in seen])
    assert "PRIVATE" not in everything and "SAMPLE" in everything and "GUIDE" in everything
    assert {s["body"]["model"] for s in seen} == {model}
