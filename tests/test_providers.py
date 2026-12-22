from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from orchestrator.core.contracts import Config, Message, OrchestratorError, ProviderConfig, RoleConfig
from orchestrator.providers import create_provider

HI = [Message("user", "hi")]


class Server:
    """Replies are scripted per path; the last one repeats."""

    def __init__(self) -> None:
        self.routes: dict[str, list[tuple]] = {}
        self.requests: list[tuple[str, dict, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                size = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                outer.requests.append((self.path, body, dict(self.headers)))
                queue = outer.routes.get(self.path) or [(404, "nope")]
                status, payload, *extra = queue.pop(0) if len(queue) > 1 else queue[0]
                headers = dict(extra[0]) if extra else {}
                data = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
                self.send_response(status)
                headers.setdefault("content-type", "text/plain")
                headers["content-length"] = str(len(data))
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server(monkeypatch):
    # A broken proxy proves that loopback calls ignore the environment.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    s = Server()
    yield s
    s.http.shutdown()
    s.http.server_close()


def make(url: str, kind: str = "ollama", model: str = "", env: str = ""):
    config = Config(providers={"p": ProviderConfig(kind, url, env)}, model_timeout=20)
    return create_provider(RoleConfig("p", model), config)


def ndjson(*texts: str, done: bool = True) -> str:
    lines = [{"message": {"content": t}, "done": False} for t in texts]
    if done:
        lines.append({"message": {"content": ""}, "done": True})
    return "\n".join(map(json.dumps, lines))


def sse(*texts: str) -> str:
    events = [f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}" for t in texts]
    return "\n\n".join([": ping", *events, "data: [DONE]"])


def tags(*models: tuple[str, int]):
    return 200, {"models": [{"name": n, "size": s} for n, s in models]}


@pytest.mark.parametrize(
    "models,expected",
    [
        ([("llama3:8b", 9), ("qwen2.5-coder:1b", 1), ("qwen2.5-coder:7b", 4)], "qwen2.5-coder:7b"),
        ([("codellama:7b", 9), ("qwen3-coder:30b", 1)], "qwen3-coder:30b"),
        ([("nomic-embed-text", 99), ("phi3", 2), ("llama3", 4)], "llama3"),
    ],
)
def test_ollama_picks_model(server, models, expected):
    server.routes["/api/tags"] = [tags(*models)]
    assert make(server.url).model == expected


def test_ollama_chat(server):
    server.routes["/api/chat"] = [(200, ndjson("<think>hmm</think>", "Hel", "lo <think>x</think>"))]
    schema = {"type": "object"}
    assert make(server.url, model="m").chat(HI, schema) == "Hello <think>x</think>"
    body = server.requests[-1][1]
    assert body["stream"] is True and body["format"] == schema
    assert body["options"]["num_ctx"] == 16384


@pytest.mark.parametrize(
    "reply,text",
    [
        ((200, ndjson("<think>only</think>")), "empty reply"),
        ((200, ndjson("half", done=False)), "middle of a reply"),
        ((200, '{"error": "out of memory"}'), "out of memory"),
        ((200, "<html>"), "could not be read"),
        ((404, {"error": "model not found"}), "model not found"),
    ],
)
def test_ollama_bad_replies(server, reply, text):
    server.routes["/api/chat"] = [reply]
    with pytest.raises(OrchestratorError, match=text):
        make(server.url, model="m").chat(HI)


def test_ollama_check(server):
    server.routes["/api/tags"] = [tags(("qwen2.5-coder:latest", 1))]
    make(server.url, model="qwen2.5-coder").check()
    with pytest.raises(OrchestratorError) as err:
        make(server.url, model="other:7b").check()
    assert "ollama pull other:7b" in err.value.hint and "qwen2.5-coder:latest" in err.value.hint
    server.routes["/api/tags"] = [tags()]
    with pytest.raises(OrchestratorError) as err:
        make(server.url).check()
    assert "ollama pull qwen2.5-coder:7b" in err.value.hint


def test_ollama_unreachable():
    with pytest.raises(OrchestratorError) as err:
        make("http://127.0.0.1:1").check()
    assert "https://ollama.com" in err.value.hint


def test_openai_stream_auth_and_schema_fallback(server, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-value")
    server.routes["/v1/chat/completions"] = [(400, {"error": "no response_format"}), (200, sse("a", "b"))]
    provider = make(server.url + "/v1", "openai", "m", "MY_KEY")
    assert provider.chat(HI, {"type": "object"}) == "ab"
    first, second = server.requests
    assert first[1]["response_format"]["type"] == "json_schema"
    assert "response_format" not in second[1]
    assert second[2]["Authorization"] == "Bearer secret-value"


def test_openai_missing_key(monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(OrchestratorError, match="MY_KEY"):
        make("http://127.0.0.1:1/v1", "openai", "m", "MY_KEY").chat(HI)


def test_openai_retries_then_succeeds(server):
    busy = (429, "slow down", {"retry-after": "0"})
    plain = (200, {"choices": [{"message": {"content": "ok"}}]}, {"content-type": "application/json"})
    server.routes["/chat/completions"] = [busy, (503, "x", {"retry-after": "0"}), plain]
    assert make(server.url, "openai", "m").chat(HI) == "ok"
    assert len(server.requests) == 3


def test_openai_gives_up_and_redacts_key(server, monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-value")
    server.routes["/chat/completions"] = [(500, "bad key secret-value", {"retry-after": "0"})]
    with pytest.raises(OrchestratorError) as err:
        make(server.url, "openai", "m", "MY_KEY").chat(HI)
    assert "secret-value" not in str(err.value) and len(server.requests) == 4


def test_openai_models(server):
    server.routes["/models"] = [(200, {"data": [{"id": "first"}, {"id": "second"}]})]
    provider = make(server.url, "openai")
    assert provider.model == "first"
    provider.check()
    with pytest.raises(OrchestratorError, match="does not offer"):
        make(server.url, "openai", "third").check()


def test_unreachable_openai():
    with pytest.raises(OrchestratorError, match="Cannot reach"):
        make("http://127.0.0.1:1", "openai", "m").chat(HI)
