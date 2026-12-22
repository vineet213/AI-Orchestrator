"""A scripted stand-in for Ollama. It speaks the native API and the OpenAI-compatible
one, so the orchestrator and the real OpenCode can both talk to it."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Reply = str | dict[str, Any]


class FakeOllama:
    """`script(role, prompt, n)` returns the reply. role is planner, reviewer or coder;
    n counts calls for that role from 1. For OpenCode the reply may be a tool call:
    {"tool": name, "args": {...}}."""

    def __init__(self, script: Callable[[str, str, int], Reply], model: str = "qwen2.5-coder:7b") -> None:
        self.script = script
        self.model = model
        self.calls: list[tuple[str, str]] = []
        self.counts: dict[str, int] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _json(self, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._json(
                        {"models": [{"name": outer.model, "model": outer.model, "size": 4_700_000_000}]}
                    )
                elif self.path == "/api/version":
                    self._json({"version": "0.0-fake"})
                else:
                    self._json({"data": [{"id": outer.model}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self.path == "/api/chat":
                    self._native(body)
                elif self.path == "/api/show":
                    self._json({"details": {}, "model_info": {}})
                else:
                    self._openai(body)

            def _native(self, body: dict[str, Any]) -> None:
                prompt = "\n".join(m["content"] for m in body["messages"])
                text = outer.reply(outer.role_of(body), prompt)
                self.send_response(200)
                self.end_headers()
                for i in range(0, len(text), 40):
                    chunk = {
                        "model": outer.model,
                        "message": {"role": "assistant", "content": text[i : i + 40]},
                    }
                    self.wfile.write(json.dumps({**chunk, "done": False}).encode() + b"\n")
                done = {"model": outer.model, "message": {"role": "assistant", "content": ""}, "done": True}
                self.wfile.write(json.dumps(done).encode() + b"\n")

            def _openai(self, body: dict[str, Any]) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()

                def send(delta: dict[str, Any], finish: str | None = None) -> None:
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                    event = {
                        "id": "x",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "m",
                        "choices": [choice],
                    }
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

                last = body["messages"][-1]
                reply: Reply = "ok"
                if body.get("tools") and last["role"] == "user":
                    content = last["content"]
                    reply = outer.reply("coder", content if isinstance(content, str) else json.dumps(content))
                if isinstance(reply, dict):
                    call = {"name": reply["tool"], "arguments": json.dumps(reply["args"])}
                    send(
                        {
                            "role": "assistant",
                            "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": call}],
                        }
                    )
                    send({}, "tool_calls")
                else:
                    send({"role": "assistant", "content": reply})
                    send({}, "stop")
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def role_of(body: dict[str, Any]) -> str:
        """Structured output tells planner and reviewer apart without reading prompts."""
        schema = json.dumps(body.get("format") or "")
        if "approved" in schema:
            return "reviewer"
        return "planner" if "steps" in schema else "coder"

    def reply(self, role: str, prompt: str) -> Reply:
        self.calls.append((role, prompt))
        self.counts[role] = self.counts.get(role, 0) + 1
        return self.script(role, prompt, self.counts[role])

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
