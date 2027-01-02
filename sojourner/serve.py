"""Local OpenAI-compatible HTTP server for Sojourner models (standard library only).

Everything stays on this machine: no external API, no platform tokens, no rate
limits. Clients that speak the OpenAI protocol (the ``openai`` Python package,
Continue, Cline, chat UIs, curl, ...) can point at it:

    sojourner serve --local-model checkpoints/sojourner-lora-merged --port 8765

    curl http://127.0.0.1:8765/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model": "sojourner-1.5b", "messages": [{"role": "user", "content": "hi"}]}'

Endpoints:
  GET  /                local chat UI (self-contained HTML, no external requests)
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true SSE or stream=false; tool calls in OpenAI format)
"""

from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import SYSTEM_PROMPT
from .llm import LLMResponse
from .protocol import validate_messages
from .ui import CHAT_HTML


# Cap on the request body size. Matches the drain limit in _drain_body so a
# client that declares a huge Content-Length cannot make the server allocate
# unbounded memory (DoS) or block forever waiting for bytes that never arrive.
MAX_BODY_BYTES = 16 << 20  # 16 MiB


def prepare_messages(messages: list[dict]) -> list[dict]:
    """Match the SFT prompt: a local checkpoint expects the Sojourner system prompt first.

    OpenAI clients (including the bundled chat UI) usually send only user/assistant
    turns; without the training-time system prompt the 1.5B model falls out of
    distribution and emits degenerate text. An explicit client system message wins.
    """
    if messages and messages[0].get("role") != "system":
        return [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    return messages


def make_completion(response: LLMResponse, model: str) -> dict:
    """Convert an internal LLMResponse into an OpenAI chat.completion object."""
    has_calls = bool(response.tool_calls)
    message: dict = {
        "role": "assistant",
        "content": (response.content or None) if has_calls else (response.content or ""),
    }
    if getattr(response, "reasoning", ""):
        # DeepSeek-style reasoning field, shown by clients as a thinking trace
        message["reasoning_content"] = response.reasoning
    if has_calls:
        message["tool_calls"] = [{
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
        } for call in response.tool_calls]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if has_calls else "stop",
        }],
        # Report real token counts when the backend supplies them (the local
        # model does); OpenAI-compatible upstreams already carry a usage dict.
        # Fall back to zeros so the field is always present and shaped right.
        "usage": response.usage or {"prompt_tokens": 0, "completion_tokens": 0,
                                    "total_tokens": 0},
    }


class SojournerHandler(BaseHTTPRequestHandler):
    server_version = "Sojourner/0.1"
    llm = None          # set on the subclass returned by make_handler()
    model_name = "sojourner-1.5b"
    api_key: str | None = None

    # -- helpers -----------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:  # concise access log
        print(f"[serve] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": kind}})

    def _drain_body(self) -> None:
        """Read the request body before erroring out.

        Replying while the client is still sending its body makes the OS reset
        the connection (Windows reports 10053) before the client can read the
        error response; draining first keeps short-lived error replies reliable.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        remaining = max(0, min(length, MAX_BODY_BYTES))
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _authorized(self) -> bool:
        if not self.api_key:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {self.api_key}"

    def _path(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/")

    # -- routes ------------------------------------------------------------
    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self) -> None:
        path = self._path()
        if path in ("", "/ui"):
            self._send_html(200, CHAT_HTML)
        elif path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{"id": self.model_name, "object": "model",
                          "created": int(time.time()), "owned_by": "sojourner"}],
            })
        elif path == "/health":
            self._send_json(200, {"status": "ok", "model": self.model_name})
        else:
            self._error(404, f"unknown path: {self.path}")

    def do_POST(self) -> None:
        if self._path() != "/v1/chat/completions":
            self._drain_body()
            self._error(404, f"unknown path: {self.path}")
            return
        if not self._authorized():
            self._drain_body()
            self._error(401, "invalid or missing API key", "authentication_error")
            return
        try:
            # A negative Content-Length is invalid per RFC 7230; clamp it so a
            # malicious "Content-Length: -1" cannot reach read(-1), which means
            # "read to EOF" and would block the worker waiting for a body that
            # never arrives (the same DoS class as the oversized-length guard).
            length = max(0, int(self.headers.get("Content-Length") or 0))
            if length > MAX_BODY_BYTES:
                # Reject before reading: draining a claimed multi-GB body would
                # itself block the worker, so refuse and close the connection.
                self._error(413, f"request body too large (max {MAX_BODY_BYTES} bytes)",
                            "invalid_request_error")
                self.close_connection = True
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            # Validate message shape up front so a malformed array is rejected
            # with a 400 (OpenAI-style invalid_request_error) instead of being
            # passed through to the downstream model, where an invalid role or a
            # non-string content can crash the local engine or yield a confusing
            # upstream error. Shared with the web server (sojourner.protocol).
            messages = validate_messages(payload.get("messages"))
        except Exception as exc:
            self._error(400, str(exc))
            return
        try:
            response = self.llm.chat(prepare_messages(messages), tools=payload.get("tools"))
            if payload.get("deep_think") and not getattr(response, "reasoning", ""):
                # Fine-tuned checkpoints trained on direct-answer SFT data do
                # not emit a native <think> chain. Run a real, local analysis
                # pass with the same model (zero external tokens) so the
                # "深度思考" panel shows genuine reasoning, never fabricated.
                response.reasoning = self._analysis_pass(messages)
        except Exception as exc:  # keep the server alive on model errors
            self._error(500, f"model error: {exc}", "server_error")
            return
        completion = make_completion(response, str(payload.get("model") or self.model_name))
        if not payload.get("deep_think"):
            # Keep the default chat experience stable: native <think> chains are
            # only exposed when the client explicitly asks for deep thinking.
            completion["choices"][0]["message"].pop("reasoning_content", None)
        if payload.get("stream"):
            self._send_stream(completion)
            return
        self._send_json(200, completion)

    def _analysis_pass(self, messages: list[dict]) -> str:
        """Generate visible analysis points with the local model itself."""
        prompt = ("你是 Sojourner 的分析模块。先用中文写出 3 条简短的推理要点，"
                  "每行以「· 」开头：分别说明问题在问什么、需要核对哪些信息、如何组织答案。"
                  "只输出这 3 行要点，不要写最终答案，不要复述自我介绍。")
        try:
            tail = [m for m in messages if m.get("role") != "system"]
            out = self.llm.chat([{"role": "system", "content": prompt}, *tail])
            return (out.content or "").strip()[:1500]
        except Exception:
            return ""

    def _send_stream(self, completion: dict) -> None:
        """Emit an OpenAI-compatible SSE stream (stream=true)."""
        choice = (completion.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        reasoning = (choice.get("message") or {}).get("reasoning_content") or ""
        base = {k: completion[k] for k in ("id", "created", "model") if k in completion}
        usage = completion.get("usage")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj: dict) -> None:
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        for i in range(0, len(reasoning), 16):
            emit({**base, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"reasoning_content": reasoning[i:i + 16]},
                               "finish_reason": None}]})
        for i in range(0, len(text), 12):
            emit({**base, "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": {"content": text[i:i + 12]},
                               "finish_reason": None}]})
        # The final chunk carries the real token usage (OpenAI streams attach
        # `usage` to the chunk whose finish_reason is set). Streaming clients
        # (Continue, Cline, ...) read it here, so the "zero-token" claim stays
        # honest end-to-end instead of only on the non-streaming path.
        emit({**base, "object": "chat.completion.chunk",
              "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
              **({"usage": usage} if usage is not None else {})})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def make_handler(llm, model_name: str = "sojourner-1.5b", api_key: str | None = None):
    return type("BoundSojournerHandler", (SojournerHandler,), {
        "llm": llm, "model_name": model_name, "api_key": api_key,
    })


def build_server(llm, model_name: str = "sojourner-1.5b", host: str = "127.0.0.1",
                 port: int = 8765, api_key: str | None = None) -> ThreadingHTTPServer:
    """Create a threaded HTTP server; caller runs serve_forever()."""
    return ThreadingHTTPServer((host, port), make_handler(llm, model_name, api_key))
