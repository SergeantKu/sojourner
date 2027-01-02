"""Tests for the local OpenAI-compatible HTTP server (uses a fake model, no torch)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.agent import SYSTEM_PROMPT  # noqa: E402
from sojourner.llm import ChatModel, LLMResponse, ToolCall  # noqa: E402
from sojourner.serve import build_server, make_completion, prepare_messages  # noqa: E402


class FakeLLM(ChatModel):
    def __init__(self, response: LLMResponse):
        self.response = response
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools=None, temperature=0.2):
        self.seen.append(messages)
        return self.response


class ServeTests(unittest.TestCase):
    def start(self, response: LLMResponse, api_key: str | None = None):
        self.llm = FakeLLM(response)
        self.httpd = build_server(self.llm, model_name="sojourner-test", port=0, api_key=api_key)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join(timeout=2)

    def request(self, method: str, path: str, payload: dict | None = None,
                headers: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_root_serves_local_chat_ui(self):
        # GET / (and /ui) returns the self-contained chat UI HTML, so a user
        # browsing to 127.0.0.1:8765 sees the interface — no external requests.
        from sojourner.ui import CHAT_HTML
        self.start(LLMResponse(content="ok"))
        for path in ("/", "/ui"):
            req = urllib.request.Request(self.base + path)
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                html = resp.read().decode("utf-8")
            self.assertEqual(html, CHAT_HTML)

    def test_models_endpoint(self):
        self.start(LLMResponse(content="ok"))
        status, body = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(body["data"][0]["id"], "sojourner-test")
        self.assertEqual(body["object"], "list")

    def test_deep_think_runs_local_analysis_pass(self):
        self.start(LLMResponse(content="ok"))
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        status, body = self.request("POST", "/v1/chat/completions",
                                    {**payload, "deep_think": True})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"], "ok")
        self.assertEqual(len(self.llm.seen), 2)  # analysis pass + final answer
        status, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(status, 200)
        self.assertNotIn("reasoning_content", body["choices"][0]["message"])
        self.assertEqual(len(self.llm.seen), 3)

    def test_plain_completion(self):
        self.start(LLMResponse(content="hello from Sojourner"))
        status, body = self.request("POST", "/v1/chat/completions", {
            "model": "sojourner-test",
            "messages": [{"role": "user", "content": "say hi"}],
        })
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], "hello from Sojourner")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(self.llm.seen[0][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(self.llm.seen[0][1]["content"], "say hi")

    def test_system_prompt_injection(self):
        self.assertEqual(prepare_messages([{"role": "user", "content": "hi"}]),
                         [{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": "hi"}])
        custom = [{"role": "system", "content": "mine"}, {"role": "user", "content": "hi"}]
        self.assertEqual(prepare_messages(custom), custom)

    def test_tool_call_completion(self):
        self.start(LLMResponse(tool_calls=[ToolCall(
            id="call_1", name="write_file", arguments={"path": "a.txt", "content": "x"})]))
        status, body = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "create a.txt"}],
        })
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["function"]["name"], "write_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "a.txt", "content": "x"})

    def test_optional_api_key(self):
        self.start(LLMResponse(content="ok"), api_key="secret")
        status, _ = self.request("POST", "/v1/chat/completions",
                                 {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 401)
        status, body = self.request("POST", "/v1/chat/completions",
                                    {"messages": [{"role": "user", "content": "hi"}]},
                                    headers={"Authorization": "Bearer secret"})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_bad_requests(self):
        self.start(LLMResponse(content="ok"))
        self.assertEqual(self.request("POST", "/v1/chat/completions", {})[0], 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"messages": []})[0], 400)
        self.assertEqual(self.request("GET", "/nope")[0], 404)

    def test_oversized_content_length_is_rejected(self):
        # A client that declares a huge Content-Length must get a 413 instead of
        # the server allocating unbounded memory or blocking on a giant read.
        import socket
        self.start(LLMResponse(content="ok"))
        port = self.httpd.server_address[1]
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2147483647\r\n"
            b"\r\n"
            b"{}"
        )
        resp = b""
        s.settimeout(5)
        try:
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                resp += chunk
        except socket.timeout:
            pass
        s.close()
        resp_text = resp.decode("utf-8", "replace")
        self.assertIn("413", resp_text.split("\r\n", 1)[0])
        self.assertIn("too large", resp_text)

    def test_negative_content_length_is_clamped(self):
        # "Content-Length: -1" is invalid; read(-1) means "read to EOF" and would
        # block. The server must clamp it and respond instead of hanging.
        import socket
        self.start(LLMResponse(content="ok"))
        port = self.httpd.server_address[1]
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: -1\r\n"
            b"\r\n"
            b'{"messages": [{"role": "user", "content": "hi"}]}'
        )
        s.shutdown(socket.SHUT_WR)  # signal EOF so read(-1) would terminate
        resp = b""
        s.settimeout(5)
        try:
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                resp += chunk
        except socket.timeout:
            pass
        s.close()
        # Clamped to 0 -> empty body -> 400 (messages must be a non-empty list),
        # not a hang and not a crash.
        self.assertIn("400", resp.decode("utf-8", "replace").split("\r\n", 1)[0])

    def test_stream_true_returns_sse(self):
        self.start(LLMResponse(content="hello stream"))
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw = resp.read().decode("utf-8")
        events = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content") or "" for c in chunks),
                         "hello stream")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_stream_final_chunk_carries_usage(self):
        # The last chunk (finish_reason set) must carry the real token usage so
        # streaming clients get the same honest token counts as non-streaming.
        resp = LLMResponse(content="hi", usage={
            "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})
        self.start(resp)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                           "stream": True}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read().decode("utf-8")
        events = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
        chunks = [json.loads(e) for e in events[:-1]]
        final = chunks[-1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual(final["usage"], {"prompt_tokens": 7, "completion_tokens": 3,
                                          "total_tokens": 10})
        # No earlier chunk may carry usage (OpenAI attaches it only to the last).
        for c in chunks[:-1]:
            self.assertNotIn("usage", c)

    def test_stream_with_reasoning_emits_thinking_chunks_first(self):
        # With deep_think, the SSE stream emits reasoning_content chunks before
        # the content chunks, so clients see the thinking trace then the answer.
        resp = LLMResponse(content="answer", reasoning="thinking")
        self.start(resp)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                           "stream": True, "deep_think": True}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read().decode("utf-8")
        events = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
        chunks = [json.loads(e) for e in events[:-1]]
        deltas = [c["choices"][0]["delta"] for c in chunks]
        reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
        content = "".join(d.get("content") or "" for d in deltas)
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(content, "answer")
        # reasoning chunks appear before content chunks
        first_reasoning = next(i for i, d in enumerate(deltas) if "reasoning_content" in d)
        first_content = next(i for i, d in enumerate(deltas) if "content" in d)
        self.assertLess(first_reasoning, first_content)

    def test_options_preflight_returns_cors_headers(self):
        self.start(LLMResponse(content="ok"))
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="OPTIONS")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 204)
            self.assertIn("Access-Control-Allow-Origin", resp.headers)
            self.assertIn("Access-Control-Allow-Methods", resp.headers)

    def test_drain_body_ignores_non_numeric_content_length(self):
        # A malformed "Content-Length: abc" must not crash the drain: it clamps
        # to 0 and drains nothing. Exercised at the handler level.
        from sojourner.serve import SojournerHandler

        h = SojournerHandler.__new__(SojournerHandler)

        class FakeHeaders(dict):
            def get(self, key, default=None):
                return dict.__getitem__(self, key) if key in self else default

        h.headers = FakeHeaders({"Content-Length": "abc"})
        # int("abc") raises ValueError -> length clamped to 0 -> no read.
        # rfile is never touched, so this must not raise and must not read.
        h._drain_body()

    def test_drain_body_stops_on_truncated_stream(self):
        # When the client closes mid-body (rfile.read returns b""), the drain
        # loop must break instead of spinning forever on a short read.
        from sojourner.serve import SojournerHandler

        h = SojournerHandler.__new__(SojournerHandler)

        class FakeHeaders(dict):
            def get(self, key, default=None):
                return dict.__getitem__(self, key) if key in self else default

        class FakeRfile:
            def __init__(self):
                self.calls = 0

            def read(self, n):
                self.calls += 1
                return b""  # simulate a closed/truncated connection

        h.headers = FakeHeaders({"Content-Length": "100"})
        rfile = FakeRfile()
        h.rfile = rfile
        h._drain_body()
        # It read once, got nothing, and stopped (did not loop forever).
        self.assertEqual(rfile.calls, 1)

    def test_make_completion_with_and_without_calls(self):
        plain = make_completion(LLMResponse(content=""), "m")
        self.assertEqual(plain["choices"][0]["message"]["content"], "")
        self.assertEqual(plain["choices"][0]["finish_reason"], "stop")
        with_call = make_completion(LLMResponse(tool_calls=[ToolCall("c", "finish", {"summary": "d"})]), "m")
        self.assertIsNone(with_call["choices"][0]["message"]["content"])
        self.assertEqual(with_call["choices"][0]["finish_reason"], "tool_calls")

    def test_make_completion_passes_through_real_usage(self):
        usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        comp = make_completion(LLMResponse(content="hi", usage=usage), "m")
        self.assertEqual(comp["usage"], usage)

    def test_make_completion_falls_back_to_zero_usage(self):
        comp = make_completion(LLMResponse(content="hi"), "m")
        self.assertEqual(comp["usage"],
                         {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    def test_non_object_json_body_is_rejected(self):
        # A JSON body that is not an object (e.g. a bare list/string) must be a
        # 400, not a crash on payload.get().
        self.start(LLMResponse(content="ok"))
        body = json.dumps([1, 2, 3]).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)

    def test_malformed_messages_rejected_with_400(self):
        # Malformed message arrays must be rejected as invalid_request_error
        # (400) before reaching the model — not silently passed through, and not
        # a 500 from prepare_messages tripping on a non-dict element. Shared with
        # the web server via sojourner.protocol.
        self.start(LLMResponse(content="ok"))
        bad_payloads = [
            {"messages": [["not", "a", "dict"]]},            # non-dict element
            {"messages": [{"content": "no role"}]},          # missing role
            {"messages": [{"role": "hacker", "content": "x"}]},  # invalid role
            {"messages": [{"role": "user", "content": ["arr"]}]},  # non-string content
            {"messages": []},                                # empty list
        ]
        for payload in bad_payloads:
            status, body = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual(status, 400, payload)
            self.assertEqual(body["error"]["type"], "invalid_request_error", payload)
        # The model was never called for any of the malformed requests.
        self.assertEqual(self.llm.seen, [])

    def test_unknown_post_path_is_404(self):
        self.start(LLMResponse(content="ok"))
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
        req = urllib.request.Request(self.base + "/v1/not-a-route", data=body,
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 404)

    def test_model_error_returns_500_and_keeps_server_alive(self):
        class BoomLLM(ChatModel):
            def chat(self, messages, tools=None, temperature=0.2):
                raise RuntimeError("model exploded")

        self.llm = BoomLLM()
        self.httpd = build_server(self.llm, model_name="sojourner-test", port=0)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        status, body = self.request("POST", "/v1/chat/completions",
                                    {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 500)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertIn("model exploded", body["error"]["message"])
        # The server must stay alive for the next request.
        status2, _ = self.request("GET", "/health")
        self.assertEqual(status2, 200)

    def test_analysis_pass_failure_degrades_to_empty(self):
        class NoThinkLLM(ChatModel):
            def __init__(self):
                self.calls = 0

            def chat(self, messages, tools=None, temperature=0.2):
                self.calls += 1
                if self.calls == 1:
                    # main chat succeeds with no native reasoning -> triggers _analysis_pass
                    return LLMResponse(content="final answer", reasoning="")
                raise RuntimeError("analysis failed")

        self.llm = NoThinkLLM()
        self.httpd = build_server(self.llm, model_name="sojourner-test", port=0)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        status, body = self.request("POST", "/v1/chat/completions",
                                    {"messages": [{"role": "user", "content": "hi"}],
                                     "deep_think": True})
        self.assertEqual(status, 200)
        # Analysis pass failed -> reasoning stays empty, and make_completion omits
        # the reasoning_content key entirely (honest: no fabricated thinking trace).
        self.assertNotIn("reasoning_content", body["choices"][0]["message"])
        self.assertEqual(body["choices"][0]["message"]["content"], "final answer")
        self.assertEqual(self.llm.calls, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
