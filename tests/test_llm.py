"""Offline tests for the OpenAI-compatible model client (no network).

``OpenAICompatLLM.chat`` is the wire client for any OpenAI-style endpoint
(DeepSeek hosted, vLLM / Ollama / llama.cpp, etc.). It is pure HTTP + JSON
mapping, so its request shaping, error surfacing and tool-call parsing are
verifiable offline by mocking ``urllib.request.urlopen``.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.llm import ChatModel, OpenAICompatLLM, ToolCall  # noqa: E402


class ChatModelTests(unittest.TestCase):
    def test_base_chat_is_abstract(self):
        # ChatModel is an interface; its default chat() must raise so a
        # backend that forgets to override it fails loudly.
        with self.assertRaises(NotImplementedError):
            ChatModel().chat([{"role": "user", "content": "hi"}])


def _fake_response(payload: dict, status: int = 200):
    """Return a fake urlopen return value whose .read() yields JSON bytes."""
    body = json.dumps(payload).encode("utf-8")

    class _Resp:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    return _Resp()


class InitTests(unittest.TestCase):
    def test_env_fallbacks(self):
        with mock.patch.dict("os.environ", {
            "SOJOURNER_BASE_URL": "http://x/v1",
            "SOJOURNER_MODEL": "my-model",
            "SOJOURNER_API_KEY": "sk-123",
        }, clear=False):
            llm = OpenAICompatLLM()
            self.assertEqual(llm.base_url, "http://x/v1")
            self.assertEqual(llm.model, "my-model")
            self.assertEqual(llm.api_key, "sk-123")

    def test_deepseek_defaults(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            llm = OpenAICompatLLM()
            self.assertEqual(llm.base_url, "https://api.deepseek.com/v1")
            self.assertEqual(llm.model, "deepseek-chat")

    def test_explicit_args_win_over_env(self):
        llm = OpenAICompatLLM(base_url="http://y", api_key="k", model="m")
        self.assertEqual(llm.base_url, "http://y")
        self.assertEqual(llm.api_key, "k")
        self.assertEqual(llm.model, "m")


class ChatTests(unittest.TestCase):
    def test_no_api_key_raises(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="", model="m")
        with self.assertRaises(RuntimeError):
            llm.chat([{"role": "user", "content": "hi"}])

    def test_plain_reply(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        payload = {"choices": [{"message": {"content": "hello there"}}],
                   "usage": {"total_tokens": 3}}
        with mock.patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            resp = llm.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.content, "hello there")
        self.assertEqual(resp.tool_calls, [])
        self.assertEqual(resp.usage, {"total_tokens": 3})

    def test_tool_calls_parsed(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        payload = {"choices": [{"message": {
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "write_file",
                              "arguments": '{"path": "a.py", "content": "x"}'}},
            ],
        }}]}
        with mock.patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            resp = llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
        self.assertEqual(len(resp.tool_calls), 1)
        call = resp.tool_calls[0]
        self.assertIsInstance(call, ToolCall)
        self.assertEqual(call.name, "write_file")
        self.assertEqual(call.arguments, {"path": "a.py", "content": "x"})

    def test_tool_call_arguments_dict_passthrough(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        # Some servers return arguments already-decoded as a dict.
        payload = {"choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}},
        ]}}]}
        with mock.patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            resp = llm.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.tool_calls[0].arguments, {"a": 1})

    def test_malformed_tool_call_arguments_degrade(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        payload = {"choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": "{not json"}},
        ]}}]}
        with mock.patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            resp = llm.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.tool_calls[0].arguments, {"_raw_arguments": "{not json"})

    def test_non_object_arguments_wrapped_in_value(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        # arguments decodes to a JSON array (not an object) -> wrapped in {"value": ...}
        payload = {"choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": "[1, 2, 3]"}},
        ]}}]}
        with mock.patch("urllib.request.urlopen", return_value=_fake_response(payload)):
            resp = llm.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.tool_calls[0].arguments, {"value": [1, 2, 3]})

    def test_http_error_surfaces_server_message(self):
        import urllib.error
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")

        class _Err(urllib.error.HTTPError):
            def __init__(self):
                super().__init__("http://x", 500, "err", {}, None)

            def read(self):
                return b"server said no"

        with mock.patch("urllib.request.urlopen", side_effect=_Err()):
            with self.assertRaises(RuntimeError) as ctx:
                llm.chat([{"role": "user", "content": "hi"}])
        self.assertIn("500", str(ctx.exception))
        self.assertIn("server said no", str(ctx.exception))

    def test_network_error_surfaces_reason(self):
        import urllib.error
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(RuntimeError) as ctx:
                llm.chat([{"role": "user", "content": "hi"}])
        self.assertIn("connection refused", str(ctx.exception))

    def test_request_shape_includes_tools(self):
        llm = OpenAICompatLLM(base_url="http://x", api_key="k", model="m")
        payload = {"choices": [{"message": {"content": "ok"}}]}
        captured = {}

        def fake_open(req, timeout=None):
            captured["data"] = json.loads(req.data.decode("utf-8"))
            captured["headers"] = dict(req.headers)
            return _fake_response(payload)

        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
        self.assertEqual(captured["data"]["model"], "m")
        self.assertEqual(captured["data"]["temperature"], 0.2)
        self.assertEqual(captured["data"]["tools"], [{"type": "function"}])
        self.assertEqual(captured["data"]["tool_choice"], "auto")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer k")


if __name__ == "__main__":
    unittest.main(verbosity=2)
