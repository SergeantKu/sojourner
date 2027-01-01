"""Tests for the self-contained local chat page (no external dependencies)."""

from __future__ import annotations

import re
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.llm import ChatModel, LLMResponse  # noqa: E402
from sojourner.serve import build_server  # noqa: E402
from sojourner.ui import CHAT_HTML  # noqa: E402


class Stub(ChatModel):
    def chat(self, messages, tools=None, temperature=0.2):
        return LLMResponse(content="ok")


class UITests(unittest.TestCase):
    def test_html_is_self_contained(self):
        self.assertIn("<!DOCTYPE html>", CHAT_HTML)
        self.assertIn("/v1/chat/completions", CHAT_HTML)
        self.assertIn("/health", CHAT_HTML)
        # no external requests: any absolute URL must point at localhost
        for url in re.findall(r"https?://[^\"'\s<>]+", CHAT_HTML):
            host = re.sub(r"^https?://", "", url).split("/")[0].split(":")[0]
            self.assertIn(host, ("127.0.0.1", "localhost"), f"external URL found: {url}")
        self.assertNotIn("<script src", CHAT_HTML)
        # the mini page must signpost the full web platform
        self.assertIn("127.0.0.1:8766", CHAT_HTML)
        self.assertIn("banner", CHAT_HTML)

    def test_server_serves_ui_at_root(self):
        httpd = build_server(Stub(), model_name="sojourner-test", port=0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/", timeout=10) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("text/html", response.headers["Content-Type"])
                self.assertEqual(response.read().decode("utf-8"), CHAT_HTML)
            with urllib.request.urlopen(base + "/ui", timeout=10) as response:
                self.assertEqual(response.status, 200)
            with urllib.request.urlopen(base + "/health", timeout=10) as response:
                self.assertEqual(response.status, 200)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


class StreamingTests(unittest.TestCase):
    def test_stream_true_returns_openai_sse(self):
        import json as _json
        httpd = build_server(Stub(), model_name="sojourner-test", port=0)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            body = _json.dumps({"model": "sojourner-test", "stream": True,
                                "messages": [{"role": "user", "content": "hi"}]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                raw = resp.read().decode("utf-8")
            events = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
            self.assertEqual(events[-1], "[DONE]")
            chunks = [_json.loads(e) for e in events[:-1]]
            text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
            self.assertEqual(text, "ok")
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
