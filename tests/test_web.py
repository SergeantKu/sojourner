"""Offline tests for the standalone Sojourner AI web app (stdlib only)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.web import server  # noqa: E402


class StoreTests(unittest.TestCase):
    def test_crud_and_metadata_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = server.ConversationStore(Path(tmp) / "convs.json")
            self.assertEqual(store.list(), [])
            store.save({"id": "c1", "title": "第一条", "messages": [
                {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
            self.assertEqual(len(store.list()), 1)
            self.assertEqual(store.get("c1")["messages"][1]["content"], "hello")
            # Metadata-only update must not erase messages
            store.save({"id": "c1", "pinned": True})
            self.assertEqual(len(store.get("c1")["messages"]), 2)
            self.assertTrue(store.get("c1")["pinned"])
            self.assertTrue(store.delete("c1"))
            self.assertFalse(store.delete("c1"))

    def test_demo_reply_is_labelled_and_markdown(self):
        text = server.demo_reply([{"role": "user", "content": "写一个斐波那契函数"}])
        self.assertIn("演示模式", text)
        self.assertIn("```python", text)
        self.assertIn("def fibonacci", text)
        for topic, needle in (("你好", "我是 Sojourner"), ("帮我审查代码", "代码审查清单"),
                              ("写单元测试", "unittest 示例"), ("总结要点", "总结示例"),
                              ("拆解步骤", "任务拆解示例")):
            reply = server.demo_reply([{"role": "user", "content": topic}])
            self.assertIn("演示模式", reply, topic)
            self.assertIn(needle, reply, topic)

    def test_validation_and_sanitize(self):
        with self.assertRaises(ValueError):
            server.validate_messages([{"role": "hacker", "content": "x"}])
        with self.assertRaises(ValueError):
            server.validate_messages("not a list")
        s = server.sanitize_settings({"temperature": "abc", "max_tokens": "999999", "top_p": float("nan")})
        self.assertEqual(s["temperature"], 0.7)
        self.assertEqual(s["max_tokens"], 8192)
        self.assertEqual(s["top_p"], 0.95)
        with tempfile.TemporaryDirectory() as tmp:
            store = server.ConversationStore(Path(tmp) / "c.json")
            with self.assertRaises(ValueError):
                store.save({"id": "../evil", "messages": []})
            with self.assertRaises(ValueError):
                store.save({"id": "ok", "messages": [{"role": "user", "content": 42}]})

    def test_resolve_backend(self):
        self.assertEqual(server.resolve_backend({"backend": "demo"})[0], "demo")
        self.assertEqual(server.resolve_backend({"backend": "local"})[0], "local")
        self.assertEqual(server.resolve_backend({"backend": "custom", "api_base": "https://api.example.com/v1"})[0],
                         "custom")
        with self.assertRaises(ValueError):
            server.resolve_backend({"backend": "custom", "api_base": "file:///etc/passwd"})


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = server.ConversationStore(Path(cls.tmp.name) / "convs.json")
        cls.httpd = server.build_server(host="127.0.0.1", port=0, store=cls.store)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def _get(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), resp.headers

    def _post(self, path: str, payload: dict):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), resp.headers

    def test_static_and_config(self):
        status, body, headers = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("sojournerai.com", body)
        self.assertIn("Sojourner AI", body)
        self.assertNotIn("cdn.jsdelivr.net", body)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("script-src 'self'", headers.get("Content-Security-Policy", ""))
        for path in ("/static/styles.css", "/static/app.js", "/static/logo.svg", "/manifest.webmanifest"):
            s, _, _ = self._get(path)
            self.assertEqual(s, 200, path)
        s, body, _ = self._get("/api/config")
        self.assertEqual(s, 200)
        cfg = json.loads(body)
        self.assertEqual(cfg["domain"], "sojournerai.com")
        self.assertGreaterEqual(len(cfg["prompts"]), 4)
        self.assertIn("streaming", cfg["features"])

    def test_head_returns_headers_without_body(self):
        for path in ("/", "/api/health", "/static/logo.svg"):
            req = urllib.request.Request(self.base + path, method="HEAD")
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200, path)
                self.assertEqual(resp.read(), b"", path)
                self.assertGreater(int(resp.headers.get("Content-Length", "0")), 0, path)

    def test_path_traversal_blocked(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/static/../server.py")
        self.assertEqual(ctx.exception.code, 403)

    def test_conversations_api(self):
        s, body, _ = self._post("/api/conversations", {
            "id": "t1", "title": "测试", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)
        self.assertEqual(json.loads(body)["conversation"]["id"], "t1")
        s, body, _ = self._get("/api/conversations")
        self.assertEqual(json.loads(body)["conversations"][0]["title"], "测试")
        s, body, _ = self._get("/api/conversations/t1")
        self.assertEqual(json.loads(body)["conversation"]["messages"][0]["content"], "hi")
        req = urllib.request.Request(self.base + "/api/conversations/t1", method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)

    def test_health_reports_local_probe(self):
        s, body, _ = self._get("/api/health")
        self.assertEqual(s, 200)
        data = json.loads(body)
        self.assertEqual(data["domain"], "sojournerai.com")
        self.assertIn("local_available", data)
        self.assertIsInstance(data["local_available"], bool)

    def test_search_and_clear_all(self):
        self._post("/api/conversations", {"id": "s1", "title": "甲", "messages": [
            {"role": "user", "content": "LoRA 显存优化"}]})
        self._post("/api/conversations", {"id": "s2", "title": "乙", "messages": [
            {"role": "user", "content": "今天天气"}]})
        s, body, _ = self._get("/api/conversations?q=" + urllib.parse.quote("显存"))
        self.assertEqual(s, 200)
        ids = [c["id"] for c in json.loads(body)["conversations"]]
        self.assertEqual(ids, ["s1"])
        req = urllib.request.Request(self.base + "/api/conversations", method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(json.loads(resp.read().decode("utf-8"))["cleared"], 2)
        _, body, _ = self._get("/api/conversations")
        self.assertEqual(json.loads(body)["conversations"], [])

    def test_bad_request_rejected(self):
        req = urllib.request.Request(
            self.base + "/api/conversations",
            data=json.dumps({"id": "../bad", "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)
        s, body, _ = self._post("/api/chat", {
            "messages": [{"role": "user", "content": "hi"}], "backend": "demo",
            "settings": {"temperature": "oops", "max_tokens": 999999}, "stream": False})
        self.assertEqual(s, 200)
        self.assertIn("演示模式", json.loads(body)["choices"][0]["message"]["content"])

    def test_chat_json_and_sse(self):
        s, body, _ = self._post("/api/chat", {
            "messages": [{"role": "user", "content": "hi"}], "backend": "demo", "stream": False})
        self.assertEqual(s, 200)
        self.assertIn("演示模式", json.loads(body)["choices"][0]["message"]["content"])
        s, body, headers = self._post("/api/chat", {
            "messages": [{"role": "user", "content": "hi"}], "backend": "demo", "stream": True})
        self.assertEqual(s, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertIn("data:", body)
        self.assertIn("[DONE]", body)


if __name__ == "__main__":
    unittest.main()
