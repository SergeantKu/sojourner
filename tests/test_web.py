"""Offline tests for the standalone Sojourner AI web app (stdlib only)."""

from __future__ import annotations

import http.client
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.web import server  # noqa: E402
from sojourner.web.evolution_jobs import MODES, EvolutionManager  # noqa: E402


class EvolutionImportTests(unittest.TestCase):
    @staticmethod
    def _record(content="done"):
        return {"messages": [
            {"role": "system", "content": "You are Sojourner."},
            {"role": "user", "content": "make a file"},
            {"role": "assistant", "content": content},
        ]}

    def test_import_dedups_and_reports_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            good = self._record()
            result = evo.import_sft([good, {"messages": [{"role": "user", "content": "hi"}]},
                                    "not-a-dict", {"messages": [{"role": "assistant"}]}])
            self.assertEqual(result["received"], 4)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["imported"], 1)
            self.assertEqual(result["invalid"], 3)
            self.assertEqual(len(result["errors"]), 3)
            pool = (Path(tmp) / "data" / "auto_sft.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len([l for l in pool.splitlines() if l.strip()]), 1)
            # a re-import of the same transcript counts as duplicate, not a new line
            again = evo.import_sft([self._record()])
            self.assertEqual(again["imported"], 0)
            self.assertEqual(again["duplicates"], 1)
            self.assertEqual(again["invalid"], 0)

    def test_import_rejects_bad_payload_and_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            with self.assertRaises(ValueError):
                evo.import_sft([])
            with self.assertRaises(ValueError):
                evo.import_sft([self._record()] * 501)
            disabled = EvolutionManager(root=Path(tmp), enabled=False)
            with self.assertRaises(PermissionError):
                disabled.import_sft([self._record()])


class PublicBindTests(unittest.TestCase):
    def test_loopback_and_lan_are_personal_but_wildcards_are_public(self):
        # loopback and hostname
        self.assertFalse(server._is_public_bind("127.0.0.1"))
        self.assertFalse(server._is_public_bind("localhost"))
        self.assertFalse(server._is_public_bind("::1"))
        self.assertFalse(server._is_public_bind("[::1]"))
        self.assertFalse(server._is_public_bind(""))
        # private LAN bind: phones/tablets on the same Wi-Fi, still a personal deployment
        self.assertFalse(server._is_public_bind("192.168.1.20"))
        self.assertFalse(server._is_public_bind("10.0.0.5"))
        self.assertFalse(server._is_public_bind("172.16.3.4"))
        self.assertFalse(server._is_public_bind("172.31.255.9"))
        # unspecified / unknown hosts could face any network: conservative default
        self.assertTrue(server._is_public_bind("0.0.0.0"))
        self.assertTrue(server._is_public_bind("::"))
        self.assertTrue(server._is_public_bind("example.com"))
        self.assertTrue(server._is_public_bind("8.8.8.8"))

    def test_evolution_env_override_enables_on_wildcard_bind(self):
        """Launch scripts set SOJOURNER_EVOLUTION=1; the same env override must
        enable evolution even when the server binds 0.0.0.0 for phone/tablet access."""
        import os
        import unittest.mock
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.dict(os.environ, {"SOJOURNER_EVOLUTION": "1"}):
                evo = EvolutionManager(root=Path(tmp), public_host=True)
                self.assertTrue(evo.enabled)
            with unittest.mock.patch.dict(os.environ, {"SOJOURNER_EVOLUTION": "0"}):
                evo = EvolutionManager(root=Path(tmp), public_host=True)
                self.assertFalse(evo.enabled)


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
        # per-message length cap
        with self.assertRaises(ValueError):
            server.validate_messages([{"role": "user", "content": "x" * (server.MAX_MESSAGE_CHARS + 1)}])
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

    def test_trim_history_keeps_newest_and_system(self):
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "old1" * 1000},
                {"role": "user", "content": "old2" * 1000},
                {"role": "user", "content": "newest"}]
        trimmed = server.trim_history(msgs, budget=200)
        self.assertEqual(trimmed[0]["role"], "system")
        self.assertEqual(trimmed[-1]["content"], "newest")
        # the huge old messages are dropped
        self.assertNotIn("old1" * 1000, [m["content"] for m in trimmed])

    def test_trim_history_noop_within_budget(self):
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        self.assertEqual(server.trim_history(msgs, budget=1000), msgs)

    def test_trim_history_empty(self):
        self.assertEqual(server.trim_history([], budget=100), [])

    def test_auto_title_cleans_markdown_and_code(self):
        self.assertEqual(server.auto_title(""), "新对话")
        self.assertEqual(server.auto_title("```python\nprint(1)\n```"), "新对话")
        # code block stripped, sentence split on punctuation
        self.assertEqual(server.auto_title("帮我写一个脚本。要求如下：```python\nx=1\n```"), "帮我写一个脚本")
        # markdown symbols removed, whitespace collapsed
        self.assertEqual(server.auto_title("# 标题 **重点** - 内容"), "标题 重点 内容")
        # long input truncated to limit (24 chars)
        self.assertEqual(server.auto_title("这是一个非常非常非常非常非常非常非常非常长的标题句子"), "这是一个非常非常非常非常非常非常非常非常长的标题")
        self.assertEqual(len(server.auto_title("x" * 100)), 24)
        # inline code stripped, sentence split on ';'
        self.assertEqual(server.auto_title("`const x = 1;` 请解释这段代码"), "const x = 1")

    def test_store_auto_titles_from_first_user_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = server.ConversationStore(Path(tmp) / "c.json")
            saved = store.save({"id": "t1", "title": "新对话", "messages": [
                {"role": "user", "content": "帮我写一个快速排序。要求用 Python"},
            ]})
            self.assertEqual(saved["title"], "帮我写一个快速排序")
            # explicit title is preserved
            saved2 = store.save({"id": "t2", "title": "我的标题", "messages": [
                {"role": "user", "content": "hello"},
            ]})
            self.assertEqual(saved2["title"], "我的标题")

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
        self.assertIn("sojourner-ai.com", body)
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
        self.assertEqual(cfg["domain"], "sojourner-ai.com")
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
        self.assertEqual(data["domain"], "sojourner-ai.com")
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

    def test_oversized_message_is_400(self):
        req = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps({"messages": [{"role": "user",
                                           "content": "x" * (server.MAX_MESSAGE_CHARS + 1)}],
                             "backend": "demo", "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=15)
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("exceeds", ctx.exception.read().decode("utf-8", "replace"))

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
        self.assertIsNone(headers.get("Access-Control-Allow-Origin"))

    def _cross_origin_status(self, method: str, path: str, headers: dict,
                             body: str | None = None) -> int | None:
        """Return the response status, or None if Windows aborted the refused connection."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            resp.read()
            self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
            return status
        except ConnectionAbortedError:
            # Windows may abort a connection the server rejected before reading it;
            # that still proves the request was refused, just less gracefully.
            return None
        finally:
            conn.close()

    def test_proxy_forwarded_host_allows_custom_domain(self):
        # Caddy/cloudflared may rewrite Host to the loopback upstream; the
        # browser Origin stays https://sojourner-ai.com.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", "/api/conversations", headers={
                "Host": f"127.0.0.1:{self.port}",
                "X-Forwarded-Host": "sojourner-ai.com",
                "Origin": "https://sojourner-ai.com",
                "Sec-Fetch-Site": "same-origin"})
            resp = conn.getresponse(); resp.read()
            self.assertEqual(resp.status, 200)
        finally:
            conn.close()
        # Forged forwarded host from a public bind is not trusted
        status = self._cross_origin_status("GET", "/api/conversations", {
            "Host": "sojourner-ai.com",
            "X-Forwarded-Host": "evil.example",
            "Origin": "https://evil.example"})
        if status is not None:
            self.assertEqual(status, 403)

    def test_cross_origin_requests_forbidden(self):
        host = f"127.0.0.1:{self.port}"
        for method, path in (("GET", "/api/conversations"), ("POST", "/api/chat"),
                             ("DELETE", "/api/conversations"), ("OPTIONS", "/api/chat")):
            headers = {"Origin": "http://evil.example", "Content-Type": "application/json"}
            status = self._cross_origin_status(method, path, headers,
                                               body="{}" if method == "POST" else None)
            if status is not None:
                self.assertEqual(status, 403, f"{method} {path}")

        status = self._cross_origin_status("GET", "/api/conversations",
                                           {"Sec-Fetch-Site": "cross-site"})
        if status is not None:
            self.assertEqual(status, 403)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/api/conversations",
                     headers={"Origin": "http://" + host, "Sec-Fetch-Site": "same-origin"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
        resp.read()
        conn.close()

    def test_invalid_content_length_and_json_constants(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest("POST", "/api/conversations")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "-1")
        conn.endheaders()
        resp = conn.getresponse()
        self.assertEqual(resp.status, 400)
        resp.read()
        conn.close()

        req = urllib.request.Request(
            self.base + "/api/conversations",
            data=b'{"id":"x","pinned":NaN}', headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)

    def _expect_error(self, method, path, code, body=None):
        req = urllib.request.Request(self.base + path, data=body, method=method)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, code, f"{method} {path}")

    def test_unknown_paths_return_404(self):
        self._expect_error("GET", "/no/such/route", 404)
        self._expect_error("POST", "/api/nope", 404, b"{}")

    def test_chat_empty_messages_is_400(self):
        self._expect_error("POST", "/api/chat", 400, b'{"messages": [], "stream": false}')
        self._expect_error("POST", "/api/chat", 400, b'{"messages": "not-a-list", "stream": false}')

    def test_conversation_get_404(self):
        self._expect_error("GET", "/api/conversations/does-not-exist", 404)

    def test_evolution_job_get_404(self):
        self._expect_error("GET", "/api/evolution/jobs/no-such-job", 404)

    def test_evolution_stream_404(self):
        self._expect_error("GET", "/api/evolution/stream?job=no-such-job", 404)

    def test_evolution_cancel_404(self):
        self._expect_error("POST", "/api/evolution/jobs/no-such-job/cancel", 404, b"{}")

    def test_data_paste_non_string_content_400(self):
        self._expect_error("POST", "/api/data/paste", 400,
                           b'{"name": "x.txt", "content": 123}')

    def test_data_run_without_dataset_runs_on_empty_frame(self):
        # dataset_id omitted -> empty columns/rows, code still runs (returns 200).
        s, body, _ = self._post("/api/data/run", {"code": "result = 1 + 1"})
        self.assertEqual(s, 200)
        run = json.loads(body)["run"]
        self.assertFalse(run.get("error"))

    def test_data_dataset_unknown_action_404(self):
        # Upload a dataset, then hit its action endpoint with an unknown action.
        s, body, _ = self._post("/api/data/paste", {"name": "d.csv", "content": "a,b\n1,2\n"})
        did = json.loads(body)["dataset"]["id"]
        self._expect_error("POST", f"/api/data/datasets/{did}/bogus", 404, b'{}')

    def test_data_dataset_get_404(self):
        self._expect_error("GET", "/api/data/datasets/no-such-id", 404)

    def test_delete_conversation_404_and_unknown_path(self):
        # deleting a non-existent conversation -> 404
        self._expect_error("DELETE", "/api/conversations/no-such-conv", 404)
        # deleting an unknown path -> 404
        self._expect_error("DELETE", "/api/no/such/route", 404)


class EvolutionCommandTests(unittest.TestCase):
    def test_command_clamps_options_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            cmd = evo._command("full", {"per_cycle": 999, "eval_limit": 0, "eval_max_steps": 99,
                                        "max_steps": 1000, "device": "cpu"})
            self.assertEqual(cmd[cmd.index("--per-cycle") + 1], "24")
            self.assertEqual(cmd[cmd.index("--eval-limit") + 1], "1")
            self.assertEqual(cmd[cmd.index("--eval-max-steps") + 1], "32")
            self.assertEqual(cmd[cmd.index("--max-steps") + 1], "100")
            self.assertEqual(cmd[cmd.index("--device") + 1], "cpu")
            self.assertIn("--eval-baseline", cmd)
            dry = evo._command("dry-run", {"cycles": 999})
            self.assertEqual(dry[dry.index("--cycles") + 1], "5")
            self.assertIn("--dry-run", dry)

    def test_endless_command_and_graceful_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            cmd = evo._command("endless", {"stall_limit": 99, "max_steps": 12})
            self.assertIn("--endless", cmd)
            self.assertEqual(cmd[cmd.index("--stall-limit") + 1], "10")
            self.assertIn("--eval-baseline", cmd)
            self.assertNotIn("--cycles", cmd)

            # cancel on an endless job writes STOP and never force-kills within grace
            job = {"id": "j", "mode": "endless", "status": "running", "started": "t",
                   "finished": None, "exit_code": None, "lines": [], "command": "x",
                   "result": None}
            evo.jobs["j"] = job
            killed = []

            class FakeProc:
                def poll(self):
                    return None

                def wait(self, timeout=None):
                    killed.append(("wait", timeout))
                    raise subprocess.TimeoutExpired("proc", timeout)

                def terminate(self):
                    killed.append("terminate")

                def kill(self):
                    killed.append("kill")

            evo._proc = FakeProc()
            evo.cancel("j")
            self.assertTrue((evo.state_dir() / "STOP").is_file())
            self.assertIn(("wait", 5), killed)
            self.assertNotIn("terminate", killed)
            self.assertEqual(job["status"], "cancelled")

            # a fresh endless start clears a stale STOP file; run with a fake executor
            # so no real evolve subprocess (which would touch the real checkout) starts.
            (evo.state_dir() / "STOP").write_text("stale", encoding="utf-8")
            evo._proc = None
            finished = threading.Event()

            def fake_execute(jid, cmd):
                evo._append(jid, "[test] fake executor; no real subprocess")
                with evo._lock:
                    evo.jobs[jid].update(status="done", finished="t", exit_code=0)
                finished.set()

            evo._execute = fake_execute
            started = evo.start({"mode": "endless", "stall_limit": 2})
            self.assertEqual(started["mode"], "endless")
            self.assertFalse((evo.state_dir() / "STOP").exists())
            self.assertTrue(finished.wait(timeout=5))
            evo.cancel(started["id"])

    def test_invalid_option_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            with self.assertRaises(ValueError):
                evo.start({"mode": "dry-run", "per_cycle": "abc"})
            self.assertIsNone(evo.status()["running"])

    def test_stats_aggregates_builders_and_promotions(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            state_dir = evo.state_dir()
            state_dir.mkdir(parents=True)
            (state_dir / "state.json").write_text(
                json.dumps({"cycles": 2}), encoding="utf-8")
            lines = [
                {"cycle": 1, "mode": "full", "decision": {"promoted": False},
                 "synthesis": {"per_builder": {"cli": {"generated": 3, "verified": 3},
                                               "data": {"generated": 3, "verified": 0}}}},
                {"cycle": 2, "mode": "full", "decision": {"promoted": True},
                 "synthesis": {"per_builder": {"cli": {"generated": 2, "verified": 1}}}},
                {"cycle": 0, "mode": "verify-only", "synthesis": {}},
                {"type": "baseline"},
            ]
            (state_dir / "history.jsonl").write_text(
                "\n".join(json.dumps(e) for e in lines) + "\n", encoding="utf-8")
            stats = evo.stats()
            self.assertEqual(stats["cycles"], 2)
            self.assertEqual(stats["promotions"], 1)
            self.assertEqual(stats["full_cycles"], 2)
            self.assertEqual(stats["per_builder"]["cli"],
                             {"generated": 5, "verified": 4, "pass_rate": 0.8})
            self.assertEqual(stats["per_builder"]["data"],
                             {"generated": 3, "verified": 0, "pass_rate": 0.0})
            # weight formula matches sojourner.evolution.curriculum (0.4 + pass rate)
            self.assertEqual(stats["curriculum_weights"], {"cli": 1.2, "data": 0.4})
            # stats must also surface in the status payload the web UI consumes
            self.assertEqual(evo.status()["stats"]["promotions"], 1)

    def test_stats_empty_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), enabled=True)
            stats = evo.stats()
            self.assertEqual(stats["cycles"], 0)
            self.assertIsNone(stats["curriculum_weights"])
            self.assertEqual(stats["per_builder"], {})


class DownloadHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "README.md").write_text("# Sojourner\n", encoding="utf-8")
        (root / "LICENSE").write_text("MIT\n", encoding="utf-8")
        (root / "sojourner/web/data").mkdir(parents=True)
        (root / "sojourner/web/data" / "conversations.json").write_text(
            '{"conversations": {}}', encoding="utf-8")
        cls.cache = root / "cache"
        cls.httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(root / "convs.json"),
                                        downloads_root=root, downloads_cache=cls.cache)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def _request(self, method, path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        status, hdrs = resp.status, resp.headers
        conn.close()
        return status, hdrs, body

    def test_catalog_and_source_download(self):
        status, _, body = self._request("GET", "/api/downloads")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["license"], "MIT")
        self.assertTrue(any(i["kind"] == "source" for i in data["items"]))
        self.assertTrue(all(i["url"].startswith("/downloads/") for i in data["items"]))

        status, hdrs, body = self._request("GET", "/downloads/" + data["items"][0]["name"])
        self.assertEqual(status, 200)
        self.assertIn("attachment;", hdrs.get("Content-Disposition", ""))
        self.assertEqual(hdrs.get("Accept-Ranges"), "bytes")
        self.assertEqual(len(body), int(hdrs["Content-Length"]))
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            names = zf.namelist()
            self.assertTrue(any(n.endswith("/README.md") for n in names))
            self.assertFalse(any("conversations.json" in n for n in names))

    def test_script_download_head_and_range(self):
        status, hdrs, body = self._request("GET", "/downloads/start-windows.bat")
        self.assertEqual(status, 200)
        self.assertIn(b"HOST=0.0.0.0", body)
        self.assertEqual(int(hdrs["Content-Length"]), len(body))

        status, hdrs, body = self._request("HEAD", "/downloads/start-windows.bat")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertGreater(int(hdrs["Content-Length"]), 0)

        status, hdrs, body = self._request("GET", "/downloads/start-windows.bat",
                                           {"Range": "bytes=0-9"})
        self.assertEqual(status, 206)
        self.assertEqual(body, b"@echo off\n")
        self.assertTrue(hdrs.get("Content-Range", "").startswith("bytes 0-9/"))

        status, _, _ = self._request("GET", "/downloads/start-windows.bat",
                                     {"Range": "bytes=99999999-"})
        self.assertEqual(status, 416)

    def test_invalid_paths_and_cross_origin(self):
        for path in ("/downloads/../../server.py", "/downloads/unknown.zip",
                     "/downloads/sojourner-1.5b-merged.zip"):
            status, _, _ = self._request("GET", path)
            self.assertEqual(status, 404, path)
        status, _, _ = self._request("GET", "/downloads/start-linux.sh",
                                     {"Origin": "http://evil.example"})
        self.assertEqual(status, 403)


class FakeEvolutionManager(EvolutionManager):
    """Exercises the HTTP/SSE plumbing without spawning a real training subprocess."""

    def __init__(self, root, enabled=True):
        super().__init__(root=root, enabled=enabled)
        self.started = []

    def start(self, payload):
        mode = str(payload.get("mode") or "dry-run")
        if mode not in MODES:
            raise ValueError("bad mode")
        if not self.enabled:
            raise PermissionError("disabled")
        job = {"id": "job1", "mode": mode, "status": "done", "started": "2027-01-01T00:00:00",
               "finished": "2027-01-01T00:00:01", "exit_code": 0,
               "lines": ["[test] evolution ok"], "command": "fake", "result": None}
        self.jobs["job1"] = job
        self.started.append(mode)
        return dict(job)


class EvolutionWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "evolution").mkdir()
        (root / "evolution" / "state.json").write_text(
            json.dumps({"version": 1, "cycles": 2, "best": {"passed": 0, "total": 2}}), encoding="utf-8")
        (root / "evolution" / "history.jsonl").write_text(
            json.dumps({"cycle": 2, "decision": {"promoted": False, "reason": "no improvement"}}) + "\n",
            encoding="utf-8")
        (root / "data").mkdir()
        (root / "data" / "sft.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
        cls.manager = FakeEvolutionManager(root)
        cls.httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(root / "convs.json"),
                                        evolution=cls.manager)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def test_status_reports_state_history_and_counts(self):
        with urllib.request.urlopen(self.base + "/api/evolution", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(data["enabled"])
        self.assertEqual(data["state"]["cycles"], 2)
        self.assertEqual(len(data["history"]), 1)
        self.assertEqual(data["counts"]["seed_sft"], 1)
        self.assertIn("dry-run", data["modes"])

    def test_start_job_and_stream(self):
        req = urllib.request.Request(self.base + "/api/evolution",
                                     data=json.dumps({"mode": "dry-run"}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 202)
            job = json.loads(resp.read().decode("utf-8"))["job"]
        self.assertEqual(job["status"], "done")
        with urllib.request.urlopen(self.base + "/api/evolution/jobs/job1", timeout=10) as resp:
            self.assertEqual(json.loads(resp.read().decode("utf-8"))["job"]["id"], "job1")
        with urllib.request.urlopen(self.base + "/api/evolution/stream?job=job1", timeout=10) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            body = resp.read().decode("utf-8")
        self.assertIn("[test] evolution ok", body)
        self.assertIn("[DONE]", body)
        req = urllib.request.Request(self.base + "/api/evolution/jobs/job1/cancel", method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)

    def test_invalid_mode_rejected(self):
        req = urllib.request.Request(self.base + "/api/evolution",
                                     data=json.dumps({"mode": "rm -rf"}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 400)

    def test_real_job_runner_does_not_deadlock(self):
        """Regression: _execute used to call _append while holding a non-reentrant lock."""
        import sys as _sys
        import time as _time
        with tempfile.TemporaryDirectory() as tmp:
            class EchoEvolution(EvolutionManager):
                def _command(self, mode, opts):
                    return [_sys.executable, "-c", "print('evolution ok')"]

            manager = EchoEvolution(root=Path(tmp), enabled=True)
            job = manager.start({"mode": "dry-run"})
            deadline = _time.time() + 10
            while _time.time() < deadline:
                snapshot = manager.get_job(job["id"])
                self.assertIn("enabled", manager.status())
                if snapshot["status"] in ("done", "failed", "cancelled"):
                    break
                _time.sleep(0.1)
            self.assertEqual(snapshot["status"], "done")
            self.assertEqual(snapshot["exit_code"], 0)
            self.assertIn("evolution ok", snapshot["lines"])
            self.assertTrue(any(l.startswith("[runner] status=done") for l in snapshot["lines"]))

    def test_public_host_disables_evolution_unless_opted_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            evo = EvolutionManager(root=Path(tmp), public_host=True)
            self.assertFalse(evo.enabled)

    def test_disabled_evolution_start_is_403(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disabled = FakeEvolutionManager(root, enabled=False)
            httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(root / "c.json"),
                                        evolution=disabled)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                req = urllib.request.Request(base + "/api/evolution",
                                             data=json.dumps({"mode": "dry-run"}).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
                self.assertEqual(ctx.exception.code, 403)
                # sft-import on a disabled manager also 403s
                req2 = urllib.request.Request(base + "/api/evolution/sft-import",
                                              data=json.dumps({"records": [{"messages": []}]}).encode(),
                                              headers={"Content-Type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(req2, timeout=10)
                self.assertEqual(ctx2.exception.code, 403)
            finally:
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=3)

    def test_running_job_start_is_409(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = FakeEvolutionManager(root, enabled=True)
            httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(root / "c.json"),
                                        evolution=manager)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with mock.patch.object(manager, "start", side_effect=RuntimeError("已有任务在运行")):
                    req = urllib.request.Request(base + "/api/evolution",
                                                 data=json.dumps({"mode": "dry-run"}).encode(),
                                                 headers={"Content-Type": "application/json"}, method="POST")
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req, timeout=10)
                    self.assertEqual(ctx.exception.code, 409)
            finally:
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=3)


class CompanionWebTests(unittest.TestCase):
    """`sojourner launch` also serves the full platform next to the model API."""

    def test_start_companion_web_serves_full_platform(self):
        from sojourner.cli import start_companion_web
        httpd = start_companion_web(0)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                body = r.read().decode("utf-8")
            self.assertIn('id="sidebar"', body)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/evolution", timeout=5) as r:
                data = json.load(r)
            self.assertIn("endless", data["modes"])
        finally:
            httpd.shutdown()
            httpd.server_close()



class ChatModesTests(unittest.TestCase):
    """全网搜索 + 深度思考 chat pipeline, fully offline."""

    def setUp(self):
        from unittest import mock
        self.mock = mock

    class FakeResp(io.BytesIO):
        headers = {"Content-Type": "application/json"}

    def test_web_search_injects_citable_context(self):
        result = {"query": "sojourner", "provider": "bing", "error": None,
                  "results": [{"title": "Sojourner", "url": "https://a.example",
                               "snippet": "local AI"}]}
        captured = {}

        def fake_search(query, limit=5):
            captured["query"] = query
            return result

        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return self.FakeResp(json.dumps({
                "choices": [{"message": {"content": "答案 [1]"}}]}).encode())

        with self.mock.patch.object(server.web_search, "search", fake_search), \
             self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "demo", "web_search": True}))
        self.assertEqual(captured["query"], "sojourner 是什么")
        search_chunks = [c["sojourner_search"] for c in chunks if c.get("sojourner_search")]
        self.assertTrue(search_chunks)
        self.assertEqual(search_chunks[0]["provider"], "bing")
        self.assertTrue(any((c.get("choices") or [{}])[0].get("delta", {}).get("content")
                            for c in chunks))
        # demo backend short-circuits before upstream; run a custom one to assert injection
        with self.mock.patch.object(server.web_search, "search", fake_search), \
             self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "web_search": True}))
        text = captured["payload"]["messages"][-1]["content"]
        self.assertIn("[1] Sojourner", text)
        self.assertIn("https://a.example", text)

    def test_deep_think_demo_emits_reasoning_deltas(self):
        chunks = list(server.iter_chat_chunks(
            {"messages": [{"role": "user", "content": "你好"}],
             "backend": "demo", "deep_think": True}))
        reasoning = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("reasoning_content", "")
                            for c in chunks)
        self.assertIn("本地演示推理", reasoning)
        self.assertTrue(any((c.get("choices") or [{}])[0].get("delta", {}).get("content")
                            for c in chunks))

    def test_reasoning_content_from_upstream_is_forwarded(self):
        def fake_upstream(base_url, api_key, payload):
            return ChatModesTests.FakeResp(json.dumps({"choices": [{"message": {
                "content": "答案", "reasoning_content": "先思考再回答"}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        reasoning = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("reasoning_content", "")
                            for c in chunks)
        self.assertIn("先思考", reasoning)

    def test_local_backend_asks_for_deep_think(self):
        captured = {}
        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return ChatModesTests.FakeResp(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "local", "deep_think": True}))
        self.assertTrue(captured["payload"]["deep_think"])

    def test_deep_think_web_search_runs_multiple_rounds(self):
        calls = []

        def fake_many(queries, limit=5, fetcher=None, cap=8):
            calls.append(queries)
            return {"query": queries[0], "queries": queries, "rounds": len(queries),
                    "provider": "bing", "error": None,
                    "results": [
                        {"title": "A", "url": "https://a.example", "snippet": "alpha"},
                        {"title": "B", "url": "https://b.example", "snippet": "beta"}]}

        with self.mock.patch.object(server.web_search, "search_many", fake_many):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "demo", "web_search": True, "deep_think": True}))
        info = [c["sojourner_search"] for c in chunks if c.get("sojourner_search")][0]
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(info["rounds"], 2)
        self.assertEqual(len(info["results"]), 2)
        self.assertEqual(info["queries"], calls[0])
        reasoning = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("reasoning_content", "")
                            for c in chunks)
        self.assertIn("本地演示推理", reasoning)
        self.assertIn("检索流程记录", reasoning)
        self.assertIn("计划检索", reasoning)
        self.assertTrue(any((c.get("choices") or [{}])[0].get("delta", {}).get("content")
                            for c in chunks))

    def test_combined_mode_injects_merged_sources_into_upstream(self):
        captured = {}

        def fake_many(queries, limit=5, fetcher=None, cap=8):
            return {"query": queries[0], "queries": queries, "rounds": 3,
                    "provider": "bing", "error": None,
                    "results": [{"title": f"T{i}", "url": f"https://x.example/{i}",
                                 "snippet": "s"} for i in range(1, 4)]}

        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return ChatModesTests.FakeResp(json.dumps({
                "choices": [{"message": {"content": "答案 [1][3]",
                                         "reasoning_content": "模型本地分析"}}]}).encode())

        with self.mock.patch.object(server.web_search, "search_many", fake_many), \
             self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "web_search": True, "deep_think": True}))
        text = captured["payload"]["messages"][-1]["content"]
        self.assertIn("[3] T3", text)
        self.assertIn("经 3 轮检索", text)
        reasoning = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("reasoning_content", "")
                            for c in chunks)
        self.assertIn("检索流程记录", reasoning)
        self.assertIn("模型本地分析", reasoning)
        self.assertLess(reasoning.index("检索流程记录"), reasoning.index("模型本地分析"))

    def test_combined_mode_appends_labelled_citations_when_model_omits_them(self):
        def fake_many(queries, limit=5, fetcher=None, cap=8):
            return {"query": queries[0], "queries": queries, "rounds": 2,
                    "provider": "bing", "error": None,
                    "results": [{"title": "A", "url": "https://a.example", "snippet": ""},
                                {"title": "B", "url": "https://b.example", "snippet": ""}]}
        def fake_upstream(base_url, api_key, payload):
            return ChatModesTests.FakeResp(json.dumps({
                "choices": [{"message": {"content": "没有角标的回答"}}]}).encode())
        with self.mock.patch.object(server.web_search, "search_many", fake_many), \
             self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "web_search": True, "deep_think": True}))
        content = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                          for c in chunks)
        self.assertIn("没有角标的回答", content)
        self.assertIn("平台根据联网检索结果自动附上", content)
        self.assertIn("[2] B — https://b.example", content)
        self.assertEqual(server._citation_footer({"results": [{"title": "A", "url": "u"}]},
                                                 "答案 [1]"), "")
        self.assertEqual(server._citation_footer(None, "答案"), "")

    def test_combined_mode_sse_stream_appends_citation_footer_in_chunks(self):
        # Upstream streams SSE (Content-Type: text/event-stream) and the model
        # omits citation markers; the platform must append the labelled footer
        # as its own delta chunks after the model's streamed content.
        def fake_many(queries, limit=5, fetcher=None, cap=8):
            return {"query": queries[0], "queries": queries, "rounds": 2,
                    "provider": "bing", "error": None,
                    "results": [{"title": "A", "url": "https://a.example", "snippet": ""},
                                {"title": "B", "url": "https://b.example", "snippet": ""}]}

        class SseResp(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}

        sse_body = (
            "data: " + json.dumps({"choices": [{"delta": {"content": "没有角标的"}}]}) + "\n\n"
            "data: " + json.dumps({"choices": [{"delta": {"content": "回答"}}]}) + "\n\n"
            "data: [DONE]\n\n"
        )

        def fake_upstream(base_url, api_key, payload):
            return SseResp(sse_body.encode("utf-8"))

        with self.mock.patch.object(server.web_search, "search_many", fake_many), \
             self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "sojourner 是什么"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "web_search": True, "deep_think": True}))
        content = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                          for c in chunks)
        self.assertIn("没有角标的回答", content)
        self.assertIn("平台根据联网检索结果自动附上", content)
        self.assertIn("[2] B — https://b.example", content)
        # The footer arrives as its own backend-labelled chunks after content.
        backend_chunks = [c for c in chunks if c.get("sojourner_backend") == "custom"]
        self.assertTrue(backend_chunks)


    def test_permission_tier_is_echoed_and_normalised(self):
        def fake_upstream(base_url, api_key, payload):
            return ChatModesTests.FakeResp(json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "permission": "full"}))
        perm = [c["sojourner_permission"] for c in chunks if c.get("sojourner_permission")]
        self.assertTrue(perm)
        self.assertEqual(perm[0]["tier"], "full")

        # invalid / missing tiers fall back to "ask"
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "permission": "everything"}))
        perm = [c["sojourner_permission"] for c in chunks if c.get("sojourner_permission")]
        self.assertEqual(perm[0]["tier"], "ask")

    def test_search_api_endpoints(self):
        from unittest import mock
        fake = {"query": "q", "provider": "bing", "results": [], "error": None}
        with tempfile.TemporaryDirectory() as tmp:
            httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(Path(tmp) / "c.json"),
                                        downloads_root=Path(tmp), downloads_cache=Path(tmp))
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                with mock.patch.object(server.web_search, "search", return_value=fake):
                    with urllib.request.urlopen(base + "/api/search?q=hello", timeout=10) as r:
                        self.assertEqual(json.load(r)["provider"], "bing")
                    req = urllib.request.Request(
                        base + "/api/search", data=json.dumps({"q": "hello", "limit": 3}).encode(),
                        headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=10) as r:
                        self.assertEqual(json.load(r)["query"], "q")
            finally:
                httpd.shutdown(); httpd.server_close(); thread.join(timeout=3)

    def test_empty_messages_yield_error_chunk(self):
        # validate_messages raises ValueError on empty list; iter_chat_chunks
        # converts that into a single error chunk (code 400) instead of crashing.
        chunks = list(server.iter_chat_chunks({"messages": []}))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["error"]["code"], 400)
        self.assertIn("messages", chunks[0]["error"]["message"])

    def test_system_prompt_prepended_to_upstream(self):
        captured = {}
        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return self.FakeResp(json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "settings": {"system_prompt": "你是一个助手"}}))
        msgs = captured["payload"]["messages"]
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "你是一个助手")

    def test_local_backend_selects_prompt_and_forces_json(self):
        captured = {}
        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return self.FakeResp(json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}).encode())
        # tools enabled -> training system prompt
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "local",
                 "settings": {"tools": [{"type": "function", "function": {"name": "f"}}]}}))
        self.assertEqual(captured["payload"]["messages"][0]["content"],
                         server.TRAINING_SYSTEM_PROMPT)
        self.assertIs(captured["payload"]["stream"], False)
        self.assertEqual(captured["payload"]["tools"],
                         [{"type": "function", "function": {"name": "f"}}])
        # no tools -> chat system prompt
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "local"}))
        self.assertEqual(captured["payload"]["messages"][0]["content"],
                         server.CHAT_SYSTEM_PROMPT)

    def test_top_p_forwarded_to_upstream(self):
        captured = {}
        def fake_upstream(base_url, api_key, payload):
            captured["payload"] = payload
            return self.FakeResp(json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1",
                 "settings": {"top_p": 0.5}}))
        self.assertEqual(captured["payload"]["top_p"], 0.5)

    def test_upstream_http_error_yields_error_chunk(self):
        def fake_upstream(base_url, api_key, payload):
            raise urllib.error.HTTPError("http://u", 502, "Bad Gateway", {},
                                         io.BytesIO(b"upstream exploded"))
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        err = chunks[-1]["error"]
        self.assertIn("502", err["message"])
        self.assertIn("upstream exploded", err["message"])

    def test_upstream_connection_error_yields_error_chunk(self):
        def fake_upstream(base_url, api_key, payload):
            raise OSError("connection refused")
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        self.assertIn("无法连接后端", chunks[-1]["error"]["message"])

    def test_sse_upstream_stream_is_parsed(self):
        raw = ("data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n\n"
               "data: {\"choices\":[{\"delta\":{\"content\":\"世界\"}}]}\n\n"
               "data: [DONE]\n\n").encode()
        class SSEResp(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}
        def fake_upstream(base_url, api_key, payload):
            return SSEResp(raw)
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        text = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                       for c in chunks)
        self.assertEqual(text, "你好世界")
        self.assertTrue(all(c.get("sojourner_backend") == "custom"
                            for c in chunks if "sojourner_backend" in c))

    def test_tool_calls_formatted_when_no_text(self):
        def fake_upstream(base_url, api_key, payload):
            return self.FakeResp(json.dumps({"choices": [{"message": {
                "content": "", "tool_calls": [
                    {"function": {"name": "search"}, "id": "1"},
                    {"function": {"name": "read_file"}, "id": "2"}]}}]}).encode())
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        text = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                       for c in chunks)
        self.assertIn("工具调用", text)
        self.assertIn("search", text)
        self.assertIn("read_file", text)
        # the tool_calls delta is still emitted (sibling of delta on choices[0])
        self.assertTrue(any((c.get("choices") or [{}])[0].get("tool_calls")
                            for c in chunks))

    def test_sse_corrupt_line_is_skipped(self):
        # A malformed data: line inside an SSE stream is skipped, not fatal.
        raw = ("data: {\"choices\":[{\"delta\":{\"content\":\"好\"}}]}\n\n"
               "data: not-json\n\n"
               "data: {\"choices\":[{\"delta\":{\"content\":\"的\"}}]}\n\n"
               "data: [DONE]\n\n").encode()
        class SSEResp(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}
        def fake_upstream(base_url, api_key, payload):
            return SSEResp(raw)
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        text = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                       for c in chunks)
        self.assertEqual(text, "好的")

    def test_non_openai_upstream_response_yields_error(self):
        # A 200 with a body that is not JSON / OpenAI-shaped -> clear error.
        def fake_upstream(base_url, api_key, payload):
            return self.FakeResp(b"<html>this is not json</html>")
        with self.mock.patch.object(server, "_upstream_call", fake_upstream):
            chunks = list(server.iter_chat_chunks(
                {"messages": [{"role": "user", "content": "hi"}],
                 "backend": "custom", "api_base": "http://127.0.0.1:9/v1"}))
        self.assertIn("非 OpenAI 格式", chunks[-1]["error"]["message"])


class PureFunctionEdgeTests(unittest.TestCase):
    """Boundary branches of the server module's pure helpers (offline)."""

    def test_normalize_base_strips_chat_completions(self):
        self.assertEqual(server._normalize_base("https://api.example.com/v1"), "https://api.example.com/v1")
        self.assertEqual(server._normalize_base("https://api.example.com/v1/chat/completions"),
                         "https://api.example.com/v1")
        self.assertEqual(server._normalize_base("https://api.example.com/"), "https://api.example.com")
        self.assertEqual(server._normalize_base(""), "")

    def test_local_available_true_and_false(self):
        from unittest import mock
        with mock.patch.object(server.urllib.request, "urlopen") as uo:
            class R:
                status = 200
                def __enter__(self): return self
                def __exit__(self, *a): return False
            uo.return_value = R()
            self.assertTrue(server._local_available("http://127.0.0.1:8765/v1"))
        with mock.patch.object(server.urllib.request, "urlopen", side_effect=OSError("down")):
            self.assertFalse(server._local_available("http://127.0.0.1:8765/v1"))

    def test_sanitize_settings_extra_fields(self):
        # NaN and non-numeric fall back to defaults; extra fields pass through.
        s = server.sanitize_settings({
            "temperature": float("nan"), "max_tokens": "not-a-number",
            "system_prompt": "you are helpful", "tools": [{"type": "function"}]})
        self.assertEqual(s["temperature"], 0.7)
        self.assertEqual(s["max_tokens"], 1024)
        self.assertEqual(s["system_prompt"], "you are helpful")
        self.assertEqual(s["tools"], [{"type": "function"}])
        # absent top_p is omitted entirely
        self.assertNotIn("top_p", server.sanitize_settings({}))

    def test_resolve_backend_local_invalid_url_raises(self):
        with self.assertRaises(ValueError):
            server.resolve_backend({"backend": "local", "local_url": "file:///etc/passwd"})

    def test_resolve_backend_auto_prefers_local_then_demo(self):
        from unittest import mock
        with mock.patch.object(server, "_local_available", return_value=True):
            self.assertEqual(server.resolve_backend({})[0], "local")
        with mock.patch.object(server, "_local_available", return_value=False):
            self.assertEqual(server.resolve_backend({})[0], "demo")

    def test_trim_history_drops_over_budget_mid_message(self):
        # A single message that alone exceeds the budget, after the system head
        # is kept, hits the `remaining - cost < 0` branch (the tail-reserve
        # guard is bypassed because kept already equals just the head).
        msgs = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "x" * 500}]
        out = server.trim_history(msgs, budget=10)
        # The system prompt survives; the oversized message is dropped.
        self.assertEqual(out[0]["role"], "system")
        self.assertNotIn("x" * 500, [m["content"] for m in out])

    def test_store_list_tolerates_non_list_messages(self):
        # A stored conversation whose "messages" is not a list must not crash
        # the listing (it is coerced to empty).
        with tempfile.TemporaryDirectory() as tmp:
            store = server.ConversationStore(Path(tmp) / "c.json")
            store._flush({"bad": {"title": "t", "messages": "not-a-list",
                                  "created_at": "", "updated_at": ""}})
            items = store.list()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["message_count"], 0)

    def test_auto_title_falls_back_when_first_empty(self):
        # Input whose first sentence is only punctuation falls back to cleaned.
        self.assertEqual(server.auto_title("！！！待处理"), "待处理")

    def test_citation_footer_adds_when_missing_citations(self):
        result = {"results": [{"title": "A", "url": "https://a.example"}]}
        footer = server._citation_footer(result, "没有引用的答案")
        self.assertIn("[1] A — https://a.example", footer)
        self.assertIn("平台根据联网检索结果自动附上", footer)

    def test_search_reasoning_has_and_lacks_results(self):
        with_results = server._search_reasoning({"query": "q", "results": [{"title": "A", "url": "u"}]})
        self.assertIn("已获得 1 条可引用资料", with_results)
        no_results = server._search_reasoning({"query": "q", "results": []})
        self.assertIn("未获得可用资料", no_results)
        self.assertEqual(server._search_reasoning(None), "")

    def test_demo_reasoning_with_search_result(self):
        text = server._demo_reasoning([{"role": "user", "content": "你好"}],
                                      search_result={"query": "q", "results": [{"title": "A", "url": "u"}]})
        self.assertIn("本地演示推理", text)
        self.assertIn("本地检索流程记录", text)

    def test_demo_reply_lora_and_api_branches(self):
        self.assertIn("LoRA 为什么省显存", server.demo_reply([{"role": "user", "content": "什么是 LoRA 微调"}]))
        self.assertIn("多会话 AI 应用 API 设计", server.demo_reply([{"role": "user", "content": "设计一个 API 接口"}]))
        # fallback branch (no keyword matched)
        self.assertIn("已收到你的问题", server.demo_reply([{"role": "user", "content": "随便聊聊"}]))
        self.assertIn("（空消息）", server.demo_reply([]))

    def test_upstream_call_shapes_request_and_rejects_invalid(self):
        from unittest import mock
        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        resp = Resp()
        with mock.patch.object(server.urllib.request, "urlopen", return_value=resp) as uo:
            out = server._upstream_call("https://api.example.com/v1", "secret", {"x": 1})
        self.assertIs(out, resp)
        # request went to /chat/completions with Authorization + JSON body
        req = uo.call_args[0][0]
        self.assertTrue(req.full_url.endswith("/chat/completions"))
        self.assertEqual(req.headers["Authorization"], "Bearer secret")
        with self.assertRaises(ValueError):
            server._upstream_call("file:///etc/passwd", "", {})


class HandlerMethodTests(unittest.TestCase):
    """Host/origin/token/gate/body logic of WebHandler, exercised without a socket.

    The handler is instantiated via __new__ (bypassing BaseHTTPRequestHandler.__init__,
    which needs a real socket) and its pure judgement methods are driven by setting
    ``headers`` / ``path`` / ``public_host`` directly. I/O methods (send_response,
    send_header, end_headers, wfile) are stubbed with mocks where needed.
    """

    @staticmethod
    def _handler(**kw):
        from email.message import Message
        h = server.WebHandler.__new__(server.WebHandler)
        h.headers = Message()
        h.path = "/"
        h.public_host = False
        h._head_only = False
        for k, v in kw.items():
            setattr(h, k, v)
        return h

    def test_host_ok_no_host_header(self):
        h = self._handler()
        # no Host header -> permissive (HTTP/1.0 path)
        self.assertTrue(h._host_ok())

    def test_host_ok_loopback_variants(self):
        for host in ("127.0.0.1", "localhost", "::1", "127.0.0.1:8766", "[::1]:8766"):
            h = self._handler()
            h.headers["Host"] = host
            self.assertTrue(h._host_ok(), host)

    def test_host_ok_no_allowed_config_permissive(self):
        from unittest import mock
        # no DOMAIN / SOJOURNER_ALLOWED_HOSTS -> permissive
        with mock.patch.object(server, "DOMAIN", ""), \
             mock.patch.dict("os.environ", {}, clear=False):
            h = self._handler()
            h.headers["Host"] = "anything.example"
            self.assertTrue(h._host_ok())

    def test_host_ok_allowed_list_match_and_reject(self):
        from unittest import mock
        with mock.patch.object(server, "DOMAIN", "sojourner-ai.com"):
            ok = self._handler()
            ok.headers["Host"] = "sojourner-ai.com"
            self.assertTrue(ok._host_ok())
            bad = self._handler()
            bad.headers["Host"] = "evil.example.com"
            self.assertFalse(bad._host_ok())

    def test_same_origin_sec_fetch_site_rejected(self):
        h = self._handler()
        h.headers["Sec-Fetch-Site"] = "cross-site"
        self.assertFalse(h._same_origin())

    def test_same_origin_sec_fetch_site_ok(self):
        for site in ("same-origin", "none"):
            h = self._handler()
            h.headers["Sec-Fetch-Site"] = site
            self.assertTrue(h._same_origin())

    def test_same_origin_origin_without_host(self):
        h = self._handler()
        h.headers["Origin"] = "http://evil.example"
        # no Host header -> rejected (cannot match origin)
        self.assertFalse(h._same_origin())

    def test_same_origin_origin_mismatch(self):
        h = self._handler()
        h.headers["Origin"] = "http://evil.example"
        h.headers["Host"] = "good.example"
        self.assertFalse(h._same_origin())

    def test_same_origin_origin_match(self):
        h = self._handler()
        h.headers["Origin"] = "http://good.example"
        h.headers["Host"] = "good.example"
        self.assertTrue(h._same_origin())

    def test_same_origin_forwarded_host_trusted_on_loopback(self):
        h = self._handler()
        h.headers["Origin"] = "https://public.example"
        h.headers["Host"] = "127.0.0.1:8766"
        h.headers["X-Forwarded-Host"] = "public.example"
        self.assertTrue(h._same_origin())

    def test_same_origin_forwarded_host_ignored_when_not_loopback(self):
        h = self._handler()
        h.headers["Origin"] = "https://public.example"
        h.headers["Host"] = "attacker.example"
        h.headers["X-Forwarded-Host"] = "public.example"
        self.assertFalse(h._same_origin())

    def test_token_ok_no_auth_needed(self):
        h = self._handler()  # public_host=False -> auth not required
        self.assertTrue(h._token_ok())

    def test_extract_token_header_and_cookie(self):
        h = self._handler()
        h.headers["X-Sojourner-Token"] = " secret "
        self.assertEqual(h._extract_token(), "secret")
        h2 = self._handler()
        h2.headers["Cookie"] = f"{server.ACCESS_TOKEN_COOKIE}=fromcookie; other=1"
        self.assertEqual(h2._extract_token(), "fromcookie")
        h3 = self._handler()
        self.assertEqual(h3._extract_token(), "")

    def test_auth_required_only_with_token_and_public(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", "tok"):
            self.assertFalse(self._handler(public_host=False)._auth_required())
            self.assertTrue(self._handler(public_host=True)._auth_required())
        with mock.patch.object(server, "ACCESS_TOKEN", ""):
            self.assertFalse(self._handler(public_host=True)._auth_required())

    def test_token_ok_matches_when_public(self):
        from unittest import mock
        with mock.patch.object(server, "ACCESS_TOKEN", "tok"):
            good = self._handler(public_host=True)
            good.headers["X-Sojourner-Token"] = "tok"
            self.assertTrue(good._token_ok())
            bad = self._handler(public_host=True)
            bad.headers["X-Sojourner-Token"] = "wrong"
            self.assertFalse(bad._token_ok())

    def test_gate_serves_html_form(self):
        from unittest import mock
        h = self._handler()
        h.wfile = mock.Mock()
        h.send_response = mock.Mock()
        h.send_header = mock.Mock()
        h.end_headers = mock.Mock()
        h._gate()
        h.send_response.assert_called_once_with(200)
        # body was an HTML page containing the token form
        body = h.wfile.write.call_args[0][0]
        self.assertIn("访问验证".encode("utf-8"), body)
        self.assertIn(server.ACCESS_TOKEN_COOKIE.encode(), body)

    def test_rate_limited_unknown_bucket_false(self):
        h = self._handler()
        self.assertFalse(h._rate_limited("no-such-bucket"))

    def test_rate_limited_emits_429(self):
        from unittest import mock
        h = self._handler()
        h.send_response = mock.Mock()
        h.send_header = mock.Mock()
        h.end_headers = mock.Mock()
        # Force the "chat" bucket to deny the client.
        fake_limiter = mock.Mock()
        fake_limiter.allow.return_value = False
        with mock.patch.object(server.WebHandler, "_limiters",
                               return_value={"chat": fake_limiter}):
            self.assertTrue(h._rate_limited("chat"))
        h.send_response.assert_called_once_with(429)
        # Retry-After and Vary headers were emitted
        headers = [c.args[0] for c in h.send_header.call_args_list]
        self.assertIn("Retry-After", headers)
        self.assertIn("Vary", headers)

    def test_body_invalid_content_length(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "not-a-number"
        h.rfile = mock.Mock()
        with self.assertRaises(ValueError):
            h._body()

    def test_body_negative_and_oversize(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "-5"
        h.rfile = mock.Mock()
        with self.assertRaises(ValueError):
            h._body()
        h2 = self._handler()
        h2.headers["Content-Length"] = str(server.MAX_BODY + 1)
        h2.rfile = mock.Mock()
        with self.assertRaises(ValueError):
            h2._body()

    def test_body_rejects_json_constant_and_non_dict(self):
        from unittest import mock
        import io as _io
        h = self._handler()
        h.headers["Content-Length"] = "4"
        h.rfile = _io.BytesIO(b"NaN\n")
        with self.assertRaises(ValueError):
            h._body()
        h2 = self._handler()
        h2.headers["Content-Length"] = "5"
        h2.rfile = _io.BytesIO(b"[1,2]\n")
        with self.assertRaises(ValueError):
            h2._body()

    def test_path_strips_trailing_slash(self):
        h = self._handler()
        h.path = "/api/health/"
        self.assertEqual(h._path(), "/api/health")

    def test_options_success_and_rejections(self):
        from unittest import mock
        # cross-origin -> 403 (Host is loopback so _host_ok passes first)
        h = self._handler()
        h.headers["Origin"] = "http://evil.example"
        h.headers["Host"] = "127.0.0.1:8766"
        h.send_response = mock.Mock(); h.send_header = mock.Mock(); h.end_headers = mock.Mock()
        h._err = mock.Mock()
        h.do_OPTIONS()
        h._err.assert_called_once_with(403, "cross-origin request forbidden")

        # clean -> 204
        h2 = self._handler()
        h2.send_response = mock.Mock(); h2.send_header = mock.Mock(); h2.end_headers = mock.Mock()
        h2.do_OPTIONS()
        h2.send_response.assert_called_once_with(204)

    def test_options_invalid_host_is_400(self):
        from unittest import mock
        h = self._handler()
        h.headers["Host"] = "evil.example"
        h.public_host = True
        h.send_response = mock.Mock(); h.send_header = mock.Mock(); h.end_headers = mock.Mock()
        h._err = mock.Mock()
        h.do_OPTIONS()
        h._err.assert_called_once_with(400, "invalid Host header")

    def test_post_invalid_host_is_400(self):
        from unittest import mock
        h = self._handler()
        h.headers["Host"] = "evil.example"
        h.public_host = True
        h._err = mock.Mock()
        h.do_POST()
        h._err.assert_called_once_with(400, "invalid Host header")

    def test_delete_invalid_host_is_400(self):
        from unittest import mock
        h = self._handler()
        h.headers["Host"] = "evil.example"
        h.public_host = True
        h._err = mock.Mock()
        h.do_DELETE()
        h._err.assert_called_once_with(400, "invalid Host header")

    def test_send_bytes_extra_headers(self):
        from unittest import mock
        h = self._handler()
        h.send_response = mock.Mock(); h.send_header = mock.Mock(); h.end_headers = mock.Mock()
        h.wfile = mock.Mock()
        h._send_bytes(200, b"ok", "text/plain", extra={"X-Custom": "1"})
        headers = {c.args[0]: c.args[1] for c in h.send_header.call_args_list}
        self.assertEqual(headers.get("X-Custom"), "1")
        self.assertIn("Content-Length", headers)
        h.wfile.write.assert_called_once_with(b"ok")

    def test_main_handles_keyboard_interrupt(self):
        from unittest import mock
        fake_httpd = mock.Mock()
        fake_httpd.server_address = ("127.0.0.1", 8766)
        fake_httpd.serve_forever.side_effect = KeyboardInterrupt
        with mock.patch.object(server, "build_server", return_value=fake_httpd), \
             mock.patch("builtins.print") as mprint:
            self.assertEqual(server.main(), 0)
        fake_httpd.server_close.assert_called_once()
        self.assertTrue(any("\nstopped" in c[0][0] for c in mprint.call_args_list))

    def test_drain_body_reads_and_discards(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "10"
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b"0123456789"
        h._drain_body()  # no exception, body drained
        # reads exactly the remaining length once
        h.rfile.read.assert_called_once_with(10)

    def test_drain_body_bad_content_length_is_ignored(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "not-a-number"
        h.rfile = mock.Mock()
        h._drain_body()  # should not raise, and should not read
        h.rfile.read.assert_not_called()

    def test_drain_body_stops_on_early_eof(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "10"
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b""  # client closed mid-body
        h._drain_body()  # no exception, loop breaks on empty read
        h.rfile.read.assert_called_once_with(10)

    def test_parse_range_missing_returns_none(self):
        h = self._handler()
        self.assertIsNone(h._parse_range(100))

    def test_parse_range_invalid_formats(self):
        for rng in ("bytes=abc", "bytes=1-2-3", "items=0-9", "bytes=-", "bytes=-0"):
            h = self._handler()
            h.headers["Range"] = rng
            self.assertEqual(h._parse_range(100), "invalid", rng)

    def test_parse_range_suffix_and_bounds(self):
        # suffix range: last N bytes
        h = self._handler()
        h.headers["Range"] = "bytes=-10"
        self.assertEqual(h._parse_range(100), (90, 99))
        # start beyond size -> invalid
        h2 = self._handler()
        h2.headers["Range"] = "bytes=200-"
        self.assertEqual(h2._parse_range(100), "invalid")
        # start > end -> invalid
        h3 = self._handler()
        h3.headers["Range"] = "bytes=50-10"
        self.assertEqual(h3._parse_range(100), "invalid")
        # open-ended start -> to end of file
        h4 = self._handler()
        h4.headers["Range"] = "bytes=95-"
        self.assertEqual(h4._parse_range(100), (95, 99))

    def test_post_token_required_returns_401(self):
        from unittest import mock
        h = self._handler()
        h.public_host = True
        h.send_response = mock.Mock(); h.send_header = mock.Mock(); h.end_headers = mock.Mock()
        h.wfile = mock.Mock()
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b""
        with mock.patch.object(server, "ACCESS_TOKEN", "secret-token"):
            h.do_POST()
        # 401 was sent (via _err -> _json -> _send_bytes -> send_response(401))
        h.send_response.assert_called_once_with(401)

    def test_delete_token_required_returns_401(self):
        from unittest import mock
        h = self._handler()
        h.public_host = True
        h.send_response = mock.Mock(); h.send_header = mock.Mock(); h.end_headers = mock.Mock()
        h.wfile = mock.Mock()
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b""
        with mock.patch.object(server, "ACCESS_TOKEN", "secret-token"):
            h.do_DELETE()
        h.send_response.assert_called_once_with(401)

    def test_chat_non_stream_accumulates_tool_calls(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        captured = {}
        h._json = mock.Mock(side_effect=lambda status, payload: captured.update(payload))
        # iter_chat_chunks emits tool_calls as a sibling of delta on choices[0].
        fake_chunks = [
            {"choices": [{"delta": {"content": "我用工具查一下"}}]},
            {"choices": [{"delta": {}, "tool_calls": [
                {"function": {"name": "search"}, "id": "1"}]}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        payload = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
        with mock.patch.object(server, "resolve_backend", return_value=("demo", "", "", "m")), \
             mock.patch.object(server, "iter_chat_chunks", return_value=iter(fake_chunks)):
            h._chat(payload)
        msg = captured["choices"][0]["message"]
        self.assertEqual(msg["content"], "我用工具查一下")
        self.assertEqual(msg["tool_calls"], [{"function": {"name": "search"}, "id": "1"}])

    def test_chat_non_stream_error_chunk_returns_status(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h._json = mock.Mock()
        fake_chunks = iter([{"error": {"message": "boom", "code": 429}}])
        payload = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
        with mock.patch.object(server, "resolve_backend", return_value=("demo", "", "", "m")), \
             mock.patch.object(server, "iter_chat_chunks", return_value=fake_chunks):
            h._chat(payload)
        h._json.assert_called_once_with(429, {"message": "boom", "code": 429})

    def test_download_model_zip_streams_chunks(self):
        from unittest import mock
        h = self._handler()
        h._head_only = False
        h._begin_download = mock.Mock()
        h.wfile = mock.Mock()
        h._err = mock.Mock()
        model_dir = "fake-dir"
        with mock.patch.object(server.downloads, "resolve_download",
                               return_value=("application/zip", (model_dir, "prefix"))), \
             mock.patch.object(server.downloads, "model_zip_size", return_value=12345), \
             mock.patch.object(server.downloads, "iter_model_zip",
                               return_value=iter([b"chunk1", b"chunk2"])):
            h._download("sojourner-1.5b-merged.zip")
        h._begin_download.assert_called_once_with(200, 12345, "application/zip",
                                                  "sojourner-1.5b-merged.zip")
        self.assertEqual([c[0][0] for c in h.wfile.write.call_args_list],
                         [b"chunk1", b"chunk2"])

    def test_download_model_zip_head_skips_body(self):
        from unittest import mock
        h = self._handler()
        h._head_only = True
        h._begin_download = mock.Mock()
        h.wfile = mock.Mock()
        with mock.patch.object(server.downloads, "resolve_download",
                               return_value=("application/zip", ("d", "p"))), \
             mock.patch.object(server.downloads, "model_zip_size", return_value=10), \
             mock.patch.object(server.downloads, "iter_model_zip",
                               return_value=iter([b"x"])):
            h._download("m.zip")
        h._begin_download.assert_called_once()
        h.wfile.write.assert_not_called()

    def test_download_not_found_404(self):
        from unittest import mock
        h = self._handler()
        h._err = mock.Mock()
        with mock.patch.object(server.downloads, "resolve_download",
                               side_effect=KeyError("nope")):
            h._download("missing.zip")
        h._err.assert_called_once_with(404, "download not found")

    def test_download_broken_pipe_is_silent(self):
        from unittest import mock
        import tempfile
        h = self._handler()
        h._head_only = False
        h._begin_download = mock.Mock()
        h.wfile = mock.Mock()
        h.wfile.write.side_effect = BrokenPipeError("client gone")
        h._err = mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "file.bin"
            f.write_bytes(b"hello world")
            with mock.patch.object(server.downloads, "resolve_download",
                                   return_value=("application/octet-stream", f)):
                h._download("file.bin")  # must not raise
        h._err.assert_not_called()

    def _streaming_handler(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h.send_response = mock.Mock()
        h.send_header = mock.Mock()
        h.end_headers = mock.Mock()
        h.wfile = mock.Mock()
        h._security_headers = mock.Mock(return_value={"X-Test": "1"})
        return h

    def _broken_generator(self, exc):
        def gen():
            yield {"choices": [{"delta": {"content": "hi"}}]}
            raise exc
        return gen()

    def test_chat_resolve_backend_valueerror_is_400(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h._err = mock.Mock()
        payload = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
        with mock.patch.object(server, "resolve_backend",
                               side_effect=ValueError("invalid backend")):
            h._chat(payload)
        h._err.assert_called_once_with(400, "invalid backend")

    def test_chat_stream_broken_pipe_is_silent(self):
        from unittest import mock
        for exc in (BrokenPipeError("gone"), ConnectionResetError("reset")):
            h = self._streaming_handler()
            payload = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
            with mock.patch.object(server, "resolve_backend",
                                   return_value=("demo", "", "", "m")), \
                 mock.patch.object(server, "iter_chat_chunks",
                                   return_value=self._broken_generator(exc)):
                h._chat(payload)
            # broken pipe/reset: no error frame written, no exception raised
            self.assertFalse(any(b"error" in c[0][0] for c in h.wfile.write.call_args_list))

    def test_chat_stream_exception_writes_error_frame(self):
        from unittest import mock
        h = self._streaming_handler()
        payload = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
        with mock.patch.object(server, "resolve_backend",
                               return_value=("demo", "", "", "m")), \
             mock.patch.object(server, "iter_chat_chunks",
                               return_value=self._broken_generator(RuntimeError("boom"))):
            h._chat(payload)
        writes = [c[0][0] for c in h.wfile.write.call_args_list]
        self.assertTrue(any(b"error" in w for w in writes))
        self.assertIn(b"[DONE]", writes[-1])

    def test_chat_stream_error_frame_broken_pipe_is_silent(self):
        from unittest import mock
        h = self._streaming_handler()
        # The client disconnects while we are trying to write the error frame:
        # the first chunk writes fine, then the generator raises a non-IO error,
        # and the inner error-frame write hits a BrokenPipeError which must be
        # swallowed rather than replacing the original exception.
        state = {"n": 0}

        def write_side_effect(data):
            state["n"] += 1
            if state["n"] >= 2:  # the error frame (2nd write) fails
                raise BrokenPipeError("client gone")
        h.wfile.write.side_effect = write_side_effect
        payload = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
        with mock.patch.object(server, "resolve_backend",
                               return_value=("demo", "", "", "m")), \
             mock.patch.object(server, "iter_chat_chunks",
                               return_value=self._broken_generator(RuntimeError("boom"))):
            h._chat(payload)  # must not raise

    def test_evolution_stream_broken_pipe_is_silent(self):
        from unittest import mock
        h = self._streaming_handler()
        h.evolution = mock.Mock()
        h.evolution.get_job.side_effect = BrokenPipeError("gone")
        h._evolution_stream("job1")
        # broken pipe during stream: no exception propagates, no error frame
        self.assertFalse(any(b"error" in c[0][0] for c in h.wfile.write.call_args_list))

    def test_evolution_stream_job_vanished_ends_cleanly(self):
        from unittest import mock
        h = self._streaming_handler()
        h.evolution = mock.Mock()
        h.evolution.get_job.return_value = None  # job already gone -> break
        h._evolution_stream("job1")
        # only the terminal [DONE] frame is written; no job lines.
        writes = [c[0][0] for c in h.wfile.write.call_args_list]
        self.assertEqual(writes, [b"data: [DONE]\n\n"])

    def test_evolution_stream_running_job_polls(self):
        from unittest import mock
        h = self._streaming_handler()
        h.evolution = mock.Mock()
        # First poll: running (emits a line, then sleeps to wait for more);
        # second poll: done (emits final snapshot and breaks).
        h.evolution.get_job.side_effect = [
            {"lines": ["step 1"], "status": "running", "exit_code": None,
             "finished": False, "result": None},
            {"lines": ["step 1"], "status": "done", "exit_code": 0,
             "finished": True, "result": {}},
        ]
        with mock.patch.object(server.time, "sleep") as sleep:
            h._evolution_stream("job1")
        self.assertEqual(h.evolution.get_job.call_count, 2)
        sleep.assert_called_once_with(0.4)
        writes = [c[0][0] for c in h.wfile.write.call_args_list]
        self.assertIn(b"data: [DONE]\n\n", writes)
        self.assertTrue(any(b'"line": "step 1"' in w for w in writes))

    def test_data_upload_invalid_content_length_is_400(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "not-a-number"
        h._err = mock.Mock()
        h._data_upload()
        h._err.assert_called_once_with(400, "invalid Content-Length")

    def test_data_upload_oversized_drain_stops_on_early_eof(self):
        from unittest import mock
        # Oversized body: the handler drains up to the cap, but if the client
        # closed mid-body (empty read), the loop must break without hanging.
        h = self._handler()
        h.headers["Content-Length"] = str(server.data_lab.MAX_FILE_BYTES + 1)
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b""  # client closed -> break out of drain loop
        h._err = mock.Mock()
        h._data_upload()
        h._err.assert_called_once()
        self.assertIn("文件大小需在", h._err.call_args[0][1])

    def test_data_upload_parse_error_is_400(self):
        from unittest import mock
        h = self._handler()
        h.headers["Content-Length"] = "5"
        h.rfile = mock.Mock()
        h.rfile.read.return_value = b"x" * 5
        h._err = mock.Mock()
        # parse_upload raising DataError must surface as 400, not crash.
        with mock.patch.object(server.data_lab, "parse_upload",
                               side_effect=server.data_lab.DataError("bad file")):
            h._data_upload()
        h._err.assert_called_once_with(400, "bad file")

    def test_data_dataset_get_export_non_table_is_404(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc/export"
        h.data_store = mock.Mock()
        h.data_store.get.return_value = {"id": "abc", "kind": "code"}  # not a table
        h._err = mock.Mock()
        h._data_dataset_get("abc/export")
        h._err.assert_called_once_with(404, "table dataset not found")

    def test_data_dataset_get_unknown_path_is_404(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc/extra/segments"
        h.data_store = mock.Mock()
        h._err = mock.Mock()
        h._data_dataset_get("abc/extra/segments")
        h._err.assert_called_once_with(404, "unknown path")

    def test_data_dataset_get_preview_success(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc"
        h.data_store = mock.Mock()
        h.data_store.preview.return_value = {"meta": {"id": "abc"}, "rows": []}
        h._json = mock.Mock()
        h._data_dataset_get("abc")
        h._json.assert_called_once_with(200, {"dataset": {"meta": {"id": "abc"}, "rows": []}})

    def test_data_dataset_post_missing_dataset_is_404(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc/sheet"
        h.data_store = mock.Mock()
        h.data_store.get.return_value = None
        h._err = mock.Mock()
        h._data_dataset_post("abc/sheet", {"sheet": "S1"})
        h._err.assert_called_once_with(404, "dataset not found")

    def test_data_dataset_post_select_sheet_success(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc/sheet"
        h.data_store = mock.Mock()
        h.data_store.get.return_value = {"id": "abc", "kind": "table"}
        meta = {"id": "abc", "name": "S1"}
        h.data_store.select_sheet.return_value = meta
        h.data_store.preview.return_value = {"meta": meta, "rows": []}
        h._json = mock.Mock()
        h._data_dataset_post("abc/sheet", {"sheet": "S1"})
        h.data_store.select_sheet.assert_called_once_with("abc", "S1")
        h._json.assert_called_once_with(200, {"dataset": meta,
                                              "preview": {"meta": meta, "rows": []}})

    def test_data_dataset_get_analyze_error_is_400(self):
        from unittest import mock
        h = self._handler()
        h.path = "/api/data/datasets/abc/analyze"
        h.data_store = mock.Mock()
        h.data_store.get.return_value = {"id": "abc", "kind": "table",
                                         "columns": ["a"], "rows": [{"a": "1"}]}
        h._err = mock.Mock()
        with mock.patch.object(server.data_lab, "analyze",
                               side_effect=server.data_lab.DataError("bad group")):
            h._data_dataset_get("abc/analyze")
        h._err.assert_called_once_with(400, "bad group")

    def test_data_run_dataerror_is_400(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h._host_ok = mock.Mock(return_value=True)
        h._same_origin = mock.Mock(return_value=True)
        h._token_ok = mock.Mock(return_value=True)
        h._path = mock.Mock(return_value="/api/data/run")
        h._body = mock.Mock(return_value={"code": "x"})
        h._rate_limited = mock.Mock(return_value=False)
        h.data_store = mock.Mock()
        h._err = mock.Mock()
        with mock.patch.object(server.data_lab, "run_python",
                               side_effect=server.data_lab.DataError("bad code")):
            h.do_POST()
        h._err.assert_called_once_with(400, "bad code")

    def test_sft_import_valueerror_is_400(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h._host_ok = mock.Mock(return_value=True)
        h._same_origin = mock.Mock(return_value=True)
        h._token_ok = mock.Mock(return_value=True)
        h._path = mock.Mock(return_value="/api/evolution/sft-import")
        h._body = mock.Mock(return_value={"records": []})
        h._rate_limited = mock.Mock(return_value=False)
        h.evolution = mock.Mock()
        h.evolution.import_sft.side_effect = ValueError("bad record")
        h._err = mock.Mock()
        h.do_POST()
        h._err.assert_called_once_with(400, "bad record")

    def test_data_run_permission_error_is_403(self):
        from unittest import mock
        h = self._handler()
        h.public_host = False
        h._host_ok = mock.Mock(return_value=True)
        h._same_origin = mock.Mock(return_value=True)
        h._token_ok = mock.Mock(return_value=True)
        h._path = mock.Mock(return_value="/api/data/run")
        h._body = mock.Mock(return_value={"code": "x"})
        h._rate_limited = mock.Mock(return_value=False)
        h.data_store = mock.Mock()
        h._err = mock.Mock()
        with mock.patch.object(server.data_lab, "run_python",
                               side_effect=PermissionError("disabled")):
            h.do_POST()
        h._err.assert_called_once_with(403, "disabled")

    # ------------------------------------------------------------------
    # Rate-limit early-return branches inside do_POST
    # ------------------------------------------------------------------

    def test_post_rate_limited_buckets_return_early(self):
        from unittest import mock
        # A rate-limited bucket must short-circuit do_POST *before* any payload
        # parsing or downstream handler runs.  Each branch is exercised with a
        # limiter that denies the client.
        deny = mock.Mock()
        deny.allow.return_value = False
        buckets_and_paths = [
            ("upload", "/api/data/upload"),
            ("search", "/api/search"),
            ("evolution", "/api/evolution"),
            ("chat", "/api/chat"),
            ("run", "/api/data/run"),
        ]
        for bucket, path in buckets_and_paths:
            h = self._handler()
            h.path = path
            h.public_host = False
            h.send_response = mock.Mock()
            h.send_header = mock.Mock()
            h.end_headers = mock.Mock()
            h._security_headers = mock.Mock(return_value={})
            h._body = mock.Mock(return_value={})
            # The downstream effect we assert is *not* called:
            h._data_upload = mock.Mock()
            h._chat = mock.Mock()
            h._data_dataset_post = mock.Mock()
            with mock.patch.object(server.WebHandler, "_limiters",
                                   return_value={bucket: deny}):
                h.do_POST()
            h.send_response.assert_called_once_with(429)
            # No downstream handler ran for this bucket.
            if bucket == "upload":
                h._data_upload.assert_not_called()
            elif bucket == "chat":
                h._chat.assert_not_called()
            elif bucket == "run":
                h._data_dataset_post.assert_not_called()

    def test_post_rate_limited_sft_import(self):
        from unittest import mock
        deny = mock.Mock()
        deny.allow.return_value = False
        h = self._handler()
        h.path = "/api/evolution/sft-import"
        h.public_host = False
        h.send_response = mock.Mock()
        h.send_header = mock.Mock()
        h.end_headers = mock.Mock()
        h._security_headers = mock.Mock(return_value={})
        h._body = mock.Mock(return_value={"records": []})
        h.evolution = mock.Mock()
        with mock.patch.object(server.WebHandler, "_limiters",
                               return_value={"evolution": deny}):
            h.do_POST()
        h.send_response.assert_called_once_with(429)
        h.evolution.import_sft.assert_not_called()

    # ------------------------------------------------------------------
    # _stream_file range seek and length cap
    # ------------------------------------------------------------------

    def test_stream_file_seeks_when_start_nonzero(self):
        from unittest import mock
        h = self._handler()
        h._head_only = False
        h.wfile = mock.Mock()
        raw = b"0123456789abcdef"
        # A real file handle so seek()/read() behave; use a temp file instead of
        # a mock to keep the loop honest.
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        try:
            h._stream_file(tmp_path, start=5, length=5)
        finally:
            tmp_path.unlink()
        # Only bytes [5:10] = b"56789" were written, in order.
        written = b"".join(c[0][0] for c in h.wfile.write.call_args_list)
        self.assertEqual(written, b"56789")

    def test_stream_file_head_only_returns_without_io(self):
        from unittest import mock
        h = self._handler()
        h._head_only = True
        h.wfile = mock.Mock()
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"abc")
            tmp_path = Path(tf.name)
        try:
            h._stream_file(tmp_path)
        finally:
            tmp_path.unlink()
        h.wfile.write.assert_not_called()

    # ------------------------------------------------------------------
    # _download 416 range-not-satisfiable branch
    # ------------------------------------------------------------------

    def test_download_range_invalid_returns_416(self):
        from unittest import mock
        h = self._handler()
        h._head_only = False
        h.headers["Range"] = "bytes=999-"
        h._begin_download = mock.Mock()
        h._err = mock.Mock()
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"hello")
            tmp_path = Path(tf.name)
        try:
            with mock.patch.object(server.downloads, "resolve_download",
                                   return_value=("text/plain", tmp_path)):
                h._download("f.txt")
        finally:
            tmp_path.unlink()
        h._begin_download.assert_called_once_with(
            416, 0, "text/plain", "f.txt", accept_ranges=True,
            content_range="bytes */5")

    def test_download_range_partial_returns_206(self):
        from unittest import mock
        h = self._handler()
        h._head_only = False
        h.headers["Range"] = "bytes=1-3"
        h._begin_download = mock.Mock()
        h.wfile = mock.Mock()
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"hello")
            tmp_path = Path(tf.name)
        try:
            with mock.patch.object(server.downloads, "resolve_download",
                                   return_value=("text/plain", tmp_path)):
                h._download("f.txt")
        finally:
            tmp_path.unlink()
        h._begin_download.assert_called_once_with(
            206, 3, "text/plain", "f.txt", accept_ranges=True,
            content_range="bytes 1-3/5")
        self.assertEqual(b"".join(c[0][0] for c in h.wfile.write.call_args_list), b"ell")

    # ------------------------------------------------------------------
    # _static 404 branch (file not found)
    # ------------------------------------------------------------------

    def test_static_missing_file_is_404(self):
        from unittest import mock
        h = self._handler()
        h._err = mock.Mock()
        h._static("does-not-exist.css")
        h._err.assert_called_once_with(404, "file not found")

    def test_static_forbidden_traversal_is_403(self):
        from unittest import mock
        h = self._handler()
        h._err = mock.Mock()
        h._static("../server.py")
        h._err.assert_called_once_with(403, "forbidden")


if __name__ == "__main__":
    unittest.main()
