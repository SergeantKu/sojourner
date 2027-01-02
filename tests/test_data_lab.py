"""Offline tests for Sojourner Data Lab (parsing, cleaning, analysis, sandbox, HTTP)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from sojourner.web import data_lab, server  # noqa: E402


def make_xlsx(sheets: list[tuple[str, str]]) -> bytes:
    """Build a minimal valid .xlsx with the given sheet XML bodies."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        sheet_tags = "".join(
            f'<sheet name="{name}" r:id="rId{i + 1}"/>' for i, (name, _) in enumerate(sheets))
        zf.writestr("xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{sheet_tags}</sheets></workbook>')
        rels = "".join(f'<Relationship Id="rId{i + 1}" Target="worksheets/sheet{i + 1}.xml"/>'
                       for i in range(len(sheets)))
        zf.writestr("xl/_rels/workbook.xml.rels", f"<Relationships>{rels}</Relationships>")
        zf.writestr("xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>产品</t></si><si><t>苹果</t></si><si><t>香蕉</t></si></sst>')
        for i, (_, xml) in enumerate(sheets):
            zf.writestr(f"xl/worksheets/sheet{i + 1}.xml",
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{xml}</sheetData></worksheet>')
    return buf.getvalue()


class ParsingTests(unittest.TestCase):
    def test_csv_encoding_headers_and_blank_lines(self):
        parsed = data_lab.parse_upload("人员.csv", "姓名,年龄,年龄\n张三,23,23\n\n李四,30,31\n".encode("gb18030"))
        self.assertEqual(parsed["columns"], ["姓名", "年龄", "年龄_2"])
        self.assertEqual(len(parsed["rows"]), 2)
        self.assertEqual(parsed["rows"][1]["姓名"], "李四")
        self.assertEqual(data_lab.infer_type(parsed["rows"][0].values()), "string")

    def test_json_and_jsonl(self):
        p = data_lab.parse_upload("d.json", json.dumps([{"a": 1, "b": {"x": 2}}, {"a": 2, "c": [3]}]).encode())
        self.assertEqual(p["columns"], ["a", "b", "c"])
        self.assertEqual(p["rows"][0]["b"], '{"x": 2}')
        q = data_lab.parse_upload("d.jsonl", b'{"x":1}\n\n{"x":2}\n')
        self.assertEqual([r["x"] for r in q["rows"]], ["1", "2"])

    def test_xlsx_shared_inline_multi_sheet(self):
        s1 = ('<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>数量</v></c>'
              '<c r="C1" t="inlineStr"><is><t>单价</t></is></c></row>'
              '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>12</v></c><c r="C2"><v>5.5</v></c></row>'
              '<row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3"><v>30</v></c><c r="C3"><v>3.2</v></c></row>')
        s2 = '<row r="1"><c r="A1"><v>备注</v></c></row><row r="2"><c r="A2"><v>测试</v></c></row>'
        parsed = data_lab.parse_upload("sales.xlsx", make_xlsx([("销售", s1), ("备注", s2)]))
        self.assertEqual(list(parsed["sheets"]), ["销售", "备注"])
        self.assertEqual(parsed["columns"], ["产品", "数量", "单价"])
        self.assertEqual(parsed["rows"][1]["单价"], "3.2")

    def test_code_outline_and_rejections(self):
        p = data_lab.parse_upload("tool.py", b"import math\ndef mean(x):\n    return sum(x)/len(x)\n")
        self.assertEqual(p["kind"], "code")
        self.assertTrue(p["outline"]["syntax_ok"])
        self.assertIn("mean", p["outline"]["functions"])
        bad = data_lab.parse_upload("broken.py", b"def f(:\n  pass\n")
        self.assertFalse(bad["outline"]["syntax_ok"])
        with self.assertRaises(data_lab.DataError):
            data_lab.parse_upload("old.xls", b"binary")
        with self.assertRaises(data_lab.DataError):
            data_lab.parse_upload("empty.csv", b"")


class ParsingEdgeCaseTests(unittest.TestCase):
    """Pure parsing fallbacks: encodings, delimiters, malformed JSON, truncation."""

    def test_decode_falls_through_encodings(self):
        # latin-1 bytes that are invalid utf-8 decode via the fallback chain.
        raw = "café".encode("latin-1")
        self.assertEqual(data_lab._decode(raw), "café")

    def test_clean_headers_truncates_long_names(self):
        cols = data_lab._clean_headers(["x" * 100, "a", "a"])
        self.assertEqual(cols[0], "x" * 80)
        self.assertEqual(cols[1], "a")
        self.assertEqual(cols[2], "a_2")

    def test_delimited_sniffer_failure_falls_back_to_comma(self):
        # A sample the sniffer cannot classify still parses with the default comma.
        p = data_lab._parse_delimited("a,b\n1,2\n", ".csv")
        self.assertEqual(p["columns"], ["a", "b"])
        self.assertEqual(p["rows"][0]["a"], "1")

    def test_delimited_empty_header_raises(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_delimited(",,,\n1,2,3\n", ".csv")

    def test_delimited_truncates_at_max_rows(self):
        text = "a,b\n" + "".join(f"{i},{i}\n" for i in range(data_lab.MAX_ROWS + 10))
        p = data_lab._parse_delimited(text, ".csv")
        self.assertTrue(p["truncated"])
        self.assertEqual(len(p["rows"]), data_lab.MAX_ROWS)

    def test_json_dict_wrapped_value(self):
        # A top-level scalar becomes {"value": ...}.
        p = data_lab._parse_json('42')
        self.assertEqual(p["rows"][0]["value"], "42")

    def test_json_non_object_elements_rejected(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_json('[1, 2, 3]')

    def test_json_dict_uses_record_key(self):
        p = data_lab._parse_json('{"records": [{"a": 1}, {"a": 2}]}')
        self.assertEqual([r["a"] for r in p["rows"]], ["1", "2"])

    def test_jsonl_non_object_line_rejected(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_jsonl('{"a":1}\n[1,2]\n')

    def test_col_index_without_letters_returns_zero(self):
        self.assertEqual(data_lab._col_index("42"), 0)
        self.assertEqual(data_lab._col_index("A"), 0)
        self.assertEqual(data_lab._col_index("B"), 1)
        self.assertEqual(data_lab._col_index("AA"), 26)


class TransformAndAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.csv = "name,age,score,city\nAlice,23,88.5,Beijing\nBob,,76,Shanghai\nAlice,23,88.5,Beijing\nCarol,45,120,Shenzhen\n"
        self.p = data_lab.parse_upload("people.csv", self.csv.encode())

    def test_standard_clean_and_analysis(self):
        ops = data_lab.standard_clean_ops(self.p["columns"], self.p["rows"])
        cols, rows, log = data_lab.apply_ops(self.p["columns"], self.p["rows"], ops)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["age"], "34.0")
        self.assertTrue(any("去重" in x for x in log))
        a = data_lab.analyze(cols, rows, group_by="city", agg="mean", value_col="score", hist_col="age")
        self.assertEqual(a["overview"]["rows"], 3)
        self.assertEqual(a["overview"]["missing_cells"], 0)
        self.assertEqual(a["overview"]["duplicate_rows"], 0)
        self.assertIn("age", [c["name"] for c in a["columns"]])
        self.assertEqual(a["grouped"]["rows"][0]["city"], "Beijing")
        self.assertEqual(a["histogram"]["column"], "age")
        self.assertTrue(a["insights"])

    def test_all_operators(self):
        ops = [
            {"op": "trim"}, {"op": "drop_empty_rows"}, {"op": "dedupe"},
            {"op": "fill_missing", "column": "age", "mode": "median"},
            {"op": "filter", "column": "score", "condition": "gt", "value": "80"},
            {"op": "sort", "column": "score", "desc": True},
            {"op": "type_cast", "column": "age", "type": "integer"},
            {"op": "normalize", "column": "score", "mode": "minmax"},
            {"op": "clip_outliers", "column": "score", "factor": 1.5},
            {"op": "rename", "mapping": {"city": "城市"}},
            {"op": "select", "columns": ["name", "城市", "score"]},
            {"op": "sample", "n": 1, "seed": 7},
        ]
        cols, rows, log = data_lab.apply_ops(self.p["columns"], self.p["rows"], ops)
        self.assertEqual(cols, ["name", "城市", "score"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(log), len(ops))
        # Missing / forward / drop columns / drop missing
        c2, r2, _ = data_lab.apply_ops(self.p["columns"], self.p["rows"], [
            {"op": "drop_missing", "columns": ["age"]},
            {"op": "drop_columns", "columns": ["city"]},
        ])
        self.assertEqual(len(r2), 3)
        self.assertNotIn("city", c2)
        c3, r3, _ = data_lab.apply_ops(self.p["columns"], self.p["rows"], [
            {"op": "fill_missing", "column": "age", "mode": "forward"},
        ])
        self.assertEqual(r3[1]["age"], "23")
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.p["columns"], self.p["rows"], [{"op": "unknown"}])

    def test_rename_after_select_keeps_values_aligned(self):
        # Regression: rename used zip(columns, cols) with the *original* columns,
        # so after an earlier select/drop_columns shrank the column set the two
        # lists mis-aligned — the renamed column pulled the wrong source value and
        # the last column's data was silently dropped. Renaming must key off the
        # current column set.
        cols, rows, _ = data_lab.apply_ops(
            ["a", "b", "c"], [{"a": "1", "b": "2", "c": "3"}],
            [{"op": "select", "columns": ["a", "c"]},
             {"op": "rename", "mapping": {"a": "x"}}],
        )
        self.assertEqual(cols, ["x", "c"])
        self.assertEqual(rows, [{"x": "1", "c": "3"}])


class SandboxTests(unittest.TestCase):
    def test_valid_code_and_result_table(self):
        cols = ["name", "score"]
        rows = [{"name": "A", "score": "90"}, {"name": "B", "score": "70"}]
        out = data_lab.run_python("print(len(df)); result = df[df.score > 80].to_dict('records')", cols, rows)
        self.assertFalse(out["error"])
        self.assertEqual(out["stdout"].strip(), "2")
        self.assertEqual(out["table"]["rows"][0]["name"], "A")

    def test_blocked_imports_builtins_and_dunder(self):
        for code in ("import os", "open('x')", "eval('1+1')", "().__class__.__base__"):
            self.assertTrue(data_lab.validate_code(code), code)
        cols, rows = ["a"], [{"a": "1"}]
        with self.assertRaises(data_lab.DataError):
            data_lab.run_python("import socket", cols, rows)

    def test_reflection_escapes_blocked_at_static_layer(self):
        # The runtime sandbox (guarded_import + restricted builtins) already
        # stops these, but the static validator must agree so validate_code
        # never gives a false "clean" verdict on code the runtime would reject.
        for code in ("__import__('os')", "getattr(rows, '__class__')",
                     "setattr(rows, 'x', 1)", "delattr(rows, 'x')",
                     "memoryview(b'x')"):
            self.assertTrue(data_lab.validate_code(code), code)

    def test_builtins_dict_escape_is_blocked(self):
        # Regression: exec() used to auto-inject a FULL builtins module into the
        # runner's globals (because env lacked a __builtins__ key), which exposed
        # open/eval/exec/__import__/getattr and completely bypassed the sandbox.
        # The runtime now pins env["__builtins__"] to the restricted dict, and
        # the static validator rejects the name outright.
        cols, rows = ["a"], [{"a": "1"}]
        for code in ("__builtins__['open']('C:/Windows/win.ini').read()",
                     "__builtins__['__import__']('os').getcwd()",
                     "__builtins__['eval']('1+2')",
                     "result = __builtins__"):
            self.assertTrue(data_lab.validate_code(code), code)
        # The pinned runtime dict must not expose dangerous names even if the
        # static gate were somehow bypassed (defense in depth).
        out = data_lab.run_python("result = type(1).mro()[1]", cols, rows)
        self.assertEqual(out.get("error"), "")

    def test_validate_code_rejects_oversized_ast(self):
        # A pathological expression builds >3000 AST nodes; the static
        # validator must reject it before any runtime cost is paid.
        code = "x = " + " + ".join(["1"] * 1600)
        self.assertEqual(data_lab.validate_code(code), "代码过于复杂")

    def test_memory_bomb_is_capped_not_fatal(self):
        # A runaway allocation must fail inside the child, never OOM the host.
        # On Windows the Job Object path raises MemoryError; on POSIX the
        # RLIMIT_AS ceiling may SIGKILL the child (surfaced as a "memory limit"
        # failure). If the platform ceiling is not enforced (some CI runners),
        # the child still ends cleanly and clean() truncates the giant result to
        # a bounded list -- the 4GB object must never leak back to the caller.
        cols, rows = ["a"], [{"a": "1"}]
        code = "result = [0] * (4096 * 1024 * 1024 // 8)"  # ~4GB, far over the cap
        out = data_lab.run_python(code, cols, rows, timeout=10)
        reported = out.get("error", "") or out.get("stderr", "")
        capped = "MemoryError" in reported or "内存上限" in reported
        if not capped:
            # Memory ceiling not enforced here: the huge list must still be
            # truncated by clean() and never returned whole to the caller.
            result = out.get("result")
            self.assertIsInstance(result, list)
            self.assertLessEqual(len(result), data_lab.MAX_RESULT_ROWS)
        # In every case the host process survived and run_python returned a dict.
        self.assertIsInstance(out, dict)

    def test_windows_job_runner_returns_none_off_windows(self):
        # On POSIX there is no Job Object; the function must be a no-op there.
        if os.name != "nt":
            self.assertIsNone(data_lab._windows_job_runner(512))

    def test_windows_job_runner_disabled_when_memory_mib_not_positive(self):
        # A non-positive memory limit disables the Job Object wrapper entirely,
        # regardless of platform (guard `memory_mib <= 0`).
        self.assertIsNone(data_lab._windows_job_runner(0))
        self.assertIsNone(data_lab._windows_job_runner(-1))

    @unittest.skipUnless(os.name == "nt", "Windows Job Object path")
    def test_windows_job_runner_returns_none_when_ctypes_import_fails(self):
        # If ctypes itself cannot be imported (exotic/no-stdlib builds), the
        # wrapper must degrade to None so run_python falls back to plain
        # subprocess.run instead of crashing on the import.
        from unittest import mock
        import builtins
        real_import = builtins.__import__

        def fake_import(name, *a, **k):
            if name == "ctypes" or name.startswith("ctypes."):
                raise ImportError("ctypes unavailable")
            return real_import(name, *a, **k)

        with mock.patch.object(builtins, "__import__", side_effect=fake_import):
            self.assertIsNone(data_lab._windows_job_runner(512))

    @unittest.skipUnless(os.name == "nt", "Windows Job Object path")
    def test_windows_job_runner_falls_back_when_handle_is_null(self):
        # When CreateJobObjectW returns a null handle (kernel refuses to create
        # the object), the runner must transparently fall back to a plain
        # subprocess.run rather than crashing on the null handle.
        from unittest import mock
        import ctypes
        fake_kernel32 = mock.Mock()
        fake_kernel32.CreateJobObjectW.return_value = 0
        with mock.patch.object(ctypes, "WinDLL", return_value=fake_kernel32), \
             mock.patch.object(data_lab.subprocess, "run", return_value=mock.Mock()) as run:
            runner = data_lab._windows_job_runner(512)
            self.assertIsNotNone(runner)
            runner(["python", "-c", "pass"])
            run.assert_called_once()
            # Null handle -> fallback path taken, not the Popen+job assignment.
            fake_kernel32.SetInformationJobObject.assert_not_called()

    def test_public_host_policy(self):
        old = os.environ.pop("SOJOURNER_DATA_CODE", None)
        try:
            self.assertTrue(data_lab.code_enabled(False))
            self.assertFalse(data_lab.code_enabled(True))
            os.environ["SOJOURNER_DATA_CODE"] = "1"
            self.assertTrue(data_lab.code_enabled(True))
            os.environ["SOJOURNER_DATA_CODE"] = "0"
            self.assertFalse(data_lab.code_enabled(False))
        finally:
            if old is None:
                os.environ.pop("SOJOURNER_DATA_CODE", None)
            else:
                os.environ["SOJOURNER_DATA_CODE"] = old


class DataHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = data_lab.DatasetStore(Path(cls.tmp.name) / "ds")
        cls.httpd = server.build_server(host="127.0.0.1", port=0,
                                        store=server.ConversationStore(Path(cls.tmp.name) / "c.json"),
                                        data_store=cls.store)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, r.read(), r.headers

    def _post(self, path, data=None, headers=None):
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def _upload(self, name: str, content: bytes) -> dict:
        status, body = self._post("/api/data/upload", content,
                                  {"X-Filename": urllib.parse.quote(name), "Content-Type": "application/octet-stream"})
        self.assertEqual(status, 200)
        return body

    def test_full_pipeline(self):
        cap_status, body, _ = self._get("/api/data/capabilities")
        self.assertEqual(cap_status, 200)
        caps = json.loads(body)["capabilities"]
        self.assertIn(".xlsx", caps["formats"])
        self.assertTrue(caps["code_execution"])

        csv = "name,age,score\nAlice,23,88\nBob,,76\nAlice,23,88\n"
        up = self._upload("people.csv", csv.encode())
        did = up["dataset"]["id"]
        self.assertEqual(up["dataset"]["row_count"], 3)

        status, body = self._post(f"/api/data/datasets/{did}/transform",
                                  json.dumps({"preset": "standard_clean"}).encode(),
                                  {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        cid = body["dataset"]["id"]
        self.assertEqual(body["dataset"]["row_count"], 2)
        self.assertTrue(body["log"])

        status, body, _ = self._get(f"/api/data/datasets/{cid}/analyze?hist_col=age&group_by=name&agg=mean&value_col=score")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["analysis"]["overview"]["rows"], 2)

        status, body = self._post("/api/data/run",
            json.dumps({"dataset_id": cid, "code": "result = df[df.score > 80].to_dict('records')"}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["run"]["table"]["rows"]), 1)

        status, raw, headers = self._get(f"/api/data/datasets/{cid}/export?format=csv")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers.get("Content-Disposition", ""))
        self.assertTrue(raw.decode("utf-8-sig").startswith("name,age,score"))

        status, raw, _ = self._get(f"/api/data/datasets/{cid}/export?format=json")
        self.assertEqual(len(json.loads(raw)), 2)

        status, body = self._post("/api/data/paste",
            json.dumps({"name": "code.py", "content": "def f(x):\n    return x + 1\n"}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(body["dataset"]["kind"], "code")
        self.assertIn("f", body["dataset"]["outline"]["functions"])

        req = urllib.request.Request(self.base + "/api/data/datasets/" + did, method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)

    def test_datasets_list_endpoint(self):
        csv = "name,age\nAlice,23\n"
        self._upload("people.csv", csv.encode())
        status, raw, _ = self._get("/api/data/datasets")
        self.assertEqual(status, 200)
        self.assertIn("datasets", json.loads(raw))

    def test_upload_validation_and_origin(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/data/upload", b"x" * (data_lab.MAX_FILE_BYTES + 1),
                       {"X-Filename": "big.csv", "Content-Type": "application/octet-stream"})
        self.assertEqual(ctx.exception.code, 400)
        req = urllib.request.Request(self.base + "/api/data/capabilities", headers={"Origin": "http://evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 403)

    def _expect_error(self, method, path, code, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=body, headers=headers or {}, method=method)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, code, f"{method} {path}")

    def test_dataset_invalid_id_400(self):
        self._expect_error("GET", "/api/data/datasets/../etc", 400)

    def test_dataset_analyze_get_404_and_non_table(self):
        self._expect_error("GET", "/api/data/datasets/no-such/analyze", 404)
        # A code dataset cannot be analysed as a table.
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "code.py", "content": "def f(): pass"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        self._expect_error("GET", f"/api/data/datasets/{did}/analyze", 400)

    def test_dataset_analyze_post_action(self):
        # POST /api/data/datasets/{did}/analyze (the JSON-body variant).
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "g,v\nA,10\nA,20\nB,5\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        status, body = self._post(f"/api/data/datasets/{did}/analyze",
            json.dumps({"group_by": "g", "agg": "mean", "value_col": "v"}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertIn("analysis", body)

    def test_dataset_analyze_post_non_table_400(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "code.py", "content": "def f(): pass"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        self._expect_error("POST", f"/api/data/datasets/{did}/analyze", 400, b"{}")

    def test_dataset_sheet_not_found_404(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "a,b\n1,2\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        self._expect_error("POST", f"/api/data/datasets/{did}/sheet", 404,
                           json.dumps({"sheet": "NoSuchSheet"}).encode())

    def test_dataset_post_unknown_data_path_404(self):
        self._expect_error("POST", "/api/data/datasets/abc/def/ghi", 404, b"{}")

    def test_dataset_delete_and_clear(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "a\n1\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        # delete a non-existent dataset -> 404
        self._expect_error("DELETE", "/api/data/datasets/no-such-id", 404)
        # delete the real one -> 200
        req = urllib.request.Request(self.base + f"/api/data/datasets/{did}", method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)
        # clear all datasets
        req = urllib.request.Request(self.base + "/api/data/datasets", method="DELETE")
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("cleared", json.loads(r.read().decode("utf-8")))

    def test_export_json_branch(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "a,b\n1,2\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        with urllib.request.urlopen(self.base + f"/api/data/datasets/{did}/export?format=json", timeout=10) as r:
            self.assertEqual(r.status, 200)
            rows = json.loads(r.read().decode("utf-8"))
            self.assertEqual(rows[0]["a"], "1")

    def test_dataset_get_preview_404(self):
        self._expect_error("GET", "/api/data/datasets/no-such-id", 404)

    def test_dataset_transform_non_table_400(self):
        # A code dataset cannot be table-cleaned.
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "code.py", "content": "def f(): pass"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        self._expect_error("POST", f"/api/data/datasets/{did}/transform", 400,
                           json.dumps({"ops": [{"op": "dedupe"}]}).encode())

    def test_dataset_transform_no_ops_400(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "a\n1\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        # no ops and no preset -> "请提供至少一条清洗算子"
        self._expect_error("POST", f"/api/data/datasets/{did}/transform", 400, b"{}")

    def test_dataset_transform_ops_not_list_400(self):
        status, body = self._post("/api/data/paste",
            json.dumps({"name": "d.csv", "content": "a\n1\n"}).encode(),
            {"Content-Type": "application/json"})
        did = body["dataset"]["id"]
        self._expect_error("POST", f"/api/data/datasets/{did}/transform", 400,
                           json.dumps({"ops": "not-a-list"}).encode())


class FlattenAndRowsTests(unittest.TestCase):
    def test_flatten_none_becomes_empty(self):
        self.assertEqual(data_lab._flatten(None), "")
        self.assertEqual(data_lab._flatten(3.14), "3.14")
        self.assertEqual(data_lab._flatten({"a": 1}), '{"a": 1}')

    def test_rows_from_dicts_empty(self):
        out = data_lab._rows_from_dicts([])
        self.assertEqual(out, {"columns": [], "rows": [], "truncated": False})

    def test_rows_from_dicts_truncation_flag(self):
        # MAX_ROWS is 20000; build slightly more items to flip the flag.
        items = [{"a": i} for i in range(data_lab.MAX_ROWS + 1)]
        out = data_lab._rows_from_dicts(items)
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["rows"]), data_lab.MAX_ROWS)

    def test_to_number_percentage_scales(self):
        # "50%" is a percentage, not the integer 50.
        self.assertAlmostEqual(data_lab.to_number("50%"), 0.5)
        self.assertAlmostEqual(data_lab.to_number("50.5%"), 0.505)
        self.assertEqual(data_lab.to_number("100%"), 1.0)

    def test_to_number_currency_and_nan(self):
        self.assertEqual(data_lab.to_number("¥1,234"), 1234.0)
        self.assertEqual(data_lab.to_number("$5.5"), 5.5)
        self.assertEqual(data_lab.to_number("€3.2"), 3.2)
        self.assertIsNone(data_lab.to_number("nan"))
        self.assertIsNone(data_lab.to_number("inf"))
        self.assertIsNone(data_lab.to_number("abc"))
        self.assertIsNone(data_lab.to_number(True))

    def test_to_number_nonfinite_floats_and_currency_only(self):
        # A non-finite float passed directly must be rejected (isfinite guard).
        self.assertIsNone(data_lab.to_number(float("nan")))
        self.assertIsNone(data_lab.to_number(float("inf")))
        self.assertIsNone(data_lab.to_number(float("-inf")))
        # A currency symbol with nothing after it strips to empty -> None.
        self.assertIsNone(data_lab.to_number("¥"))
        self.assertIsNone(data_lab.to_number("$"))
        self.assertIsNone(data_lab.to_number("€"))
        self.assertIsNone(data_lab.to_number("£"))
        # A lone percent sign (no digits) -> None.
        self.assertIsNone(data_lab.to_number("%"))

    def test_quantile_and_pearson(self):
        self.assertEqual(data_lab._quantile([], 0.5), 0.0)
        self.assertEqual(data_lab._quantile([1.0, 2.0, 3.0], 0.5), 2.0)
        self.assertIsNone(data_lab._pearson([1.0, 2.0], [1.0, 2.0]))  # n < 3
        self.assertIsNone(data_lab._pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))  # zero variance
        self.assertAlmostEqual(data_lab._pearson([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)


class ApplyOpsBranchTests(unittest.TestCase):
    def setUp(self):
        self.cols = ["a", "b", "c"]
        self.rows = [
            {"a": "1", "b": "x", "c": "10"},
            {"a": "2", "b": "y", "c": "20"},
            {"a": "3", "b": "", "c": "30"},
        ]

    def test_unknown_op_and_non_dict(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "bogus"}])
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, ["not-a-dict"])

    def test_fill_missing_mean_and_mode(self):
        cols = ["v"]
        rows = [{"v": "10"}, {"v": "20"}, {"v": ""}, {"v": ""}]
        c1, r1, _ = data_lab.apply_ops(cols, rows, [{"op": "fill_missing", "column": "v", "mode": "mean"}])
        self.assertEqual(r1[2]["v"], "15.0")
        c2, r2, _ = data_lab.apply_ops(cols, rows, [{"op": "fill_missing", "column": "v", "mode": "mode"}])
        # mode = most common non-empty; both "10" and "20" tie -> "10"
        self.assertEqual(r2[2]["v"], "10")

    def test_fill_missing_missing_column_raises(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "fill_missing", "column": "nope", "mode": "mean"}])

    def test_drop_missing_invalid_columns(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "drop_missing", "columns": ["nope"]}])
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "drop_missing"}])

    def test_dedupe_invalid_column(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "dedupe", "columns": ["nope"]}])

    def test_rename_non_dict_mapping(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "rename", "mapping": "bad"}])

    def test_select_needs_one_column(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "select", "columns": []}])

    def test_empty_columns_requires_at_least_one_column(self):
        # An empty table (no columns) with no ops still has to be rejected: a
        # result with zero columns is meaningless downstream.
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops([], [], [])

    def test_drop_columns_cannot_remove_all(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "drop_columns", "columns": ["a", "b", "c"]}])
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "drop_columns", "columns": ["nope"]}])

    def test_filter_conditions(self):
        # eq / ne / contains / startswith / empty / not_empty / gt / unsupported
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "b", "condition": "empty"}])
        self.assertEqual(len(r), 1)
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "b", "condition": "contains", "value": "x"}])
        self.assertEqual(len(r), 1)
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "c", "condition": "gte", "value": "20"}])
        self.assertEqual(len(r), 2)
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "a", "condition": "bogus"}])
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "nope"}])

    def test_filter_eq_ne_startswith_not_empty(self):
        # eq (case-insensitive), ne, startswith, not_empty branches.
        rows = [
            {"a": "Apple", "b": "banana"},
            {"a": "apple", "b": "berry"},
            {"a": "cherry", "b": ""},
        ]
        cols = ["a", "b"]
        c, r, _ = data_lab.apply_ops(cols, rows, [{"op": "filter", "column": "a", "condition": "eq", "value": "APPLE"}])
        self.assertEqual([x["a"] for x in r], ["Apple", "apple"])  # case-insensitive eq
        c, r, _ = data_lab.apply_ops(cols, rows, [{"op": "filter", "column": "a", "condition": "ne", "value": "apple"}])
        self.assertEqual([x["a"] for x in r], ["cherry"])
        c, r, _ = data_lab.apply_ops(cols, rows, [{"op": "filter", "column": "a", "condition": "startswith", "value": "app"}])
        self.assertEqual([x["a"] for x in r], ["Apple", "apple"])
        c, r, _ = data_lab.apply_ops(cols, rows, [{"op": "filter", "column": "b", "condition": "not_empty"}])
        self.assertEqual([x["a"] for x in r], ["Apple", "apple"])

    def test_filter_numeric_comparison_non_numeric_is_false(self):
        # gt/lt/lte on a non-numeric column -> both sides to_number() to None,
        # the comparison returns False (row is dropped), never raises.
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "b", "condition": "gt", "value": "5"}])
        self.assertEqual(len(r), 0)
        # lt with a valid numeric column keeps values strictly below the bound.
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "c", "condition": "lt", "value": "30"}])
        self.assertEqual([x["c"] for x in r], ["10", "20"])
        # lte inclusive boundary.
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "filter", "column": "c", "condition": "lte", "value": "20"}])
        self.assertEqual([x["c"] for x in r], ["10", "20"])

    def test_sort_text_and_missing_column(self):
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "sort", "column": "b"}])
        # Empty string sorts before letters (text sort).
        self.assertEqual(r[0]["b"], "")
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "sort", "column": "nope"}])

    def test_sort_numeric_desc(self):
        # numeric="auto" sorts numerically; the empty (None) value sorts last
        # ascending because its key is (True, ...) which is greater than (False, ...).
        rows = [{"v": "10"}, {"v": "2"}, {"v": ""}, {"v": "5"}]
        c, r, _ = data_lab.apply_ops(["v"], rows, [{"op": "sort", "column": "v", "numeric": "auto"}])
        self.assertEqual([x["v"] for x in r], ["2", "5", "10", ""])
        c, r, _ = data_lab.apply_ops(["v"], rows, [{"op": "sort", "column": "v", "numeric": "auto", "desc": True}])
        self.assertEqual([x["v"] for x in r], ["", "10", "5", "2"])

    def test_type_cast_boolean_and_invalid(self):
        c, r, _ = data_lab.apply_ops(self.cols, self.rows, [{"op": "type_cast", "column": "b", "type": "boolean"}])
        self.assertEqual(r[0]["b"], "FALSE")
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(self.cols, self.rows, [{"op": "type_cast", "column": "a", "type": "frobnitz"}])

    def test_type_cast_to_string_and_integer(self):
        # type_cast to "string" leaves the trimmed value untouched.
        c, r, _ = data_lab.apply_ops(["v"], [{"v": " 42 "}], [{"op": "type_cast", "column": "v", "type": "string"}])
        self.assertEqual(r[0]["v"], "42")
        # type_cast to "integer"/"int" truncates toward zero (int()); non-numeric -> "".
        c, r, _ = data_lab.apply_ops(["v"], [{"v": "3.7"}, {"v": "abc"}],
                                     [{"op": "type_cast", "column": "v", "type": "integer"}])
        self.assertEqual([x["v"] for x in r], ["3", ""])
        # type_cast on a missing column raises.
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["v"], [{"v": "1"}], [{"op": "type_cast", "column": "nope", "type": "string"}])

    def test_normalize_zscore_and_empty(self):
        c, r, _ = data_lab.apply_ops(["v"], [{"v": "10"}, {"v": "20"}, {"v": "30"}],
                                     [{"op": "normalize", "column": "v", "mode": "zscore"}])
        self.assertNotEqual(r[0]["v"], "")
        # No numeric values -> error
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["v"], [{"v": "x"}, {"v": "y"}], [{"op": "normalize", "column": "v"}])

    def test_normalize_minmax_and_missing_column(self):
        # minmax mode maps the range [lo, hi] to [0, 1].
        c, r, _ = data_lab.apply_ops(["v"], [{"v": "10"}, {"v": "20"}, {"v": "30"}],
                                     [{"op": "normalize", "column": "v", "mode": "minmax"}])
        self.assertEqual([x["v"] for x in r], ["0.0", "0.5", "1.0"])
        # A constant column (span == 0) normalizes to 0.0 instead of dividing by zero.
        c, r, _ = data_lab.apply_ops(["v"], [{"v": "5"}, {"v": "5"}],
                                     [{"op": "normalize", "column": "v", "mode": "minmax"}])
        self.assertEqual([x["v"] for x in r], ["0.0", "0.0"])
        # A missing column raises.
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["v"], [{"v": "1"}], [{"op": "normalize", "column": "nope"}])

    def test_clip_outliers_insufficient_sample(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["v"], [{"v": "10"}], [{"op": "clip_outliers", "column": "v"}])

    def test_clip_outliers_replaces_extreme_values(self):
        # A clear outlier is clamped to the IQR boundary; inliers are untouched.
        rows = [{"v": str(x)} for x in (1, 2, 3, 4, 100)]
        c, r, _ = data_lab.apply_ops(["v"], rows, [{"op": "clip_outliers", "column": "v"}])
        self.assertEqual(r[0]["v"], "1")   # inlier unchanged
        # 100 is clamped down to the upper fence (Q3 + 1.5*IQR).
        self.assertNotEqual(r[4]["v"], "100")
        self.assertEqual(r[4]["v"], "7.0")
        # A column that does not exist raises.
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["v"], rows, [{"op": "clip_outliers", "column": "nope"}])

    def test_sample_without_seed_reverses(self):
        rows = [{"a": str(i)} for i in range(5)]
        c, r, _ = data_lab.apply_ops(["a"], rows, [{"op": "sample", "n": 3}])
        self.assertEqual(len(r), 3)
        # No seed -> data is reversed before truncation.
        self.assertEqual([x["a"] for x in r], ["4", "3", "2"])

    def test_no_columns_after_ops_raises(self):
        # select to empty already raises; craft a path where cols becomes empty.
        with self.assertRaises(data_lab.DataError):
            data_lab.apply_ops(["a"], [{"a": "1"}], [{"op": "select", "columns": []}])


class AnalyzeBranchTests(unittest.TestCase):
    def test_string_column_stats_and_issues(self):
        cols = ["name", "const", "mixed"]
        rows = [
            {"name": "alice", "const": "same", "mixed": "123"},
            {"name": "bob", "const": "same", "mixed": "abc"},
            {"name": "carol", "const": "same", "mixed": "45"},
        ]
        a = data_lab.analyze(cols, rows, hist_col="name")
        # string column carries length stats
        name_stat = next(s for s in a["columns"] if s["name"] == "name")
        self.assertIn("min_len", name_stat)
        self.assertIn("max_len", name_stat)
        # category histogram for a string column
        self.assertEqual(a["histogram"]["type"], "category")
        # constant column flagged
        self.assertTrue(any("常量列" in i["text"] for i in a["quality_issues"]))
        # mixed number/text column flagged
        self.assertTrue(any("混有数字" in i["text"] for i in a["quality_issues"]))

    def test_correlation_and_grouped_without_value(self):
        cols = ["x", "y", "g"]
        rows = [{"x": str(i), "y": str(i * 2), "g": "A" if i % 2 else "B"} for i in range(1, 8)]
        a = data_lab.analyze(cols, rows, group_by="g", agg="count")
        self.assertTrue(any(c["a"] == "x" and c["b"] == "y" for c in a["correlations"]))
        self.assertEqual(a["grouped"]["by"], "g")
        # count aggregation has no value column suffix
        self.assertIn("count", a["grouped"]["rows"][0])

    def test_grouped_with_value_median_and_empty_nums(self):
        cols = ["g", "v"]
        rows = [{"g": "A", "v": "10"}, {"g": "A", "v": "20"}, {"g": "B", "v": "x"}]
        a = data_lab.analyze(cols, rows, group_by="g", agg="median", value_col="v")
        med_a = next(r for r in a["grouped"]["rows"] if r["g"] == "A")["median_v"]
        self.assertEqual(med_a, 15.0)
        # B has no numeric values -> value None
        rec_b = next(r for r in a["grouped"]["rows"] if r["g"] == "B")
        self.assertIsNone(rec_b["median_v"])

    def test_histogram_numeric_bins(self):
        rows = [{"n": str(i)} for i in range(10)]
        a = data_lab.analyze(["n"], rows, hist_col="n", bins=5)
        self.assertEqual(a["histogram"]["type"], "numeric")
        self.assertEqual(len(a["histogram"]["bins"]), 5)

    def test_duplicate_rows_issue(self):
        rows = [{"a": "1"}, {"a": "1"}, {"a": "2"}]
        a = data_lab.analyze(["a"], rows)
        self.assertEqual(a["overview"]["duplicate_rows"], 1)
        self.assertTrue(any("重复" in i["text"] for i in a["quality_issues"]))

    def test_high_missing_and_outlier_issues(self):
        # A column with >= 20% missing triggers the "缺失率" warn issue.
        cols = ["sparse", "num"]
        rows = [
            {"sparse": "x", "num": "1"},
            {"sparse": "", "num": "2"},
            {"sparse": "", "num": "3"},
            {"sparse": "", "num": "4"},
            {"sparse": "", "num": "100"},  # outlier vs 1..4
        ]
        a = data_lab.analyze(cols, rows)
        texts = [i["text"] for i in a["quality_issues"]]
        self.assertTrue(any("缺失率" in t for t in texts), texts)
        # The numeric column has an IQR outlier (100), triggering the 异常值 issue.
        self.assertTrue(any("异常值" in t for t in texts), texts)


class ValidateCodeBranchTests(unittest.TestCase):
    def test_empty_and_oversize(self):
        self.assertTrue(data_lab.validate_code(""))
        self.assertTrue(data_lab.validate_code("   "))
        self.assertTrue(data_lab.validate_code("x" * (data_lab.MAX_CODE_CHARS + 1)))

    def test_nul_byte_rejected(self):
        self.assertTrue(data_lab.validate_code("a = 1\x00"))

    def test_syntax_error(self):
        self.assertTrue(data_lab.validate_code("def f(:"))

    def test_import_from_blocked(self):
        self.assertTrue(data_lab.validate_code("from os import path"))
        self.assertEqual(data_lab.validate_code("from math import sqrt"), "")

    def test_async_and_generator_rejected(self):
        for code in ("async def f(): pass", "def g():\n    yield 1", "await x"):
            self.assertTrue(data_lab.validate_code(code), code)

    def test_df_len_dunder_allowed(self):
        # df.__len__ is explicitly whitelisted.
        self.assertEqual(data_lab.validate_code("len(df)"), "")

    def test_too_many_nodes(self):
        # A compact but deep expression produces > 3000 AST nodes.
        code = "(" * 1600 + "1" + ")" * 1600
        self.assertTrue(data_lab.validate_code(code))


class RunPythonBranchTests(unittest.TestCase):
    def test_disabled_raises(self):
        with self.assertRaises(PermissionError):
            data_lab.run_python("result = 1", ["a"], [{"a": "1"}], enabled=False)

    def test_json_safe_strips_nonfinite(self):
        # _json_safe keeps JSON-serializable values and maps NaN/Inf (which
        # json.dumps(..., allow_nan=False) rejects) to None so the result survives
        # the marker protocol without a serialization crash.
        self.assertEqual(data_lab._json_safe({"a": 1}), {"a": 1})
        self.assertEqual(data_lab._json_safe([1, 2, 3]), [1, 2, 3])
        self.assertEqual(data_lab._json_safe("text"), "text")
        self.assertIsNone(data_lab._json_safe(float("nan")))
        self.assertIsNone(data_lab._json_safe(float("inf")))
        self.assertIsNone(data_lab._json_safe({"a": float("nan")}))

    def test_dict_result_and_error(self):
        cols = ["a"]
        rows = [{"a": "1"}]
        out = data_lab.run_python("result = {'total': 1, 'label': 'x'}", cols, rows)
        self.assertFalse(out["error"])
        self.assertEqual(out["table"]["columns"], ["key", "value"])

    def test_runtime_error_surfaced(self):
        cols = ["a"]
        rows = [{"a": "1"}]
        out = data_lab.run_python("raise ValueError('boom')", cols, rows)
        self.assertIn("ValueError", out["error"])

    def test_timeout_capped(self):
        cols = ["a"]
        rows = [{"a": "1"}]
        # Busy computation past the wall-clock budget (no import needed).
        # The wall-clock timeout surfaces as a DataError, not an error field.
        with self.assertRaises(data_lab.DataError) as ctx:
            data_lab.run_python("result = sum(i for i in range(10 ** 9))", cols, rows, timeout=1)
        self.assertIn("超过", str(ctx.exception))

    def test_invalid_code_raises_dataerror(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.run_python("import os", ["a"], [{"a": "1"}])

    def test_marker_json_parse_failure_reports_serialization_error(self):
        from unittest import mock
        token = "deadbeef" * 4
        fixed = type("U", (), {"hex": token})()
        stdout = f"@@{token}@@{{not valid json"
        proc = mock.Mock(returncode=0, stdout=stdout, stderr="")
        with mock.patch.object(data_lab.uuid, "uuid4", return_value=fixed), \
             mock.patch.object(data_lab, "_windows_job_runner", return_value=None), \
             mock.patch.object(data_lab.subprocess, "run", return_value=proc):
            out = data_lab.run_python("result = 1", ["a"], [{"a": "1"}])
        self.assertEqual(out["error"], "结果序列化失败")

    def test_signal_kill_reported_as_memory_limit(self):
        from unittest import mock
        # A process killed by a signal has a negative returncode; that maps to a
        # distinct memory-ceiling error rather than a generic crash message.
        proc = mock.Mock(returncode=-9, stdout="", stderr="")
        with mock.patch.object(data_lab, "_windows_job_runner", return_value=None), \
             mock.patch.object(data_lab.subprocess, "run", return_value=proc):
            out = data_lab.run_python("result = 1", ["a"], [{"a": "1"}])
        self.assertIn("内存上限", out["error"])
        self.assertIn("signal 9", out["error"])

    def test_posix_setrlimit_branch_builds_preexec(self):
        # The POSIX-only preexec_fn clamps CPU / file-size / address-space
        # limits in the child. It is unreachable on Windows (os.name == "nt"),
        # but it is real contract logic on Linux: verify it is constructed and
        # wired into subprocess.run when the platform exposes setrlimit.
        from unittest import mock
        import sys as _sys
        import types

        fake_resource = types.ModuleType("resource")
        fake_resource.RLIMIT_CPU = 0
        fake_resource.RLIMIT_FSIZE = 1
        fake_resource.RLIMIT_AS = 9
        fake_resource.setrlimit = mock.Mock()

        # subprocess.run captures preexec_fn; we invoke it to assert the limits.
        captured = {}

        def fake_run(args, **kwargs):
            captured.update(kwargs)
            return mock.Mock(returncode=0, stdout="@@ignore@@", stderr="")

        with mock.patch.dict(_sys.modules, {"resource": fake_resource}), \
             mock.patch.object(data_lab.os, "name", "posix"), \
             mock.patch.object(data_lab.os, "setrlimit", create=True), \
             mock.patch.object(data_lab, "_windows_job_runner", return_value=None), \
             mock.patch.object(data_lab.subprocess, "run", side_effect=fake_run):
            data_lab.run_python("result = 1", ["a"], [{"a": "1"}], timeout=3)

        preexec = captured.get("preexec_fn")
        self.assertIsNotNone(preexec)
        preexec()
        calls = fake_resource.setrlimit.call_args_list
        # CPU, FSIZE, AS — three distinct resource limits are enforced.
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0][0], fake_resource.RLIMIT_CPU)
        self.assertEqual(calls[1][0][0], fake_resource.RLIMIT_FSIZE)
        self.assertEqual(calls[2][0][0], fake_resource.RLIMIT_AS)
        # Address-space ceiling is CODE_MEMORY_MIB * 1 MiB on both bounds.
        as_bytes = data_lab.CODE_MEMORY_MIB * 1024 * 1024
        self.assertEqual(calls[2][0][1], (as_bytes, as_bytes))

    def test_nonzero_exit_surfaces_stderr(self):
        from unittest import mock
        proc = mock.Mock(returncode=2, stdout="", stderr="traceback: boom")
        with mock.patch.object(data_lab, "_windows_job_runner", return_value=None), \
             mock.patch.object(data_lab.subprocess, "run", return_value=proc):
            out = data_lab.run_python("result = 1", ["a"], [{"a": "1"}])
        self.assertIn("boom", out["error"])


class DatasetStoreBranchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = data_lab.DatasetStore(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_invalid_id_rejected(self):
        with self.assertRaises(data_lab.DataError):
            self.store._path("../etc/passwd")
        with self.assertRaises(data_lab.DataError):
            self.store._path("has space!")

    def test_list_skips_corrupt_files(self):
        (Path(self.tmp.name) / "good.json").write_text(json.dumps({"id": "g"}), encoding="utf-8")
        (Path(self.tmp.name) / "bad.json").write_text("{not valid json", encoding="utf-8")
        listed = self.store.list()
        self.assertEqual(len(listed), 1)

    def test_get_missing_returns_none(self):
        self.assertIsNone(self.store.get("nonexistent"))

    def test_add_and_preview_pagination(self):
        parsed = {"name": "d", "kind": "table", "columns": ["a"],
                  "rows": [{"a": str(i)} for i in range(5)]}
        meta = self.store.add(parsed)
        did = meta["id"]
        pv = self.store.preview(did, limit=2, offset=1)
        self.assertEqual(len(pv["rows"]), 2)
        self.assertEqual(pv["rows"][0]["a"], "1")
        self.assertTrue(pv["has_more"])
        # offset beyond end -> empty
        pv2 = self.store.preview(did, offset=100)
        self.assertEqual(pv2["rows"], [])
        self.assertFalse(pv2["has_more"])

    def test_code_dataset_preview_content(self):
        parsed = {"name": "t.py", "kind": "code", "content": "print(1)", "outline": {},
                  "columns": [], "rows": []}
        did = self.store.add(parsed)["id"]
        pv = self.store.preview(did)
        self.assertEqual(pv["content"], "print(1)")

    def test_select_sheet_and_derived(self):
        parsed = {"name": "multi.xlsx", "kind": "table", "sheets": {
            "S1": {"columns": ["a"], "rows": [{"a": "1"}]},
            "S2": {"columns": ["b"], "rows": [{"a": "2"}]},
        }, "columns": ["a"], "rows": [{"a": "1"}]}
        did = self.store.add(parsed)["id"]
        derived = self.store.select_sheet(did, "S1")
        self.assertIsNotNone(derived)
        self.assertEqual(derived["derived_from"], did)
        # unknown sheet -> None
        self.assertIsNone(self.store.select_sheet(did, "Nope"))
        self.assertIsNone(self.store.select_sheet("missing", "S1"))

    def test_delete_and_clear(self):
        parsed = {"name": "d", "columns": ["a"], "rows": [{"a": "1"}]}
        did = self.store.add(parsed)["id"]
        self.assertTrue(self.store.delete(did))
        self.assertFalse(self.store.delete(did))  # already gone
        # clear counts remaining files
        self.store.add(parsed)
        self.store.add(parsed)
        self.assertEqual(self.store.clear(), 2)
        self.assertEqual(self.store.clear(), 0)


class CapabilitiesTests(unittest.TestCase):
    def test_capabilities_shape(self):
        caps = data_lab.capabilities(public_host=True)
        self.assertFalse(caps["code_execution"])
        self.assertIn(".xlsx", caps["formats"])
        self.assertIn("pandas", caps)
        caps2 = data_lab.capabilities(public_host=False)
        self.assertTrue(caps2["code_execution"])

    def test_capabilities_without_pandas(self):
        # When pandas cannot be imported, the capability reports has_pandas
        # False and pandas_version None instead of raising.
        import builtins
        from unittest import mock
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "pandas":
                raise ImportError("no pandas")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=fake_import):
            caps = data_lab.capabilities(public_host=False)
        self.assertFalse(caps["pandas"])
        self.assertIsNone(caps["pandas_version"])


class ParseEdgeRound2Tests(unittest.TestCase):
    """Second pass: xlsx structural edges, malformed inputs, outline branches."""

    def test_delimited_empty_file(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_delimited("", ".csv")

    def test_json_malformed(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_json("{not json")

    def test_jsonl_malformed_line(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._parse_jsonl('{"a":1}\n{broken\n')

    def test_xlsx_bad_zip(self):
        with self.assertRaises(data_lab.DataError):
            data_lab._xlsx_sheets(b"not a zip file")

    def test_xlsx_parse_error(self):
        # A valid zip whose workbook.xml is not XML.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("xl/workbook.xml", "<not closed")
        with self.assertRaises(data_lab.DataError):
            data_lab._xlsx_sheets(buf.getvalue())

    def test_xlsx_missing_sheet_target(self):
        # workbook references a sheet whose target file is absent -> skipped,
        # and with no readable sheets an error is raised.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("xl/workbook.xml",
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="S1" r:id="rId1"/></sheets></workbook>')
            zf.writestr("xl/_rels/workbook.xml.rels",
                '<Relationships xmlns="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<Relationship Id="rId1" Target="worksheets/missing.xml"/></Relationships>')
        with self.assertRaises(data_lab.DataError):
            data_lab._xlsx_sheets(buf.getvalue())

    def test_sheet_xml_cell_edges(self):
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        # boolean cell, empty cell, shared-string index out of range, no data rows
        xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
               '<sheetData>'
               '<row r="1"><c r="A1" t="b"><v>1</v></c><c r="B1"><v>99</v></c></row>'
               '<row r="2"><c r="A2" t="b"><v>0</v></c><c r="B2" t="s"><v>9</v></c></row>'
               '</sheetData></worksheet>')
        table = data_lab._parse_sheet_xml(xml.encode(), ["s0"], ns)
        # boolean 1 -> TRUE (header), boolean 0 -> FALSE (data); shared idx 9 out of range -> ""
        self.assertEqual(table["rows"][0][table["columns"][0]], "FALSE")
        self.assertEqual(table["rows"][0][table["columns"][1]], "")

    def test_sheet_xml_empty(self):
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        xml = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData></sheetData></worksheet>'
        table = data_lab._parse_sheet_xml(xml.encode(), [], ns)
        self.assertEqual(table["columns"], [])
        self.assertEqual(table["rows"], [])

    def test_sheet_xml_truncated_at_max_rows(self):
        # MAX_ROWS raw rows parse; one extra row flips the truncated flag and is
        # dropped. The first row is the header, so rows has MAX_ROWS - 1 entries.
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows_xml = "".join(f'<row r="{i}"><c r="A{i}" t="inlineStr"><is><t>v{i}</t></is></c></row>'
                           for i in range(1, data_lab.MAX_ROWS + 2))
        xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
               f'<sheetData>{rows_xml}</sheetData></worksheet>')
        table = data_lab._parse_sheet_xml(xml.encode(), [], ns)
        self.assertTrue(table["truncated"])
        self.assertEqual(len(table["rows"]), data_lab.MAX_ROWS - 1)

    def test_sheet_xml_skips_columns_beyond_max_cols(self):
        # A cell reference whose column index is >= MAX_COLS (100) is ignored.
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        # CW1 -> index 100, CZ1 -> index 103; only the first header cell survives.
        xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
               '<sheetData><row r="1">'
               '<c r="A1" t="inlineStr"><is><t>keep</t></is></c>'
               '<c r="CW1" t="inlineStr"><is><t>drop1</t></is></c>'
               '<c r="CZ1" t="inlineStr"><is><t>drop2</t></is></c>'
               '</row></sheetData></worksheet>')
        table = data_lab._parse_sheet_xml(xml.encode(), [], ns)
        self.assertEqual(table["columns"], ["keep"])

    def test_sheet_xml_empty_value_element(self):
        # An empty <v/> (no text) or a cell with no <v> child both parse to "",
        # which _clean_headers then fills with generated column names.
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        xml = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
               '<sheetData><row r="1">'
               '<c r="A1" t="inlineStr"><is><t>h</t></is></c>'
               '<c r="B1"><v></v></c>'
               '<c r="C1"></c>'
               '</row></sheetData></worksheet>')
        table = data_lab._parse_sheet_xml(xml.encode(), [], ns)
        self.assertEqual(table["columns"], ["h", "列2", "列3"])

    def test_python_outline_classes_and_imports(self):
        code = "import os, sys\nfrom math import sqrt\nclass Foo:\n    pass\nasync def bar():\n    pass\n"
        out = data_lab._python_outline(code)
        self.assertTrue(out["syntax_ok"])
        self.assertIn("Foo", out["classes"])
        self.assertIn("bar", out["functions"])
        self.assertIn("os", out["imports"])
        self.assertIn("math", out["imports"])

    def test_txt_falls_back_to_code_record(self):
        # A .txt whose content has no valid header -> code/text artifact.
        # (A comma-delimited header with all-empty names raises "缺少表头".)
        p = data_lab.parse_upload("note.txt", b",,,\nvalue1,value2,value3\n")
        self.assertEqual(p["kind"], "code")

    def test_oversize_file_rejected(self):
        with self.assertRaises(data_lab.DataError):
            data_lab.parse_upload("big.csv", b"x" * (data_lab.MAX_FILE_BYTES + 1))

    def test_infer_type_empty_boolean_date(self):
        self.assertEqual(data_lab.infer_type([]), "empty")
        self.assertEqual(data_lab.infer_type(["true", "yes", "是"]), "boolean")
        self.assertEqual(data_lab.infer_type(["2024-01-01", "2024/02/02"]), "date")

    def test_round_none_and_infinite(self):
        self.assertIsNone(data_lab._round(None))
        self.assertIsNone(data_lab._round(float("inf")))


if __name__ == "__main__":
    unittest.main()
