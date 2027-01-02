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

    def test_upload_validation_and_origin(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/data/upload", b"x" * (data_lab.MAX_FILE_BYTES + 1),
                       {"X-Filename": "big.csv", "Content-Type": "application/octet-stream"})
        self.assertEqual(ctx.exception.code, 400)
        req = urllib.request.Request(self.base + "/api/data/capabilities", headers={"Origin": "http://evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
