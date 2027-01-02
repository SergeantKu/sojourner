"""Tests for trace recording and SFT export edge cases (no model, no GPU)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.trace import TraceRecorder, export_sft, new_run_id  # noqa: E402
from sojourner.trace import main as trace_main  # noqa: E402


class TraceRecorderTests(unittest.TestCase):
    def test_record_appends_jsonl_with_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = TraceRecorder(Path(tmp) / "run.jsonl")
            rec.record({"type": "step", "n": 1})
            rec.record({"type": "step", "n": 2})
            lines = [json.loads(l) for l in (Path(tmp) / "run.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["type"], "step")
            self.assertEqual(lines[0]["n"], 1)
            self.assertIn("ts", lines[0])
            self.assertIsInstance(lines[0]["ts"], (int, float))

    def test_constructor_creates_parent_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "a" / "b" / "run.jsonl"
            rec = TraceRecorder(nested)
            self.assertTrue(nested.is_file())
            # empty file on init
            self.assertEqual(nested.read_text(encoding="utf-8"), "")


class NewRunIdTests(unittest.TestCase):
    def test_format(self):
        rid = new_run_id()
        # YYYYMMDD-HHMMSS-xxxxxx
        self.assertRegex(rid, r"^\d{8}-\d{6}-[0-9a-f]{6}$")

    def test_unique(self):
        self.assertNotEqual(new_run_id(), new_run_id())


class ExportSftTests(unittest.TestCase):
    def _write_trace(self, path: Path, events: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                        encoding="utf-8")

    def test_exports_successful_transcripts_with_min_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "run.jsonl"
            self._write_trace(trace, [
                {"type": "step", "n": 1},
                {"type": "transcript", "success": True,
                 "messages": [{"role": "system", "content": "s"},
                              {"role": "user", "content": "u"},
                              {"role": "assistant", "content": "a"}]},
                {"type": "transcript", "success": False,
                 "messages": [{"role": "user", "content": "u"},
                              {"role": "assistant", "content": "a"}]},  # < 3 messages
            ])
            out = Path(tmp) / "sft.jsonl"
            count = export_sft(trace, out)
            self.assertEqual(count, 1)
            records = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["messages"][-1]["content"], "a")

    def test_directory_input_sorts_and_merges(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "traces"
            self._write_trace(d / "a.jsonl", [
                {"type": "transcript", "success": True,
                 "messages": [{"role": "system", "content": "s"},
                              {"role": "user", "content": "u"},
                              {"role": "assistant", "content": "x"}]},
            ])
            self._write_trace(d / "b.jsonl", [
                {"type": "transcript", "success": True,
                 "messages": [{"role": "system", "content": "s"},
                              {"role": "user", "content": "u"},
                              {"role": "assistant", "content": "y"}]},
            ])
            out = Path(tmp) / "sft.jsonl"
            self.assertEqual(export_sft(d, out), 2)

    def test_empty_trace_file_yields_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "empty.jsonl"
            trace.write_text("", encoding="utf-8")
            self.assertEqual(export_sft(trace, Path(tmp) / "out.jsonl"), 0)

    def test_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "run.jsonl"
            trace.write_text(
                "\n\n" + json.dumps({"type": "transcript", "success": True,
                                     "messages": [{"role": "system", "content": "s"},
                                                  {"role": "user", "content": "u"},
                                                  {"role": "assistant", "content": "a"}]}) + "\n\n\n",
                encoding="utf-8")
            self.assertEqual(export_sft(trace, Path(tmp) / "out.jsonl"), 1)

    def test_missing_trace_file_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A non-existent file read_text raises FileNotFoundError (OSError).
            self.assertEqual(export_sft(Path(tmp) / "nope.jsonl", Path(tmp) / "out.jsonl"), 0)


class TraceMainTests(unittest.TestCase):
    def _run(self, argv):
        from io import StringIO
        buf = StringIO()
        with mock.patch.object(sys, "argv", ["trace.py"] + argv), \
             mock.patch.object(sys, "stdout", buf):
            code = trace_main(argv)
        return code, buf.getvalue()

    def test_export_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "run.jsonl"
            trace.write_text(json.dumps({
                "type": "transcript", "success": True,
                "messages": [{"role": "system", "content": "s"},
                             {"role": "user", "content": "u"},
                             {"role": "assistant", "content": "a"}]}) + "\n",
                encoding="utf-8")
            out = Path(tmp) / "sft.jsonl"
            code, text = self._run(["export", str(trace), "-o", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("exported 1 example", text)
            self.assertTrue(out.is_file())

    def test_export_missing_file_reports_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sft.jsonl"
            code, text = self._run(["export", str(Path(tmp) / "nope.jsonl"), "-o", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("exported 0 example", text)

    def test_unknown_command_returns_one(self):
        # The subparser only registers "export", so this branch is defensive:
        # it guards against a future command that is parsed but not handled.
        # Exercise it directly by faking a parse result whose command is unknown.
        fake_args = mock.Mock(command="bogus")
        with mock.patch("sojourner.trace.argparse.ArgumentParser.parse_args",
                        return_value=fake_args):
            self.assertEqual(trace_main([]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
