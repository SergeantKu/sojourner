"""Tests for the web evolution job runner (offline, no subprocess/model).

Covers the pure logic and honest-degradation paths of ``EvolutionManager``:
transcript validation, JSONL/state helpers, argument clamping in ``_command``,
SFT import dedup, and the status/history/cancel bookkeeping. The real
``_execute`` subprocess is not started here.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.web import evolution_jobs as ej  # noqa: E402


class TranscriptValidationTests(unittest.TestCase):
    def test_valid_transcript_passes(self):
        record = {"messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "answer"},
        ]}
        self.assertIsNone(ej._validate_transcript(record))

    def test_assistant_with_tool_calls_only_passes(self):
        record = {"messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        ]}
        self.assertIsNone(ej._validate_transcript(record))

    def test_rejects_non_object(self):
        self.assertEqual(ej._validate_transcript("not a dict"), "记录必须是 JSON 对象")

    def test_rejects_missing_or_empty_messages(self):
        self.assertEqual(ej._validate_transcript({}), "缺少非空 messages 数组")
        self.assertEqual(ej._validate_transcript({"messages": []}), "缺少非空 messages 数组")

    def test_rejects_invalid_role(self):
        record = {"messages": [{"role": "hacker", "content": "x"}]}
        self.assertIn("合法 role", ej._validate_transcript(record))

    def test_rejects_missing_assistant(self):
        record = {"messages": [{"role": "user", "content": "x"}]}
        self.assertEqual(ej._validate_transcript(record), "至少需要一条 assistant 消息")

    def test_rejects_empty_assistant_without_tool_calls(self):
        record = {"messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": ""},
        ]}
        self.assertIn("assistant 消息不能为空", ej._validate_transcript(record))

    def test_rejects_non_list_tool_calls(self):
        record = {"messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": "not-a-list"},
        ]}
        self.assertEqual(ej._validate_transcript(record), "assistant.tool_calls 必须是数组")


class HelperTests(unittest.TestCase):
    def test_jsonl_reads_and_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.jsonl"
            p.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")
            self.assertEqual(ej._jsonl(p), [{"a": 1}, {"a": 2}])

    def test_jsonl_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ej._jsonl(Path(tmp) / "nope.jsonl"), [])

    def test_jsonl_corrupt_line_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            p.write_text("not json\n", encoding="utf-8")
            self.assertEqual(ej._jsonl(p), [])

    def test_bool_env(self):
        from unittest import mock
        for val, expected in [("1", True), ("true", True), ("yes", True), ("on", True),
                              ("0", False), ("false", False), ("no", False), ("off", False),
                              ("", False)]:
            with mock.patch.dict("os.environ", {"K": val}, clear=False):
                self.assertEqual(ej._bool_env("K", True), expected, val)
        with mock.patch.dict("os.environ", {}, clear=False):
            self.assertEqual(ej._bool_env("MISSING", True), True)
            self.assertEqual(ej._bool_env("MISSING", False), False)


class CommandClampingTests(unittest.TestCase):
    def _manager(self, tmp):
        m = ej.EvolutionManager(root=Path(tmp), enabled=True)
        return m

    def test_dry_run_clamps_cycles(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._manager(tmp)
            cmd = m._command("dry-run", {"cycles": 999, "per_cycle": 1, "seed": 1})
            self.assertIn("--dry-run", cmd)
            # cycles clamped to [1, 5]
            self.assertIn("--cycles", cmd)
            self.assertIn("5", cmd)
            self.assertNotIn("999", cmd)

    def test_baseline_clamps_eval_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._manager(tmp)
            cmd = m._command("baseline", {"eval_limit": 999, "eval_max_steps": 999,
                                          "per_cycle": 1, "seed": 1})
            self.assertIn("--eval-baseline", cmd)
            self.assertIn("--cycles", cmd)
            self.assertIn("8", cmd)   # eval_limit clamped to 8
            self.assertIn("32", cmd)  # eval_max_steps clamped to 32

    def test_full_mode_pins_paths_to_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._manager(tmp)
            cmd = m._command("full", {"per_cycle": 1, "seed": 1, "device": "cpu"})
            joined = " ".join(cmd)
            # Paths are pinned to the manager's root (no leak to the real repo).
            self.assertIn(str(m.root / "evolution"), joined)
            self.assertIn("--device", joined)
            self.assertIn("cpu", joined)

    def test_endless_adds_stall_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._manager(tmp)
            cmd = m._command("endless", {"stall_limit": 999, "per_cycle": 1, "seed": 1})
            self.assertIn("--endless", cmd)
            # stall_limit clamped to 10
            self.assertIn("10", cmd)
            self.assertNotIn("999", cmd)

    def test_negative_values_clamped_to_min(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._manager(tmp)
            cmd = m._command("dry-run", {"cycles": -5, "per_cycle": -5, "seed": -5})
            self.assertIn("1", cmd)  # min cycle/per_cycle


class ManagerStateTests(unittest.TestCase):
    def _manager(self, tmp, enabled=True):
        return ej.EvolutionManager(root=Path(tmp), enabled=enabled)

    def test_state_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._manager(tmp).state(), {})

    def test_state_reads_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evolution").mkdir(parents=True)
            (root / "evolution" / "state.json").write_text('{"cycles": 3}', encoding="utf-8")
            self.assertEqual(self._manager(tmp).state(), {"cycles": 3})

    def test_state_corrupt_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evolution").mkdir(parents=True)
            (root / "evolution" / "state.json").write_text("not json", encoding="utf-8")
            self.assertEqual(self._manager(tmp).state(), {})

    def test_counts_aggregates_seed_and_auto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir(parents=True)
            (root / "data" / "sft.jsonl").write_text("x\n\n", encoding="utf-8")
            (root / "data" / "auto_sft.jsonl").write_text("x\ny\n", encoding="utf-8")
            counts = self._manager(tmp).counts()
            self.assertEqual(counts["seed_sft"], 1)
            self.assertEqual(counts["auto_sft"], 2)
            self.assertEqual(counts["total_sft"], 3)

    def test_capabilities_detects_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = self._manager(tmp)
            caps = m.capabilities()
            self.assertFalse(caps["merged_model"])
            self.assertFalse(caps["base_model"])
            self.assertFalse(caps["trainer"])

    def test_history_reversed_and_limited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "evolution").mkdir(parents=True)
            (root / "evolution" / "history.jsonl").write_text(
                '{"n":1}\n{"n":2}\n{"n":3}\n', encoding="utf-8")
            hist = self._manager(tmp).history(limit=2)
            self.assertEqual([h["n"] for h in hist], [3, 2])


class ImportSftTests(unittest.TestCase):
    def test_import_requires_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = ej.EvolutionManager(root=Path(tmp), enabled=False)
            with self.assertRaises(PermissionError):
                m.import_sft([{"messages": [{"role": "user", "content": "x"},
                                            {"role": "assistant", "content": "y"}]}])

    def test_import_rejects_non_list_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = ej.EvolutionManager(root=Path(tmp), enabled=True)
            with self.assertRaises(ValueError):
                m.import_sft("not a list")
            with self.assertRaises(ValueError):
                m.import_sft([])

    def test_import_dedups_and_reports_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = ej.EvolutionManager(root=Path(tmp), enabled=True)
            good = {"messages": [{"role": "user", "content": "a"},
                                 {"role": "assistant", "content": "b"}]}
            bad = {"messages": [{"role": "user", "content": "no assistant"}]}
            result = m.import_sft([good, bad])
            self.assertEqual(result["received"], 2)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["imported"], 1)
            self.assertEqual(result["invalid"], 1)
            self.assertEqual(result["duplicates"], 0)
            # Second import of the same transcript is a duplicate.
            result2 = m.import_sft([good])
            self.assertEqual(result2["imported"], 0)
            self.assertEqual(result2["duplicates"], 1)


class StatusAndCancelTests(unittest.TestCase):
    def test_status_shape_and_running_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = ej.EvolutionManager(root=Path(tmp), enabled=True)
            st = m.status()
            self.assertIsNone(st["running"])
            self.assertEqual(st["enabled"], True)
            self.assertIn("dry-run", st["modes"])
            self.assertEqual(st["jobs"], [])

    def test_get_job_missing_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(ej.EvolutionManager(root=Path(tmp)).get_job("nope"))

    def test_cancel_missing_job_raises_keyerror(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyError):
                ej.EvolutionManager(root=Path(tmp)).cancel("nope")

    def test_start_rejects_bad_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = ej.EvolutionManager(root=Path(tmp), enabled=True)
            with self.assertRaises(ValueError):
                m.start({"mode": "bogus"})

    def test_start_requires_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = ej.EvolutionManager(root=Path(tmp), enabled=False)
            with self.assertRaises(PermissionError):
                m.start({"mode": "dry-run"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
