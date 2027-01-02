"""Tests for the artifact/command checks used by train/eval_agent.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

import eval_agent  # noqa: E402
from sojourner.checks import all_pass, summarize  # noqa: E402


class EvalCheckTests(unittest.TestCase):
    def test_file_and_command_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "a.txt").write_text("hello world", encoding="utf-8")
            results = eval_agent.run_checks(ws, [
                {"type": "file_exists", "path": "a.txt"},
                {"type": "file_exists", "path": "missing.txt"},
                {"type": "cmd", "command": 'python -c "print(42)"', "expect_exit": 0, "expect_substring": "42"},
                {"type": "cmd", "command": 'python -c "import sys; sys.exit(2)"', "expect_exit": 0},
                {"type": "cmd", "command": 'python -c "print(1)"', "expect_exit": 0, "expect_substring": "nope"},
                {"type": "unknown"},
            ])
            self.assertEqual([ok for ok, _ in results], [True, False, True, False, False, False])

    def test_empty_checks_always_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(eval_agent.run_checks(Path(tmp), []), [])

    def test_all_pass_requires_at_least_one_passing_check(self):
        self.assertFalse(all_pass([]))  # empty is not "all passed"
        self.assertTrue(all_pass([(True, "a")]))
        self.assertFalse(all_pass([(True, "a"), (False, "b")]))
        self.assertFalse(all_pass([(False, "a")]))

    def test_summarize_counts_and_flags(self):
        summary = summarize([(True, "a"), (False, "b"), (True, "c")])
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["total"], 3)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["details"], [
            {"ok": True, "desc": "a"},
            {"ok": False, "desc": "b"},
            {"ok": True, "desc": "c"},
        ])
        self.assertTrue(summarize([(True, "x")])["ok"])


class EvalLoadAndSummarizeTests(unittest.TestCase):
    """Task loading (file vs. pool) and difficulty/builder aggregation."""

    def test_load_tasks_from_pool(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            from sojourner.task_pool import grow
            pool = Path(tmp) / "pool.jsonl"
            grow(pool, seed=5, count=8, difficulty_weights={"easy": 1, "medium": 1, "hard": 1})
            args = argparse.Namespace(pool=str(pool), tasks="unused", limit=3)
            tasks = eval_agent.load_tasks(args)
            self.assertEqual(len(tasks), 3)
            self.assertTrue(all("task" in t and "checks" in t and "builder" in t for t in tasks))

    def test_load_tasks_from_file(self):
        import argparse
        args = argparse.Namespace(pool=None, tasks=str(ROOT / "data" / "seed_tasks.jsonl"), limit=0)
        tasks = eval_agent.load_tasks(args)
        self.assertGreaterEqual(len(tasks), 1)
        self.assertTrue(all("id" in t and "task" in t for t in tasks))

    def test_summarize_results_breakdown(self):
        tasks = [
            {"id": "a", "difficulty": "easy", "builder": "cli"},
            {"id": "b", "difficulty": "hard", "builder": "recursion"},
            {"id": "c", "difficulty": "easy", "builder": "cli"},
            {"id": "d", "builder": "unittest"},  # no difficulty -> unknown
        ]
        results = [{"ok": True}, {"ok": False}, {"ok": True}, {"ok": True}]
        s = eval_agent.summarize_results(tasks, results)
        self.assertEqual(s["by_difficulty"]["easy"]["passed"], 2)
        self.assertEqual(s["by_difficulty"]["easy"]["pass_rate"], 1.0)
        self.assertEqual(s["by_difficulty"]["hard"]["passed"], 0)
        self.assertEqual(s["by_difficulty"]["hard"]["pass_rate"], 0.0)
        self.assertEqual(s["by_difficulty"]["unknown"]["passed"], 1)
        self.assertEqual(s["by_builder"]["cli"]["passed"], 2)
        self.assertEqual(s["by_builder"]["recursion"]["pass_rate"], 0.0)
        self.assertEqual(s["by_builder"]["unittest"]["passed"], 1)

    def test_summarize_empty(self):
        s = eval_agent.summarize_results([], [])
        self.assertEqual(s, {"by_difficulty": {}, "by_builder": {}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
