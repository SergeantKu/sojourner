"""Tests for the artifact/command checks used by train/eval_agent.py."""

from __future__ import annotations

import json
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


class EvalAgentMainTests(unittest.TestCase):
    """eval_agent.main model selection, per-task exception degrade and report.

    The HTTP path chooses OpenAICompatLLM; --local-model chooses LocalHFLLM.
    Both are intercepted so no real model loads, and Agent.run is mocked so the
    per-task try/except degrade (completed=False on exception) is verifiable.
    """

    def _write_tasks(self, root: Path) -> Path:
        path = root / "tasks.jsonl"
        path.write_text(
            json.dumps({"id": "t1", "task": "make a", "checks": [], "difficulty": "easy"}) + "\n" +
            json.dumps({"id": "t2", "task": "make b", "checks": []}) + "\n",
            encoding="utf-8")
        return path

    @staticmethod
    def _mkdir_side_effect(root: Path):
        """Mock Agent that creates the per-task workspace so report.write_text works."""
        from unittest import mock

        class _Agent:
            def __init__(self, llm, ws, policy=None, max_steps=12, trace_dir=None, **kw):
                ws.mkdir(parents=True, exist_ok=True)
                self.run = mock.Mock(return_value=mock.Mock(
                    success=True, final="done", steps=1, messages=[]))

        return _Agent

    def test_http_path_chooses_openai_compat(self):
        from unittest import mock
        import sys as _sys
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = self._write_tasks(root)
            with mock.patch.object(_sys, "argv", ["eval_agent.py", "--tasks", str(tasks),
                                                  "--workdir", str(root / "runs")]), \
                 mock.patch("eval_agent.Agent", self._mkdir_side_effect(root)), \
                 mock.patch("eval_agent.OpenAICompatLLM") as LLM, \
                 mock.patch("eval_agent.run_checks", return_value=[]), \
                 mock.patch("eval_agent.Policy"):
                code = eval_agent.main()
            LLM.assert_called_once()
            self.assertEqual(code, 1)  # empty checks -> all_pass False -> passed 0 -> exit 1

    def test_local_model_path_chooses_local_hf(self):
        from unittest import mock
        import sys as _sys
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = self._write_tasks(root)
            with mock.patch.object(_sys, "argv", ["eval_agent.py", "--tasks", str(tasks),
                                                  "--local-model", "checkpoints/m",
                                                  "--workdir", str(root / "runs")]), \
                 mock.patch("eval_agent.Agent", self._mkdir_side_effect(root)), \
                 mock.patch("sojourner.local_hf.LocalHFLLM") as LLM, \
                 mock.patch("eval_agent.run_checks", return_value=[(True, "ok")]), \
                 mock.patch("eval_agent.Policy"):
                code = eval_agent.main()
            LLM.assert_called_once_with("checkpoints/m", max_new_tokens=512,
                                        samples=1, temperature=0.7, device="cuda")
            self.assertEqual(code, 0)

    def test_agent_exception_degrades_to_incomplete(self):
        from unittest import mock
        import sys as _sys
        import tempfile

        class _BoomAgent:
            def __init__(self, llm, ws, policy=None, max_steps=12, trace_dir=None, **kw):
                ws.mkdir(parents=True, exist_ok=True)
                self.run = mock.Mock(side_effect=RuntimeError("boom"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = self._write_tasks(root)
            with mock.patch.object(_sys, "argv", ["eval_agent.py", "--tasks", str(tasks),
                                                  "--workdir", str(root / "runs")]), \
                 mock.patch("eval_agent.Agent", _BoomAgent), \
                 mock.patch("eval_agent.OpenAICompatLLM"), \
                 mock.patch("eval_agent.run_checks", return_value=[(True, "ok")]), \
                 mock.patch("eval_agent.Policy"):
                code = eval_agent.main()
            # both tasks raised -> completed False -> passed 0 -> exit 1
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
