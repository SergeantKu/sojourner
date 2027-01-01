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


if __name__ == "__main__":
    unittest.main(verbosity=2)
