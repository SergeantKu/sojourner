"""Direct tests for the built-in tools (no LLM involved)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sojourner.permissions import Policy
from sojourner.tools import MAX_LIST_ENTRIES, TOOLS, ToolContext, execute, schemas


class ToolTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        self.ctx = ToolContext(self.ws, Policy(self.ws, "auto"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_schemas_cover_all_tools(self):
        names = {schema["function"]["name"] for schema in schemas()}
        self.assertEqual(names, set(TOOLS))
        for schema in schemas():
            self.assertEqual(schema["type"], "function")
            self.assertIn("parameters", schema["function"])
            self.assertIn("description", schema["function"])

    def test_write_read_roundtrip_and_edit(self):
        result = execute("write_file", {"path": "sub/a.txt", "content": "one\ntwo\nthree\n"}, self.ctx)
        self.assertTrue(result.ok)

        result = execute("read_file", {"path": "sub/a.txt", "start_line": 2, "end_line": 3}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("    2| two", result.output)
        self.assertIn("    3| three", result.output)
        self.assertNotIn("one", result.output)

        result = execute("edit_file", {"path": "sub/a.txt", "old": "two", "new": "TWO"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual((self.ws / "sub" / "a.txt").read_text(encoding="utf-8"), "one\nTWO\nthree\n")

        result = execute("edit_file", {"path": "sub/a.txt", "old": "not there", "new": "x"}, self.ctx)
        self.assertFalse(result.ok)

    def test_unknown_tool_and_missing_file(self):
        self.assertFalse(execute("does_not_exist", {}, self.ctx).ok)
        result = execute("read_file", {"path": "missing.txt"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("file not found", result.output)

    def test_list_dir_and_entry_cap(self):
        (self.ws / "folder").mkdir()
        (self.ws / "a.txt").write_text("x", encoding="utf-8")
        result = execute("list_dir", {"path": "."}, self.ctx)
        self.assertIn("folder/", result.output)
        self.assertIn("a.txt", result.output)

        for index in range(MAX_LIST_ENTRIES + 5):
            (self.ws / "folder" / f"f{index:03}.txt").write_text("x", encoding="utf-8")
        result = execute("list_dir", {"path": "folder"}, self.ctx)
        self.assertIn("more]", result.output)

    def test_read_file_truncates_long_output(self):
        (self.ws / "big.txt").write_text("x" * 20000, encoding="utf-8")
        result = execute("read_file", {"path": "big.txt"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("truncated", result.output)
        self.assertLess(len(result.output), 7000)

    def test_run_shell_success_failure_and_timeout(self):
        result = execute("run_shell", {"command": 'python -c "print(40 + 2)"'}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("42", result.output)

        result = execute("run_shell", {"command": 'python -c "import sys; sys.exit(3)"'}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("exit code 3", result.output)

        result = execute("run_shell", {"command": 'python -c "import time; time.sleep(5)"', "timeout": 1}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.output)

    @unittest.skipUnless(os.name == "nt", "python3 alias shim only applies on Windows")
    def test_python3_command_is_rewritten_on_windows(self):
        from sojourner.tools import _normalize_command

        self.assertEqual(_normalize_command("python3 double.py 21"), "python double.py 21")
        self.assertEqual(_normalize_command("cd . && python3 -m unittest"), "cd . && python -m unittest")
        result = execute("run_shell", {"command": 'python3 -c "print(40 + 2)"'}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("42", result.output)

    def test_sandbox_blocks_paths_outside_workspace(self):
        outside = str(Path(self._tmp.name) / "outside.txt")
        result = execute("write_file", {"path": outside, "content": "x"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("DENIED [sandbox]", result.output)
        self.assertFalse((Path(self._tmp.name) / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
