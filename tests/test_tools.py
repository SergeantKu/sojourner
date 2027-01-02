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

    def test_run_shell_non_integer_timeout_fails_gracefully(self):
        # A string/non-numeric timeout must yield a clear error, not a leaked
        # ValueError from int(), and must not run the command at all.
        result = execute("run_shell", {"command": 'python -c "print(1)"', "timeout": "abc"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("timeout must be an integer", result.output)
        # A numeric string still works and clamps into [1, 120].
        result = execute("run_shell", {"command": 'python -c "print(40 + 2)"', "timeout": "5"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("42", result.output)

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

    def test_read_empty_file(self):
        (self.ws / "empty.txt").write_text("", encoding="utf-8")
        result = execute("read_file", {"path": "empty.txt"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("(empty file)", result.output)

    def test_read_invalid_range(self):
        (self.ws / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        result = execute("read_file", {"path": "a.txt", "start_line": 5, "end_line": 3}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("invalid range", result.output)

    def test_read_non_integer_line_numbers_fail_gracefully(self):
        # The model may emit string or malformed line numbers; they must yield a
        # friendly, actionable error rather than a leaked ValueError.
        (self.ws / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
        result = execute("read_file", {"path": "a.txt", "start_line": "abc"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("must be integers", result.output)
        result = execute("read_file", {"path": "a.txt", "start_line": 1, "end_line": "xyz"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("must be integers", result.output)
        # A numeric string still works (models often pass "3" not 3).
        result = execute("read_file", {"path": "a.txt", "start_line": "2", "end_line": "3"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("two", result.output)

    def test_read_range_clamps_to_file_end(self):
        (self.ws / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
        result = execute("read_file", {"path": "a.txt", "start_line": 2, "end_line": 999}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("three", result.output)

    def test_edit_multiple_hits_requires_replace_all(self):
        (self.ws / "a.txt").write_text("x x x", encoding="utf-8")
        result = execute("edit_file", {"path": "a.txt", "old": "x", "new": "y"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("matches 3 times", result.output)
        # file unchanged
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "x x x")

        result = execute("edit_file", {"path": "a.txt", "old": "x", "new": "y", "replace_all": True}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "y y y")

    def test_edit_replace_all_accepts_string_false(self):
        # A model may emit the boolean as the JSON string "false"; it must NOT
        # be treated as truthy (which would replace every occurrence).
        (self.ws / "a.txt").write_text("x x x", encoding="utf-8")
        result = execute("edit_file", {"path": "a.txt", "old": "x", "new": "y",
                                       "replace_all": "false"}, self.ctx)
        self.assertFalse(result.ok)  # 3 hits, not replace-all -> rejected
        self.assertIn("matches 3 times", result.output)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "x x x")

    def test_edit_replace_all_accepts_string_true(self):
        (self.ws / "a.txt").write_text("x x x", encoding="utf-8")
        result = execute("edit_file", {"path": "a.txt", "old": "x", "new": "y",
                                       "replace_all": "true"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual((self.ws / "a.txt").read_text(encoding="utf-8"), "y y y")

    def test_list_dir_empty(self):
        result = execute("list_dir", {"path": "."}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("(empty directory)", result.output)

    def test_list_dir_missing(self):
        result = execute("list_dir", {"path": "nope"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("not a directory", result.output)

    def test_run_shell_oserror_is_caught(self):
        from unittest import mock
        with mock.patch("sojourner.tools.subprocess.run", side_effect=OSError("cannot exec")):
            result = execute("run_shell", {"command": "nonexistent-binary"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("failed to start command", result.output)

    def test_execute_invalid_arguments_returns_typed_error(self):
        # read_file missing required path -> handler raises TypeError -> caught
        result = execute("read_file", {}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("invalid arguments", result.output)

    def test_edit_file_missing_file(self):
        result = execute("edit_file", {"path": "nope.txt", "old": "a", "new": "b"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("file not found", result.output)

    def test_normalize_command_is_identity_off_windows(self):
        # On POSIX, python3 is a real binary and must not be rewritten.
        from unittest import mock
        from sojourner.tools import _normalize_command
        with mock.patch("sojourner.tools.os.name", "posix"):
            self.assertEqual(_normalize_command("python3 double.py 21"), "python3 double.py 21")
            self.assertEqual(_normalize_command("cd . && python3 -m unittest"),
                             "cd . && python3 -m unittest")

    def test_finish_tool_returns_summary(self):
        result = execute("finish", {"summary": "all done"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual(result.output, "all done")

    def test_execute_catches_generic_handler_exception(self):
        # A handler raising a non-TypeError exception must still be caught and
        # turned into a typed error result (keeps the agent loop alive). We
        # patch a *known* tool's handler (so the permission gate passes) to
        # raise, rather than inventing a tool name the policy would deny first.
        from unittest import mock
        import sojourner.tools as tools_mod
        original = TOOLS["list_dir"]["handler"]
        try:
            TOOLS["list_dir"]["handler"] = lambda ctx, path=".": (_ for _ in ()).throw(ValueError("boom inner"))
            result = execute("list_dir", {"path": "."}, self.ctx)
        finally:
            TOOLS["list_dir"]["handler"] = original
        self.assertFalse(result.ok)
        self.assertIn("ValueError", result.output)
        self.assertIn("boom inner", result.output)

    def test_tool_result_as_text_serialises_ok_and_output(self):
        from sojourner.tools import ToolResult
        self.assertEqual(ToolResult(True, "done").as_text(), '{"ok": true, "output": "done"}')
        self.assertEqual(ToolResult(False, 'x"y').as_text(), '{"ok": false, "output": "x\\"y"}')

    def test_run_shell_captures_stderr(self):
        result = execute("run_shell",
                         {"command": 'python -c "import sys; print(\'to stdout\'); print(\'to stderr\', file=sys.stderr)"'},
                         self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("to stdout", result.output)
        self.assertIn("[stderr]", result.output)
        self.assertIn("to stderr", result.output)

    def test_ask_decision_approved_runs_and_remembers(self):
        # Under the ask tier, a state-changing tool needs approval. When the
        # user approves, it runs AND the approval is remembered for the session.
        ask_ctx = ToolContext(self.ws, Policy(self.ws, "ask"),
                              approve=lambda prompt: True)
        result = execute("write_file", {"path": "approved.txt", "content": "hi"}, ask_ctx)
        self.assertTrue(result.ok)
        self.assertTrue((self.ws / "approved.txt").is_file())
        self.assertTrue(ask_ctx.policy.was_approved("write_file", {"path": "approved.txt", "content": "hi"}))

    def test_ask_decision_denied_without_approval(self):
        # Under ask, no approver (or a rejecting approver) blocks the write and
        # does NOT touch the filesystem.
        no_approve = ToolContext(self.ws, Policy(self.ws, "ask"), approve=None)
        result = execute("write_file", {"path": "blocked.txt", "content": "hi"}, no_approve)
        self.assertFalse(result.ok)
        self.assertIn("DENIED [approval]", result.output)
        self.assertFalse((self.ws / "blocked.txt").exists())

        rejecting = ToolContext(self.ws, Policy(self.ws, "ask"), approve=lambda prompt: False)
        result = execute("write_file", {"path": "blocked.txt", "content": "hi"}, rejecting)
        self.assertFalse(result.ok)
        self.assertIn("DENIED [approval]", result.output)
        self.assertFalse((self.ws / "blocked.txt").exists())


class GuiDelegateTests(unittest.TestCase):
    """GUI/browser tools must degrade honestly when no connector is wired."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()
        self.ctx = ToolContext(self.ws, Policy(self.ws, "full"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_browser_unavailable_without_delegate(self):
        result = execute("browser_open", {"url": "https://example.com"}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("not enabled", result.output)

    def test_gui_delegate_returns_result_when_wired(self):
        self.ctx.gui = lambda verb, args: __import__("sojourner.tools", fromlist=["ToolResult"]).ToolResult(True, f"did {verb}")
        result = execute("computer_click", {"x": 10, "y": 20}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("did computer_click", result.output)

    def test_gui_delegate_exception_is_caught(self):
        self.ctx.gui = lambda verb, args: (_ for _ in ()).throw(RuntimeError("driver crash"))
        result = execute("browser_screenshot", {}, self.ctx)
        self.assertFalse(result.ok)
        self.assertIn("browser_screenshot failed", result.output)
        self.assertIn("RuntimeError", result.output)

    def test_each_gui_tool_passes_correct_verb_and_args(self):
        # Every GUI handler is a thin wrapper over _gui_delegate; verify each
        # one forwards its verb and argument payload intact.
        from sojourner.tools import ToolResult

        seen = {}

        def capture(verb, args):
            seen["verb"] = verb
            seen["args"] = args
            return ToolResult(True, "ok")

        self.ctx.gui = capture
        cases = [
            ("browser_type", {"selector": "#id", "text": "hi"}),
            ("browser_click", {"selector": ".btn"}),
            ("browser_screenshot", {}),
            ("computer_open_app", {"app": "calc"}),
            ("computer_type", {"text": "hello"}),
            ("computer_key", {"key": "ctrl+c"}),
            ("computer_screenshot", {}),
        ]
        for verb, args in cases:
            result = execute(verb, args, self.ctx)
            self.assertTrue(result.ok, verb)
            self.assertEqual(seen["verb"], verb)
            self.assertEqual(seen["args"], args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
