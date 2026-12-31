"""Tests for the DeepSeek native tool-call format shared by training and local inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.native_format import (  # noqa: E402
    ASSISTANT, EOS, TOOL_CALLS_BEGIN, TOOL_CALLS_END, TOOL_CALL_BEGIN, TOOL_CALL_END,
    TOOL_SEP, parse_assistant_text, render_transcript,
)


class NativeFormatTests(unittest.TestCase):
    def test_parse_multi_call_with_leading_text(self):
        raw = (
            "I will create the file and run it."
            + TOOL_CALLS_BEGIN
            + TOOL_CALL_BEGIN + "function" + TOOL_SEP + 'write_file\n```json\n{"path": "a.py", "content": "x"}\n```' + TOOL_CALL_END
            + TOOL_CALL_BEGIN + "function" + TOOL_SEP + 'run_shell\n```json\n{"command": "python a.py"}\n```' + TOOL_CALL_END
            + TOOL_CALLS_END + EOS + "trailing junk"
        )
        content, calls = parse_assistant_text(raw)
        self.assertEqual(content, "I will create the file and run it.")
        self.assertEqual([c.name for c in calls], ["write_file", "run_shell"])
        self.assertEqual(calls[0].arguments, {"path": "a.py", "content": "x"})
        self.assertEqual(calls[1].arguments, {"command": "python a.py"})
        self.assertEqual(calls[0].id, "call_1")

    def test_parse_plain_answer(self):
        content, calls = parse_assistant_text("Just a reply." + EOS + "junk")
        self.assertEqual(content, "Just a reply.")
        self.assertEqual(calls, [])

    def test_round_trip_render_then_parse(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "finish", "arguments": '{"summary": "done"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "finish", "content": '{"ok": true, "output": "done"}'},
        ]
        rendered = render_transcript(messages, add_generation_prompt=True)
        self.assertTrue(rendered.endswith(ASSISTANT))
        self.assertEqual(rendered.count(TOOL_CALLS_BEGIN), 1)
        generated = rendered[rendered.index(ASSISTANT + "x") if False else rendered.index(TOOL_CALLS_BEGIN):]
        content, calls = parse_assistant_text(generated)
        self.assertEqual(content, "")
        self.assertEqual(calls[0].name, "finish")
        self.assertEqual(calls[0].arguments, {"summary": "done"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
