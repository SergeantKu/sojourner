"""Tests for the SFT text renderer in train/train_lora.py (no torch needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

import train_lora  # noqa: E402


class RenderTests(unittest.TestCase):
    def test_fallback_format(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
            {"role": "tool", "name": "read_file", "content": "ok"},
        ]
        text = train_lora.render_text(object(), messages)
        self.assertIn("### System\ns", text)
        self.assertIn("### User\nu", text)
        self.assertIn("[tool_call:read_file]", text)
        self.assertIn("### Tool result (read_file)\nok", text)

    def test_deepseek_native_tool_tokens(self):
        class DeepSeekTok:
            chat_template = "{% ... '<｜tool▁calls▁begin｜>' ... %}"

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "make a file"},
            {"role": "assistant", "content": "sure", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "write_file", "arguments": '{"path": "a.txt", "content": "x"}'}},
                {"id": "c2", "type": "function",
                 "function": {"name": "run_shell", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": '{"ok": true, "output": "wrote"}'},
            {"role": "tool", "tool_call_id": "c2", "name": "run_shell", "content": '{"ok": true, "output": "a.txt"}'},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c3", "type": "function",
                 "function": {"name": "finish", "arguments": '{"summary": "done"}'}}]},
            {"role": "tool", "tool_call_id": "c3", "name": "finish", "content": '{"ok": true, "output": "done"}'},
        ]
        text = train_lora.render_text(DeepSeekTok(), messages)
        self.assertEqual(text.count("<｜tool▁call▁begin｜>"), 3)
        self.assertEqual(text.count("<｜tool▁calls▁begin｜>"), 2)
        self.assertEqual(text.count("<｜tool▁calls▁end｜>"), 2)
        self.assertEqual(text.count("<｜tool▁outputs▁begin｜>"), 2)
        self.assertEqual(text.count("<｜tool▁outputs▁end｜>"), 2)
        self.assertIn("sure<｜tool▁calls▁begin｜>", text)
        self.assertIn("function<｜tool▁sep｜>write_file\n```json\n", text)
        self.assertLess(text.index("write_file\n```json"), text.index("<｜tool▁outputs▁begin｜>"))

    def test_split_indices_is_deterministic_and_disjoint(self):
        train, val = train_lora.split_indices(28, 0.15, 42)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(train), 24)
        self.assertEqual(sorted(train + val), list(range(28)))
        self.assertFalse(set(train) & set(val))
        self.assertEqual((train, val), train_lora.split_indices(28, 0.15, 42))
        self.assertEqual(train_lora.split_indices(28, 0.0, 42), (list(range(28)), []))
        self.assertEqual(len(train_lora.split_indices(3, 0.9, 7)[1]), 2)  # always keeps >=1 train example

    def test_prefers_tokenizer_template(self):
        class Tok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return "<template-output>"

        self.assertEqual(train_lora.render_text(Tok(), []), "<template-output>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
