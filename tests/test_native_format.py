"""Tests for the DeepSeek native tool-call format shared by training and local inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from sojourner.native_format import (  # noqa: E402
    ASSISTANT, EOS, TOOL_CALLS_BEGIN, TOOL_CALLS_END, TOOL_CALL_BEGIN, TOOL_CALL_END,
    TOOL_SEP, parse_assistant_output, parse_assistant_text, render_segments, render_transcript,
)
import train_lora  # noqa: E402


class CharTok:
    """Character-level fake tokenizer sufficient for encode_example tests."""

    chat_template = "{% tool▁calls▁begin %}"

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None, padding=False):
        ids = [ord(char) % 97 + 1 for char in text]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}


SAMPLE_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "make a file"},
    {"role": "assistant", "content": "sure", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "write_file", "arguments": '{"path": "a.txt"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": '{"ok": true}'},
    {"role": "assistant", "content": "done"},
]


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

    def test_parse_strips_role_artifacts(self):
        content, calls = parse_assistant_text(
            "<\uff5catri>我是 Sojourner，本地 AI 助手。<\uff5catri>")
        self.assertEqual(content, "我是 Sojourner，本地 AI 助手。")
        self.assertEqual(calls, [])

    def test_split_reasoning_and_output(self):
        text = "<think>先分析要点\n再核对</think>最终答案" + TOOL_CALLS_BEGIN
        reasoning, content, calls = parse_assistant_output(text)
        self.assertIn("先分析要点", reasoning)
        self.assertEqual(content, "最终答案")
        self.assertEqual(calls, [])

    def test_truncated_think_has_no_answer(self):
        reasoning, content, calls = parse_assistant_output("<think>还在思考")
        self.assertEqual(reasoning, "还在思考")
        self.assertEqual(content, "")

    def test_parse_lenient_recovers_unterminated_call(self):
        # strict regex requires a closed block; the lenient fallback must
        # recover the call so the agent loop is not left with an empty step
        text = TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + "function" + TOOL_SEP \
            + 'write_file\n```json\n{"path": "a.py", "content": "x"}'
        content, calls = parse_assistant_text(text)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "write_file")
        self.assertEqual(calls[0].arguments["path"], "a.py")

    def test_parse_lenient_recovers_truncated_json(self):
        text = TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + "function" + TOOL_SEP \
            + 'finish\n```json\n{"summary": "cre'
        _, calls = parse_assistant_text(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "finish")
        self.assertIn("_raw_arguments", calls[0].arguments)

    def test_parse_lenient_ignores_garbage_block(self):
        text = TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + TOOL_SEP + "\n???"
        _, calls = parse_assistant_text(text)
        self.assertEqual(calls, [])

    def test_parse_keeps_text_around_malformed_artifact(self):
        content, calls = parse_assistant_text("<\uff5cAssistant\uff5c>你好")
        self.assertEqual(content, "你好")
        self.assertEqual(calls, [])

    def test_parse_does_not_eat_real_fullwidth_bar_content(self):
        # A real answer may legitimately contain a fullwidth-bar less-than
        # followed by a greater-than (e.g. "x <｜3 > 2" or "a <｜ b 且 c > d").
        # The role-artifact cleaner must NOT treat that as a leaked template
        # marker and silently delete the prose.
        content, calls = parse_assistant_text("a <\uff5c b \u4e14 c > d")
        self.assertEqual(content, "a <\uff5c b \u4e14 c > d")
        self.assertEqual(calls, [])
        content2, _ = parse_assistant_text("\u4ee3\u7801: x <\uff5c3 > 2")
        self.assertEqual(content2, "\u4ee3\u7801: x <\uff5c3 > 2")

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

    def test_render_segments_marks_only_assistant_turns(self):
        segments = render_segments(SAMPLE_MESSAGES)
        self.assertEqual("".join(text for text, _ in segments), render_transcript(SAMPLE_MESSAGES))
        trainable = [text for text, flag in segments if flag]
        self.assertEqual(len(trainable), 2)
        self.assertTrue(all(text.startswith(ASSISTANT) for text in trainable))
        self.assertTrue(trainable[0].startswith(ASSISTANT + "sure" + TOOL_CALLS_BEGIN))
        self.assertEqual(trainable[1], ASSISTANT + "done" + EOS)

    def test_encode_example_assistant_only_masking(self):
        segments = render_segments(SAMPLE_MESSAGES)
        assistant_chars = sum(len(text) for text, flag in segments if flag)
        total_chars = sum(len(text) for text, _ in segments)

        ids_full, labels_full = train_lora.encode_example(CharTok(), SAMPLE_MESSAGES, 10_000, assistant_only=False)
        ids_mask, labels_mask = train_lora.encode_example(CharTok(), SAMPLE_MESSAGES, 10_000, assistant_only=True)

        self.assertEqual(ids_full, ids_mask)
        self.assertEqual(ids_full, labels_full)
        self.assertEqual(len(ids_mask), total_chars)
        self.assertEqual(labels_mask.count(-100), total_chars - assistant_chars)
        non_masked = [label for label in labels_mask if label != -100]
        self.assertEqual(len(non_masked), assistant_chars)
        for token_id, label in zip(ids_mask, labels_mask):
            if label != -100:
                self.assertEqual(token_id, label)

    def test_encode_example_truncates_to_max_len(self):
        ids, labels = train_lora.encode_example(CharTok(), SAMPLE_MESSAGES, 25, assistant_only=True)
        self.assertEqual(len(ids), 25)
        self.assertEqual(len(labels), 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
