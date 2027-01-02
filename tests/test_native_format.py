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

    def test_split_reasoning_without_think_returns_whole_text(self):
        # No <think> chain: the entire text is the answer, reasoning is empty.
        from sojourner.native_format import split_reasoning
        self.assertEqual(split_reasoning("just an answer"), ("", "just an answer"))

    def test_truncated_think_has_no_answer(self):
        reasoning, content, calls = parse_assistant_output("<think>还在思考")
        self.assertEqual(reasoning, "还在思考")
        self.assertEqual(content, "")

    def test_think_mentioned_in_prose_is_not_stripped(self):
        # Regression: a "<think>" appearing after content is the model talking
        # *about* the tag, not a reasoning chain. The old code treated any
        # "<think>" as a chain and swallowed the entire answer.
        from sojourner.native_format import split_reasoning
        self.assertEqual(
            split_reasoning("答案里提到<think>这个词"),
            ("", "答案里提到<think>这个词"))
        self.assertEqual(
            split_reasoning("前缀文字<think>中间</think>后缀"),
            ("", "前缀文字<think>中间</think>后缀"))

    def test_leading_whitespace_before_think_still_splits(self):
        # A real chain may be preceded by whitespace; it must still split.
        from sojourner.native_format import split_reasoning
        self.assertEqual(
            split_reasoning("  <think>推理</think>答案"),
            ("推理", "答案"))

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

    def test_render_segments_serialises_dict_arguments(self):
        # A tool call whose arguments are already a dict (not a JSON string)
        # must be serialised during rendering, matching the OpenAI object shape.
        msgs = [
            {"role": "user", "content": "t"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "write_file",
                              "arguments": {"path": "a.py", "content": "x"}}}]},
        ]
        rendered = render_transcript(msgs)
        self.assertIn('{"path": "a.py", "content": "x"}', rendered)

    def test_parse_strict_mode_malformed_json_keeps_raw(self):
        # A well-formed call block whose JSON body is corrupt (valid syntax to
        # the regex, invalid to json.loads) is kept as _raw_arguments rather
        # than crashing or dropping the call.
        raw = (TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + "function" + TOOL_SEP
               + 'run_shell\n```json\n{"command": "x"\n```' + TOOL_CALL_END)
        content, calls = parse_assistant_text(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "run_shell")
        self.assertEqual(calls[0].arguments, {"_raw_arguments": '{"command": "x"'})

    def test_parse_strict_mode_non_object_arguments_wrapped(self):
        # A call whose JSON parses but is a list (not an object) is wrapped as
        # {"value": ...} so downstream code always gets a dict.
        raw = (TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + "function" + TOOL_SEP
               + 'finish\n```json\n[1, 2, 3]\n```' + TOOL_CALL_END)
        content, calls = parse_assistant_text(raw)
        self.assertEqual(calls[0].arguments, {"value": [1, 2, 3]})

    def test_lenient_tool_calls_skips_chunk_without_separator(self):
        # A malformed chunk that has no tool_sep must be skipped, not treated
        # as a call. Exercise _lenient_tool_calls directly via a block that
        # only contains a partial name with no separator.
        from sojourner.native_format import _lenient_tool_calls
        text = TOOL_CALLS_BEGIN + TOOL_CALL_BEGIN + "no_sep_here_without_marker"
        calls = _lenient_tool_calls(text)
        self.assertEqual(calls, [])

    def test_longest_json_object_recovers_non_object_value(self):
        # When the body's longest JSON prefix is a list (not an object), it is
        # wrapped as {"value": ...}.
        from sojourner.native_format import _longest_json_object
        self.assertEqual(_longest_json_object('[1, 2, 3] trailing'), {"value": [1, 2, 3]})
        # A value that is a valid object prefix is returned as-is.
        self.assertEqual(_longest_json_object('{"a": 1} junk'), {"a": 1})
        # Unparseable text (or a bare scalar, which has no }/] terminator) yields
        # None; the caller then falls back to _raw_arguments.
        self.assertIsNone(_longest_json_object("not json at all"))
        self.assertIsNone(_longest_json_object("42"))

    def test_longest_json_object_skips_invalid_prefixes(self):
        # A longer prefix ending in } that is invalid JSON is skipped and the
        # search continues to the longest *valid* object prefix. Here the full
        # string ends in ']' (invalid), but the inner '{"a": 1}' is valid.
        from sojourner.native_format import _longest_json_object
        self.assertEqual(_longest_json_object('{"a": 1}]'), {"a": 1})
        # A trailing-comma object has no valid }-terminated prefix at all, so it
        # falls through to None (caller then uses _raw_arguments).
        self.assertIsNone(_longest_json_object('{"a": 1,}'))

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
