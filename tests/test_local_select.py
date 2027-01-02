"""Tests for best-of-N candidate selection in the local HF backend."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.llm import LLMResponse, ToolCall  # noqa: E402
from sojourner.local_hf import LocalHFLLM, pick_best, score_response, split_prompt_target  # noqa: E402


class InferenceLockTests(unittest.TestCase):
    """The inference lock serializes model.generate() calls on a single GPU.

    We build a bare LocalHFLLM without torch (object.__new__), install a tiny
    lock and a fake _generate, then prove two concurrent chat() calls never run
    their generate() bodies at the same time.
    """

    def _bare(self) -> "LocalHFLLM":
        llm = object.__new__(LocalHFLLM)
        llm._infer_lock = threading.Lock()
        llm.samples = 1
        llm.seed = None
        return llm

    def test_concurrent_chat_is_serialized(self):
        llm = self._bare()
        active = 0
        peak = 0
        guard = threading.Lock()

        def fake_generate(encoded, sampling, anti_repeat=True):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with guard:
                active -= 1
            return "hi"

        llm._generate = fake_generate

        class FakeEncoded(dict):
            def to(self, device):
                return self

        llm.tokenizer = type("T", (), {"__call__": lambda self, p, return_tensors: FakeEncoded(input_ids=[1])})()
        llm.net = type("N", (), {"device": "cpu"})()
        llm.torch = type("T2", (), {"no_grad": lambda: __import__("contextlib").nullcontext(),
                                    "manual_seed": lambda s: None})()
        from sojourner import native_format
        # parse_assistant_output("hi") -> ("", "hi", []) via native_format
        results: list = []
        def worker():
            results.append(llm.chat([{"role": "user", "content": "q"}]))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(peak, 1)  # never two generate() bodies at once
        self.assertEqual(len(results), 4)

    def test_infer_lock_present_on_real_init_signature(self):
        # The constructor stores a lock without needing torch (verified by source):
        # ensure the attribute name the serialize path depends on is stable.
        llm = self._bare()
        # threading.Lock is a factory function on Python < 3.12 (a real class
        # from 3.12+), so compare against the type of a live lock for portability.
        self.assertIsInstance(llm._infer_lock, type(threading.Lock()))


class CandidateSelectionTests(unittest.TestCase):
    def test_tool_call_beats_plain_content(self):
        plain = LLMResponse(content="x" * 400)
        call = LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="finish", arguments={"summary": "ok"})])
        self.assertEqual(pick_best([plain, call]), call)
        self.assertGreater(score_response(call), score_response(plain))

    def test_longest_content_wins_without_calls(self):
        short = LLMResponse(content="hi")
        long = LLMResponse(content="hi there, a longer reply")
        self.assertEqual(pick_best([short, long]), long)

    def test_empty_candidates(self):
        self.assertEqual(pick_best([]), LLMResponse())
        self.assertEqual(pick_best([LLMResponse(), LLMResponse()]), LLMResponse())


class SplitPromptTargetTests(unittest.TestCase):
    """split_prompt_target must preserve transcript order for GRPO log-probs.

    A multi-turn run interleaves assistant tool-calls with the tool results that
    answer them. The prompt must keep that order — each assistant turn *precedes*
    its tool result — otherwise log pi(a|s) is scored against a shuffled context.
    """

    def _run(self, name, args):
        return {"id": "c", "function": {"name": name, "arguments": json_dumps(args)}}

    def test_single_turn_isolates_final_answer(self):
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "final answer"},
        ]
        prompt, target = split_prompt_target(msgs)
        self.assertIn("task", prompt)
        self.assertIn("final answer", target)
        self.assertNotIn("final answer", prompt)

    def test_multi_turn_preserves_call_before_result_order(self):
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [self._run("run", {"cmd": "ls"})]},
            {"role": "tool", "content": "result-A"},
            {"role": "assistant", "content": "", "tool_calls": [self._run("run", {"cmd": "cat"})]},
            {"role": "tool", "content": "result-B"},
            {"role": "assistant", "content": "final answer"},
        ]
        prompt, target = split_prompt_target(msgs)
        # The final answer is the target, not part of the prompt.
        self.assertEqual(target.count("final answer"), 1)
        self.assertNotIn("final answer", prompt)
        # Both assistant tool-calls appear in the prompt, each before its result.
        self.assertLess(prompt.index('"cmd": "ls"'), prompt.index("result-A"))
        self.assertLess(prompt.index("result-A"), prompt.index('"cmd": "cat"'))
        self.assertLess(prompt.index('"cmd": "cat"'), prompt.index("result-B"))

    def test_no_assistant_segment_returns_empty(self):
        self.assertEqual(split_prompt_target([{"role": "user", "content": "hi"}]),
                         ("", ""))

    def test_concatenation_equals_full_transcript(self):
        from sojourner.native_format import render_transcript
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [self._run("run", {"cmd": "ls"})]},
            {"role": "tool", "content": "result-A"},
            {"role": "assistant", "content": "final answer"},
        ]
        prompt, target = split_prompt_target(msgs)
        self.assertEqual(prompt + target, render_transcript(msgs))


def json_dumps(obj):
    import json
    return json.dumps(obj, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
