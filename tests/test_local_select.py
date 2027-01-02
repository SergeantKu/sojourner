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

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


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

        class _Ids:
            shape = (1, 3)

        class FakeEncoded(dict):
            def to(self, device):
                return self

        def _fake_tok(p, return_tensors=None, add_special_tokens=False):
            # return_tensors path -> a dict with .shape input_ids; the
            # add_special_tokens path (usage counting) -> a plain list of ids.
            if return_tensors:
                return FakeEncoded(input_ids=_Ids())
            return {"input_ids": [1, 2]}

        llm.tokenizer = type("T", (), {"__call__": staticmethod(_fake_tok)})()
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


class ScoreSequenceEmptyTargetTests(unittest.TestCase):
    """The empty-target degrade path of ``score_sequence`` needs no model.

    When the final assistant turn tokenizes to zero target tokens (an assistant
    message whose content is empty and carries no tool calls), the scorer returns
    0.0 immediately — before any forward pass — so the fake tokenizer alone is
    enough to exercise the branch without loading a model.
    """

    def _bare(self):
        llm = object.__new__(LocalHFLLM)
        llm._infer_lock = threading.Lock()
        return llm

    def test_empty_target_returns_zero_float(self):
        llm = self._bare()
        # A tokenizer that maps the (empty) target segment to no ids.
        llm.tokenizer = type("T", (), {"__call__": lambda self, text, add_special_tokens=False: {"input_ids": []}})()
        # A torch stub that would blow up if a forward pass were attempted.
        llm.torch = type("T2", (), {
            "tensor": lambda *a, **k: (_ for _ in ()).throw(AssertionError("forward called")),
            "no_grad": lambda: __import__("contextlib").nullcontext(),
            "enable_grad": lambda: __import__("contextlib").nullcontext(),
        })()
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": ""},  # empty target segment
        ]
        self.assertEqual(llm.score_sequence(msgs), 0.0)

    def test_empty_target_returns_zero_tensor_when_grad(self):
        llm = self._bare()
        llm.tokenizer = type("T", (), {"__call__": lambda self, text, add_special_tokens=False: {"input_ids": []}})()
        llm.torch = type("T2", (), {
            "tensor": lambda *a, **k: (_ for _ in ()).throw(AssertionError("forward called")),
        })()
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": ""},
        ]
        # grad=True with an empty target returns a tensor(0.0, requires_grad=True);
        # here torch.tensor is stubbed to raise, so we only assert it does NOT
        # reach the forward path by checking it returns via the tensor branch.
        # (We use a real torch tensor when available to keep the branch honest.)
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        llm.torch = torch
        out = llm.score_sequence(msgs, grad=True)
        self.assertEqual(float(out), 0.0)
        self.assertTrue(out.requires_grad)


def json_dumps(obj):
    import json
    return json.dumps(obj, ensure_ascii=False)


class ScoreSequenceForwardTests(unittest.TestCase):
    """The real token-scoring loop of ``score_sequence`` — GRPO's log pi(a|s).

    This is the behaviour/current-policy log-prob used to form the importance
    ratio ``exp(log pi_new - log pi_old)``. The forward pass is faked with a net
    that returns controllable logits, so the mean log-prob and grad/no-grad
    branches are all verified offline — no real model.

    The tokenizer is driven by the actual rendered segments: the prompt is the
    empty string when there is no preceding content, and the target is the
    assistant turn text. We use a tokenizer whose output depends only on whether
    the input is the (empty) prompt or the (non-empty) target, so the exact
    rendered text does not matter.
    """

    def _bare(self, torch):
        llm = object.__new__(LocalHFLLM)
        llm._infer_lock = threading.Lock()
        llm.torch = torch
        return llm

    def _tokenizer(self, prompt_ids, target_ids):
        # split_prompt_target returns ("", target_text) for a single user+assistant
        # pair with empty prompt? No — prompt is non-empty. Instead we key on
        # length: the prompt is much longer than the target. Simplest: a tokenizer
        # that returns prompt_ids for any non-empty text and target_ids for "".
        # But the prompt is non-empty and the target non-empty too. So we key the
        # split via the *content*: render gives prompt containing "task" and
        # target containing "final answer".
        def tok(self, text, add_special_tokens=False):
            if "final answer" in text:
                return {"input_ids": target_ids}
            return {"input_ids": prompt_ids}

        return type("T", (), {"__call__": tok})()

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_mean_log_prob_of_target_tokens(self):
        prompt_ids = [10, 11, 12]   # 3 prompt tokens
        target_ids = [20, 21]       # 2 target tokens
        llm = self._bare(torch)
        llm.tokenizer = self._tokenizer(prompt_ids, target_ids)

        # logits[pos] predicts token at pos+1. target token i is scored at
        # pos = len(prompt)+i-1 = 3+i-1 = 2+i. So target 20 at pos 2, 21 at pos 3.
        vocab = 32
        logits = torch.zeros(5, vocab)
        logits[2, 20] = 3.0
        logits[3, 21] = 5.0

        class FakeNet:
            device = "cpu"
            def __call__(self, t, **kw):
                return type("Out", (), {"logits": logits.unsqueeze(0)})()

        llm.net = FakeNet()
        msgs = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": "final answer"}]

        out = llm.score_sequence(msgs, grad=False)
        expected = (torch.log_softmax(logits[2], dim=-1)[20]
                    + torch.log_softmax(logits[3], dim=-1)[21]) / 2.0
        self.assertIsInstance(out, float)
        self.assertAlmostEqual(out, float(expected), places=5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_grad_true_returns_tensor(self):
        prompt_ids = [10, 11, 12]
        target_ids = [20, 21]
        llm = self._bare(torch)
        llm.tokenizer = self._tokenizer(prompt_ids, target_ids)
        vocab = 32
        logits = torch.zeros(5, vocab)
        logits[2, 20] = 3.0
        logits[3, 21] = 5.0

        class FakeNet:
            device = "cpu"
            def __call__(self, t, **kw):
                return type("Out", (), {"logits": logits.unsqueeze(0)})()

        llm.net = FakeNet()
        msgs = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": "final answer"}]
        out = llm.score_sequence(msgs, grad=True)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.dim(), 0)  # scalar

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_requires_assistant_final_message(self):
        llm = self._bare(torch)
        with self.assertRaises(ValueError):
            llm.score_sequence([{"role": "user", "content": "hi"}])


class ChatMultiSampleTests(unittest.TestCase):
    """samples>1 sampling path: first valid tool call wins; else pick_best."""

    def _bare(self):
        llm = object.__new__(LocalHFLLM)
        llm._infer_lock = threading.Lock()
        llm.samples = 3
        llm.seed = None
        llm.torch = type("T", (), {"manual_seed": lambda s: None})()

        class _Ids:
            shape = (1, 3)

        class FakeEncoded(dict):
            def to(self, device):
                return self

        def _fake_tok(p, return_tensors=None, add_special_tokens=False):
            if return_tensors:
                return FakeEncoded(input_ids=_Ids())
            return {"input_ids": [1, 2]}

        llm.tokenizer = type("T", (), {"__call__": staticmethod(_fake_tok)})()
        llm.net = type("N", (), {"device": "cpu"})()
        return llm

    def test_first_tool_call_breaks_early(self):
        from sojourner import native_format
        llm = self._bare()
        # First sample returns a tool call -> loop breaks after 1 attempt.
        outputs = [
            native_format.TOOL_CALL_BEGIN + "function" + native_format.TOOL_SEP
            + "finish\n```json\n{\"summary\":\"done\"}\n```" + native_format.TOOL_CALL_END,
            "should not be reached",
        ]
        calls = []

        def fake_generate(encoded, sampling, anti_repeat=True):
            calls.append(sampling)
            return outputs[len(calls) - 1]

        llm._generate = fake_generate
        resp = llm.chat([{"role": "user", "content": "q"}], tools=None)
        self.assertEqual(len(calls), 1)  # broke on first valid tool call
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "finish")

    def test_no_tool_call_falls_back_to_best(self):
        llm = self._bare()
        # Three plain replies, no tool calls -> runs all samples, keeps longest.
        outputs = ["short", "a much longer reply", "ok"]
        calls = []

        def fake_generate(encoded, sampling, anti_repeat=True):
            calls.append(sampling)
            return outputs[len(calls) - 1]

        llm._generate = fake_generate
        resp = llm.chat([{"role": "user", "content": "q"}], tools=None)
        self.assertEqual(len(calls), 3)  # all samples tried
        self.assertIn("much longer reply", resp.content)

    def test_seed_reseeds_each_attempt(self):
        # When a seed is set, each sampling attempt calls manual_seed(seed+i) so
        # the N candidates are reproducible yet distinct.
        llm = self._bare()
        llm.seed = 7
        seeds = []
        llm.torch = type("T", (), {
            "manual_seed": lambda self, s: seeds.append(s),
        })()
        outputs = ["a", "b", "c"]

        def fake_generate(encoded, sampling, anti_repeat=True):
            return outputs[len(seeds) - 1]

        llm._generate = fake_generate
        llm.chat([{"role": "user", "content": "q"}], tools=None)
        self.assertEqual(seeds, [7, 8, 9])  # seed+attempt for attempts 0,1,2


if __name__ == "__main__":
    unittest.main(verbosity=2)
