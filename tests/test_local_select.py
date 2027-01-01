"""Tests for best-of-N candidate selection in the local HF backend."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.llm import LLMResponse, ToolCall  # noqa: E402
from sojourner.local_hf import pick_best, score_response  # noqa: E402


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
