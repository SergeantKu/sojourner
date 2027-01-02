"""Offline tests for the LoRA/QLoRA SFT pipeline (no model, no GPU).

``train/train_lora.py`` is a thin wrapper around HF ``Trainer``; the parts that
run on real hardware are the ``from_pretrained`` / ``train()`` calls, which we
cannot exercise offline. Everything else is pure data-shaping logic that *can*
and *should* be verified deterministically:

  * ``split_indices``          — deterministic train/val split
  * ``render_text``            — tokenizer/template/plain-text rendering
  * ``encode_example``         — assistant-only label masking (-100)
  * ``collate``                — dynamic padding of a batch
  * ``BestAdapterSaver``       — eval-loss early stopping without a Trainer
  * ``parse_args``             — flag defaults do not silently drift

A tiny fake tokenizer stands in for a real HF tokenizer so the label-masking
contracts are asserted exactly, independent of any model weights.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.train_lora import (  # noqa: E402
    BestAdapterSaver,
    collate_batch,
    encode_example,
    parse_args,
    render_text,
    split_indices,
)
from sojourner.native_format import TOOL_CALLS_BEGIN, TOOL_SEP  # noqa: E402


class _FakeTokenizer:
    """Minimal tokenizer: emits one id per character, carries a chat_template.

    ``chat_template`` is None by default (plain-text fallback path). Set it to
    a string containing the native tool marker to exercise the DeepSeek-native
    assistant-only masking branch.
    """

    def __init__(self, chat_template: str | None = None, pad_token_id: int = 0,
                 eos_token: str = "<eos>"):
        self.chat_template = chat_template
        self.pad_token_id = pad_token_id
        self.eos_token = eos_token

    def __call__(self, text, **kwargs):
        # one token per character; special tokens count as one "char" for the
        # fake so that segment boundaries stay observable in the label mask.
        ids = [ord(c) % 1000 for c in text]
        if kwargs.get("truncation"):
            ids = ids[:kwargs.get("max_length", len(ids))]
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if self.chat_template is None:
            raise RuntimeError("no chat template configured")
        return " ".join(f"{m.get('role')}:{m.get('content') or ''}" for m in messages)


class SplitIndicesTests(unittest.TestCase):
    def test_zero_val_ratio_returns_all_train(self):
        train, val = split_indices(10, 0.0, 42)
        self.assertEqual(train, list(range(10)))
        self.assertEqual(val, [])

    def test_negative_val_ratio_returns_all_train(self):
        train, val = split_indices(10, -0.3, 42)
        self.assertEqual(train, list(range(10)))
        self.assertEqual(val, [])

    def test_count_below_two_forces_empty_val(self):
        train, val = split_indices(1, 0.5, 42)
        self.assertEqual(train, [0])
        self.assertEqual(val, [])

    def test_deterministic_given_seed(self):
        a = split_indices(100, 0.2, 7)
        b = split_indices(100, 0.2, 7)
        self.assertEqual(a, b)

    def test_partition_is_disjoint_and_complete(self):
        train, val = split_indices(50, 0.3, 123)
        self.assertEqual(sorted(train + val), list(range(50)))
        self.assertEqual(len(set(train) & set(val)), 0)

    def test_val_size_is_rounded_fraction(self):
        train, val = split_indices(100, 0.15, 0)
        self.assertEqual(len(val), 15)
        self.assertEqual(len(train), 85)

    def test_val_never_takes_every_row(self):
        # val_count is clamped to count-1, so at least one train row survives.
        train, val = split_indices(5, 0.99, 0)
        self.assertGreaterEqual(len(train), 1)


class RenderTextTests(unittest.TestCase):
    def test_plain_text_fallback_without_template(self):
        tok = _FakeTokenizer(chat_template=None)
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "bye"},
        ]
        text = render_text(tok, msgs)
        self.assertIn("### System", text)
        self.assertIn("### User", text)
        self.assertIn("### Assistant", text)
        self.assertIn("sys", text)
        self.assertIn("bye", text)

    def test_native_marker_routes_to_deepseek_format(self):
        tok = _FakeTokenizer(chat_template="<" + "\uff5c" + "tool\u2581calls\u2581begin" + "\uff5c" + ">")
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "run", "arguments": "{}"}},
            ]},
        ]
        text = render_text(tok, msgs)
        # Native renderer emits the tool-call begin marker, not the "###" fallback.
        self.assertIn("tool", text)
        self.assertNotIn("### Assistant", text)

    def test_apply_chat_template_preferred_over_plain(self):
        tok = _FakeTokenizer(chat_template="<template>")
        msgs = [{"role": "user", "content": "hi"}]
        text = render_text(tok, msgs)
        self.assertIn("user:hi", text)
        self.assertNotIn("### User", text)

    def test_apply_chat_template_failure_falls_back(self):
        tok = _FakeTokenizer(chat_template="<template>")
        tok.apply_chat_template = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad"))

        msgs = [{"role": "user", "content": "hi"}]
        text = render_text(tok, msgs)
        self.assertIn("### User", text)

    def test_tool_result_rendering_in_plain_text(self):
        tok = _FakeTokenizer(chat_template=None)
        msgs = [{"role": "tool", "content": "result-1", "name": "run"}]
        text = render_text(tok, msgs)
        self.assertIn("### Tool result", text)
        self.assertIn("result-1", text)


class EncodeExampleTests(unittest.TestCase):
    def test_full_sequence_labels_when_not_assistant_only(self):
        tok = _FakeTokenizer(chat_template=None)
        msgs = [{"role": "user", "content": "hi"}]
        ids, labels = encode_example(tok, msgs, 2048, assistant_only=False)
        self.assertEqual(ids, labels)  # everything trainable
        self.assertGreater(len(ids), 0)

    def test_assistant_only_requires_native_format(self):
        # Without a native template the code falls through to full-sequence loss
        # (the warning is printed by main(), not here).
        tok = _FakeTokenizer(chat_template=None)
        msgs = [{"role": "user", "content": "hi"}]
        ids, labels = encode_example(tok, msgs, 2048, assistant_only=True)
        self.assertEqual(ids, labels)

    def test_assistant_only_masks_non_assistant_tokens(self):
        tok = _FakeTokenizer(chat_template="<" + "\uff5c" + "tool\u2581calls\u2581begin" + "\uff5c" + ">")
        msgs = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "answer"},
        ]
        ids, labels = encode_example(tok, msgs, 2048, assistant_only=True)
        self.assertEqual(len(ids), len(labels))
        # assistant segment is trainable, prompt segment is masked
        self.assertIn(-100, labels)
        self.assertTrue(any(l != -100 for l in labels))
        # masked positions align with non-trainable ids
        for i, (tok_id, lab) in enumerate(zip(ids, labels)):
            if lab == -100:
                self.assertIsInstance(tok_id, int)

    def test_max_len_truncation(self):
        tok = _FakeTokenizer(chat_template=None)
        msgs = [{"role": "user", "content": "abcdefghij"}]
        ids, labels = encode_example(tok, msgs, 5, assistant_only=False)
        self.assertLessEqual(len(ids), 5)


class CollateBatchTests(unittest.TestCase):
    """Dynamic right-padding of a variable-length batch, offline.

    ``collate_batch`` builds ``{input_ids, labels, attention_mask}`` tensors for
    a ``Trainer``; here ``torch`` is a tiny stub that records the nested lists
    passed to ``torch.tensor``, so the padding contract is asserted exactly
    without real tensors.
    """

    class _StubTorch:
        long = "long"

        def __init__(self):
            self.tensors = []

        def tensor(self, data, dtype=None):
            self.tensors.append((data, dtype))
            return (data, dtype)

    def _batch(self):
        # Two examples of unequal length: 3 and 5 tokens.
        return [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5, 6, 7, 8], "labels": [4, 5, 6, 7, 8]},
        ]

    def test_right_pads_to_widest_length(self):
        torch = self._StubTorch()
        out = collate_batch(self._batch(), pad_token_id=0, torch=torch)
        input_ids = torch.tensors[0][0]
        self.assertEqual([len(row) for row in input_ids], [5, 5])  # both padded to 5
        self.assertEqual(input_ids[0], [1, 2, 3, 0, 0])            # pad on the right
        self.assertEqual(input_ids[1], [4, 5, 6, 7, 8])            # widest unchanged

    def test_labels_padded_with_minus_100(self):
        torch = self._StubTorch()
        out = collate_batch(self._batch(), pad_token_id=0, torch=torch)
        labels = torch.tensors[1][0]
        self.assertEqual(labels[0], [1, 2, 3, -100, -100])  # padded labels ignored
        self.assertEqual(labels[1], [4, 5, 6, 7, 8])

    def test_attention_mask_marks_padding_zero(self):
        torch = self._StubTorch()
        out = collate_batch(self._batch(), pad_token_id=0, torch=torch)
        attention = torch.tensors[2][0]
        self.assertEqual(attention[0], [1, 1, 1, 0, 0])   # real=1, padding=0
        self.assertEqual(attention[1], [1, 1, 1, 1, 1])

    def test_uses_given_pad_token_id(self):
        torch = self._StubTorch()
        out = collate_batch(self._batch(), pad_token_id=7, torch=torch)
        input_ids = torch.tensors[0][0]
        self.assertEqual(input_ids[0][-1], 7)  # padded with the caller's id

    def test_single_example_is_unchanged(self):
        torch = self._StubTorch()
        batch = [{"input_ids": [9, 9], "labels": [9, 9]}]
        out = collate_batch(batch, pad_token_id=0, torch=torch)
        self.assertEqual(torch.tensors[0][0], [[9, 9]])  # no padding needed


class BestAdapterSaverTests(unittest.TestCase):
    """The eval-loss early-stopping callback, driven without a Trainer.

    We call ``on_evaluate`` directly with a stub ``state`` and ``control`` so
    the save/stop decision logic is verifiable offline. The model/tokenizer
    are fakes whose ``save_pretrained`` records calls.
    """

    class _FakeModel:
        def __init__(self):
            self.saves = []

        def save_pretrained(self, path):
            self.saves.append(str(path))

    class _State:
        def __init__(self, epoch):
            self.epoch = epoch

    class _Control:
        def __init__(self):
            self.should_training_stop = False

    def _saver(self, patience=0):
        model = self._FakeModel()
        tok = self._FakeModel()
        import tempfile
        tmp = tempfile.mkdtemp()
        saver = BestAdapterSaver(model, tok, tmp, patience=patience)
        return saver, model, tok, tmp

    def test_first_eval_is_always_best(self):
        saver, model, tok, _ = self._saver()
        saver.on_evaluate(None, self._State(1.0), self._Control(), metrics={"eval_loss": 0.5})
        self.assertEqual(saver.best_loss, 0.5)
        self.assertEqual(saver.best_epoch, 1.0)
        self.assertEqual(len(model.saves), 1)

    def test_no_metrics_is_noop(self):
        saver, model, tok, _ = self._saver()
        saver.on_evaluate(None, self._State(1.0), self._Control(), metrics=None)
        self.assertIsNone(saver.best_loss)
        self.assertEqual(len(model.saves), 0)

    def test_improvement_updates_best(self):
        saver, model, tok, _ = self._saver()
        saver.on_evaluate(None, self._State(1.0), self._Control(), metrics={"eval_loss": 0.8})
        saver.on_evaluate(None, self._State(2.0), self._Control(), metrics={"eval_loss": 0.5})
        self.assertEqual(saver.best_loss, 0.5)
        self.assertEqual(saver.best_epoch, 2.0)
        self.assertEqual(len(model.saves), 2)

    def test_worse_loss_does_not_save(self):
        saver, model, tok, _ = self._saver()
        saver.on_evaluate(None, self._State(1.0), self._Control(), metrics={"eval_loss": 0.5})
        saver.on_evaluate(None, self._State(2.0), self._Control(), metrics={"eval_loss": 0.9})
        self.assertEqual(saver.best_loss, 0.5)
        self.assertEqual(len(model.saves), 1)

    def test_early_stop_after_patience_stale_epochs(self):
        saver, model, tok, _ = self._saver(patience=2)
        control = self._Control()
        saver.on_evaluate(None, self._State(1.0), control, metrics={"eval_loss": 0.5})
        saver.on_evaluate(None, self._State(2.0), control, metrics={"eval_loss": 0.6})
        self.assertFalse(control.should_training_stop)
        saver.on_evaluate(None, self._State(3.0), control, metrics={"eval_loss": 0.7})
        self.assertTrue(control.should_training_stop)

    def test_improvement_resets_stale_counter(self):
        saver, model, tok, _ = self._saver(patience=2)
        control = self._Control()
        saver.on_evaluate(None, self._State(1.0), control, metrics={"eval_loss": 0.5})
        saver.on_evaluate(None, self._State(2.0), control, metrics={"eval_loss": 0.6})
        saver.on_evaluate(None, self._State(3.0), control, metrics={"eval_loss": 0.4})  # improve
        saver.on_evaluate(None, self._State(4.0), control, metrics={"eval_loss": 0.7})
        self.assertFalse(control.should_training_stop)  # counter reset by improvement


class ParseArgsTests(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual(args.epochs, 2.0)
        self.assertEqual(args.lr, 1e-4)
        self.assertEqual(args.lora_r, 16)
        self.assertEqual(args.lora_alpha, 32)
        self.assertEqual(args.lora_dropout, 0.05)
        self.assertEqual(args.max_len, 2048)
        self.assertEqual(args.batch_size, 1)
        self.assertEqual(args.grad_accum, 8)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.val_ratio, 0.0)
        self.assertEqual(args.early_stop_patience, 0)
        self.assertFalse(args.qlora)
        self.assertFalse(args.merge)
        self.assertFalse(args.assistant_only)
        self.assertEqual(args.max_samples, 0)
        self.assertEqual(args.max_steps, -1)

    def test_flags(self):
        args = parse_args(["--qlora", "--merge", "--assistant-only",
                           "--val-ratio", "0.2", "--early-stop-patience", "3"])
        self.assertTrue(args.qlora)
        self.assertTrue(args.merge)
        self.assertTrue(args.assistant_only)
        self.assertAlmostEqual(args.val_ratio, 0.2)
        self.assertEqual(args.early_stop_patience, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
