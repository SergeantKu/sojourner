"""Offline tests for LocalHFLLM.__init__ / _generate configuration logic.

``LocalHFLLM.__init__`` imports ``torch`` and ``transformers`` and calls
``from_pretrained`` — the parts that need real model weights. But everything
around those calls is pure, deterministic configuration (device/dtype mapping,
sampling-parameter clamping, generation-config scrubbing, EOS/pad id assembly)
that *can* and *should* be verified without a model.

We inject a fake ``transformers`` module (via ``sys.modules``) whose
``AutoTokenizer`` / ``AutoModelForCausalLM`` return stubs, and a real ``torch``
so the dtype attributes (``torch.float16``/``float32``) resolve. ``_generate``
is exercised with a stub ``net.generate`` that returns a controllable tensor,
so the decode / new-token slicing path runs end-to-end offline.
"""

from __future__ import annotations

import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from sojourner import native_format  # noqa: E402
from sojourner.local_hf import LocalHFLLM  # noqa: E402


class _FakeTokenizer:
    """Stub tokenizer with the small surface __init__/chat touch."""

    def __init__(self):
        self.eos_token_id = 2
        self.pad_token_id = None

    def convert_tokens_to_ids(self, token):
        # EOS marker -> 2; anything else -> a deterministic dummy id.
        return 2 if token == native_format.EOS else 1

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        # return_tensors path -> a BatchEncoding-like dict with a .to() method;
        # the add_special_tokens path is used by _usage to count completion tokens.
        if return_tensors:
            class _Encoded(dict):
                def to(self, device):
                    return self
            return _Encoded(input_ids=torch.tensor([[1, 2, 3]]))
        return {"input_ids": [1, 2, 3]}

    def decode(self, new_tokens, skip_special_tokens=False):
        return "decoded"


class _FakeNet:
    def __init__(self):
        self.device = "cpu"
        self.eval_called = False
        self.generation_config = types.SimpleNamespace(
            do_sample=True, temperature=0.9, top_p=0.9, top_k=50)
        self.generated = None

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        # Return a [1, len] tensor so the new-token slicing path runs.
        full = torch.tensor([[1, 2, 3, 4, 5]])
        return full


def _install_fake_transformers():
    """Patch ``transformers`` into sys.modules so the local import resolves."""
    fake_tok = _FakeTokenizer()
    fake_net = _FakeNet()

    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = mock.Mock()
    mod.AutoTokenizer.from_pretrained = mock.Mock(return_value=fake_tok)
    mod.AutoModelForCausalLM = mock.Mock()
    mod.AutoModelForCausalLM.from_pretrained = mock.Mock(return_value=fake_net)
    return mod, fake_tok, fake_net


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class InitConfigTests(unittest.TestCase):
    def _init(self, **kwargs):
        mod, fake_tok, fake_net = _install_fake_transformers()
        with mock.patch.dict(sys.modules, {"transformers": mod}):
            llm = LocalHFLLM("checkpoints/m", **kwargs)
        return llm, fake_tok, fake_net, mod

    def test_cpu_device_uses_float32_and_cpu_map(self):
        llm, _, fake_net, mod = self._init(device="cpu")
        call_kwargs = mod.AutoModelForCausalLM.from_pretrained.call_args[1]
        self.assertEqual(call_kwargs["torch_dtype"], torch.float32)
        self.assertEqual(call_kwargs["device_map"], {"": "cpu"})

    def test_cuda_device_uses_float16_and_gpu_map(self):
        llm, _, fake_net, mod = self._init(device="cuda")
        call_kwargs = mod.AutoModelForCausalLM.from_pretrained.call_args[1]
        self.assertEqual(call_kwargs["torch_dtype"], torch.float16)
        self.assertEqual(call_kwargs["device_map"], {"": 0})

    def test_explicit_dtype_overrides_default(self):
        llm, _, fake_net, mod = self._init(device="cuda", dtype="float32")
        call_kwargs = mod.AutoModelForCausalLM.from_pretrained.call_args[1]
        self.assertEqual(call_kwargs["torch_dtype"], torch.float32)

    def test_samples_clamped_to_at_least_one(self):
        llm, _, _, _ = self._init(samples=0)
        self.assertEqual(llm.samples, 1)
        llm2, _, _, _ = self._init(samples=-5)
        self.assertEqual(llm2.samples, 1)

    def test_numeric_params_coerced(self):
        llm, _, _, _ = self._init(temperature="0.5", repetition_penalty="1.2",
                                  no_repeat_ngram_size="7")
        self.assertEqual(llm.temperature, 0.5)
        self.assertEqual(llm.repetition_penalty, 1.2)
        self.assertEqual(llm.no_repeat_ngram_size, 7)

    def test_generation_config_scrubbed_to_greedy(self):
        llm, _, fake_net, _ = self._init()
        self.assertFalse(fake_net.generation_config.do_sample)
        self.assertIsNone(fake_net.generation_config.temperature)
        self.assertIsNone(fake_net.generation_config.top_p)
        self.assertIsNone(fake_net.generation_config.top_k)

    def test_net_put_in_eval_mode(self):
        llm, _, fake_net, _ = self._init()
        self.assertTrue(fake_net.eval_called)

    def test_eos_and_pad_ids_assembled(self):
        llm, _, fake_net, _ = self._init()
        # EOS marker maps to 2 via convert_tokens_to_ids; eos_token_id is 2;
        # pad falls back to the last eos id (2) since pad_token_id is None.
        self.assertEqual(llm.eos_ids, [2, 2])
        self.assertEqual(llm.pad_id, 2)

    def test_model_name_and_lock_stored(self):
        llm, _, _, _ = self._init()
        self.assertEqual(llm.model, "checkpoints/m")
        self.assertIsInstance(llm._infer_lock, type(threading.Lock()))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class GenerateTests(unittest.TestCase):
    def _llm(self, **kwargs):
        mod, fake_tok, fake_net = _install_fake_transformers()
        with mock.patch.dict(sys.modules, {"transformers": mod}):
            llm = LocalHFLLM("checkpoints/m", **kwargs)
        return llm, fake_tok, fake_net

    def _encoded(self):
        # A dict-shaped encoding whose input_ids has shape [1, 3].
        class Encoded:
            input_ids = torch.tensor([[10, 11, 12]])
        return {"input_ids": torch.tensor([[10, 11, 12]])}

    def test_generate_sampling_off_includes_temperature_when_sampling(self):
        llm, _, fake_net = self._llm()
        captured = {}
        fake_net.generate = lambda **kw: captured.update(kw) or torch.tensor([[1, 2, 3, 4, 5]])
        llm._generate(self._encoded(), sampling=True, anti_repeat=True)
        self.assertTrue(captured["do_sample"])
        self.assertIn("temperature", captured)
        self.assertIn("top_p", captured)

    def test_generate_greedy_omits_sampling_kwargs(self):
        llm, _, fake_net = self._llm()
        captured = {}
        fake_net.generate = lambda **kw: captured.update(kw) or torch.tensor([[1, 2, 3, 4, 5]])
        llm._generate(self._encoded(), sampling=False)
        self.assertFalse(captured["do_sample"])
        self.assertNotIn("temperature", captured)

    def test_generate_anti_repeat_disabled_relaxes_penalties(self):
        llm, _, fake_net = self._llm()
        captured = {}
        fake_net.generate = lambda **kw: captured.update(kw) or torch.tensor([[1, 2, 3, 4, 5]])
        llm._generate(self._encoded(), sampling=False, anti_repeat=False)
        self.assertEqual(captured["repetition_penalty"], 1.0)
        self.assertEqual(captured["no_repeat_ngram_size"], 0)

    def test_generate_slices_and_decodes_new_tokens(self):
        llm, _, fake_net = self._llm()
        # 3 input tokens; generate returns 5 -> new_tokens = [4, 5].
        out = llm._generate(self._encoded(), sampling=False)
        self.assertEqual(out, "decoded")


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class ChatUsageTests(unittest.TestCase):
    """chat() reports real token counts so the zero-token claim is honest."""

    def _llm(self, **kwargs):
        mod, fake_tok, fake_net = _install_fake_transformers()
        with mock.patch.dict(sys.modules, {"transformers": mod}):
            llm = LocalHFLLM("checkpoints/m", **kwargs)
        return llm, fake_tok, fake_net

    def test_chat_populates_usage_with_real_token_counts(self):
        llm, fake_tok, fake_net = self._llm()
        # generate returns a [1, 5] tensor; the model output is parsed from the
        # decoded string, whose token count is measured by re-encoding.
        fake_net.generate = lambda **kw: torch.tensor([[1, 2, 3, 4, 5]])
        resp = llm.chat([{"role": "user", "content": "hi"}])
        usage = resp.usage
        # prompt is encoded to [1, 3] (3 tokens); completion re-encoded to 3.
        self.assertEqual(usage["prompt_tokens"], 3)
        self.assertEqual(usage["completion_tokens"], 3)
        self.assertEqual(usage["total_tokens"], 6)

    def test_usage_counts_prompt_and_completion_separately(self):
        llm, _, fake_net = self._llm()
        fake_net.generate = lambda **kw: torch.tensor([[1, 2, 3, 4, 5]])
        # _usage takes (prompt_ids, content); a [1, 4] prompt + "a" content.
        class _Ids:
            shape = (1, 4)
        usage = llm._usage(_Ids(), "a")
        self.assertEqual(usage["prompt_tokens"], 4)
        self.assertGreater(usage["completion_tokens"], 0)
        self.assertEqual(usage["total_tokens"], 4 + usage["completion_tokens"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
