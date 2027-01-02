"""Local Hugging Face backend for the Sojourner agent.

Loads a merged Sojourner checkpoint (fp16, single CUDA GPU), renders prompts
with the DeepSeek native tool format and parses native tool calls back into
ToolCall objects. Intended for local use on a small GPU:

    python -m sojourner.cli run "create hello.py and run it" \
        --local-model checkpoints/sojourner-lora-merged --mode auto --workspace ./playground

Greedy decoding is the default. With ``samples > 1`` the backend samples up to N
candidates (temperature/top_p) and keeps the first candidate that parses into at
least one tool call, or the longest non-empty reply if none does. This rescues
runs where one greedy sample falls into a degenerate loop.
"""

from __future__ import annotations

import threading

from .llm import ChatModel, LLMResponse
from .native_format import EOS, parse_assistant_output, render_transcript


def score_response(response: LLMResponse) -> tuple[int, int]:
    """Rank candidates: a valid tool call beats any plain reply; then longer content wins."""
    if response.tool_calls:
        return (1000 + min(len(response.content), 500), len(response.content))
    return (len(response.content.strip()), 0)


def pick_best(responses: list[LLMResponse]) -> LLMResponse:
    if not responses:
        return LLMResponse()
    return max(responses, key=score_response)


class LocalHFLLM(ChatModel):
    def __init__(self, model_path: str, max_new_tokens: int = 512, dtype: str | None = None,
                 samples: int = 1, temperature: float = 0.7, seed: int | None = 42,
                 device: str = "cuda", repetition_penalty: float = 1.15,
                 no_repeat_ngram_size: int = 6):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        # Serialize model.generate() calls: PyTorch inference is not thread-safe
        # on a single small GPU (two concurrent requests contend for VRAM and
        # OOM/crash the process). serve.py uses ThreadingHTTPServer, so this lock
        # is the single choke point that keeps concurrent chat requests safe.
        self._infer_lock = threading.Lock()
        self.model = str(model_path)  # string name used for trace metadata
        self.max_new_tokens = max_new_tokens
        self.samples = max(1, int(samples))
        self.temperature = float(temperature)
        self.seed = seed
        self.device = device
        self.repetition_penalty = float(repetition_penalty)
        self.no_repeat_ngram_size = int(no_repeat_ngram_size)
        if device == "cpu":
            torch_dtype = torch.float32 if dtype is None else getattr(torch, dtype)
            device_map = {"": "cpu"}
        else:
            torch_dtype = torch.float16 if dtype is None else getattr(torch, dtype)
            device_map = {"": 0}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.net = AutoModelForCausalLM.from_pretrained(
            self.model, torch_dtype=torch_dtype, device_map=device_map)
        self.net.eval()
        # Greedy by default: clear sampling params so generate() does not warn on every call.
        generation = self.net.generation_config
        generation.do_sample = False
        for field in ("temperature", "top_p", "top_k"):
            if hasattr(generation, field):
                setattr(generation, field, None)
        self.eos_ids = [self.tokenizer.convert_tokens_to_ids(EOS), self.tokenizer.eos_token_id]
        self.pad_id = self.tokenizer.pad_token_id or self.eos_ids[-1]

    def _generate(self, encoded: dict, sampling: bool,
                  anti_repeat: bool = True) -> str:
        kwargs: dict = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": sampling,
            "eos_token_id": self.eos_ids,
            "pad_token_id": self.pad_id,
            # small fine-tuned models loop without these; keeps "复读机" chat
            # repetition in check. Disabled for tool-call generation: the
            # native format must repeat the same <｜tool▁…｜> markers across
            # steps, and both knobs mangle that structured output.
            "repetition_penalty": self.repetition_penalty if anti_repeat else 1.0,
            "no_repeat_ngram_size": self.no_repeat_ngram_size if anti_repeat else 0,
        }
        if sampling:
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = 0.95
        with self.torch.no_grad():
            generated = self.net.generate(**encoded, **kwargs)
        new_tokens = generated[0][encoded["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=False)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> LLMResponse:
        prompt = render_transcript(messages, add_generation_prompt=True)
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.net.device)
        # structured generation repeats template markers every step — never
        # anti-repeat it; the tuning is for plain chat only
        anti_repeat = tools is None
        # Hold the inference lock across every generate() call: encoding is cheap
        # and thread-safe, but running the model is not, so the whole
        # tokenize->generate->decode sequence is serialized per request.
        with self._infer_lock:
            if self.samples <= 1:
                reasoning, content, calls = parse_assistant_output(
                    self._generate(encoded, sampling=False, anti_repeat=anti_repeat))
                return LLMResponse(content=content, tool_calls=calls, reasoning=reasoning)

            responses: list[LLMResponse] = []
            for attempt in range(self.samples):
                if self.seed is not None:
                    self.torch.manual_seed(self.seed + attempt)
                reasoning, content, calls = parse_assistant_output(
                    self._generate(encoded, sampling=True, anti_repeat=anti_repeat))
                response = LLMResponse(content=content, tool_calls=calls, reasoning=reasoning)
                responses.append(response)
                if calls:  # first candidate with a valid tool call is good enough
                    break
            return pick_best(responses)
