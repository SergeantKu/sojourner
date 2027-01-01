"""Local Hugging Face backend for the Sojourner agent.

Loads a merged Sojourner checkpoint (fp16, single CUDA GPU), renders prompts
with the DeepSeek native tool format and parses native tool calls back into
ToolCall objects. Intended for local use on a small GPU:

    python -m sojourner.cli run "create hello.py and run it" \
        --local-model checkpoints/sojourner-lora-merged --mode auto --workspace ./playground
"""

from __future__ import annotations

from .llm import ChatModel, LLMResponse
from .native_format import EOS, parse_assistant_text, render_transcript


class LocalHFLLM(ChatModel):
    def __init__(self, model_path: str, max_new_tokens: int = 256, dtype: str = "float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = str(model_path)  # string name used for trace metadata
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.net = AutoModelForCausalLM.from_pretrained(
            self.model, torch_dtype=getattr(torch, dtype), device_map={"": 0})
        self.net.eval()
        # Greedy decoding only: drop sampling params so generate() does not warn on every call.
        generation = self.net.generation_config
        generation.do_sample = False
        for field in ("temperature", "top_p", "top_k"):
            if hasattr(generation, field):
                setattr(generation, field, None)
        self.eos_ids = [self.tokenizer.convert_tokens_to_ids(EOS), self.tokenizer.eos_token_id]
        self.pad_id = self.tokenizer.pad_token_id or self.eos_ids[-1]

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> LLMResponse:
        prompt = render_transcript(messages, add_generation_prompt=True)
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.net.device)
        with self.torch.no_grad():
            generated = self.net.generate(
                **encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                eos_token_id=self.eos_ids, pad_token_id=self.pad_id)
        new_tokens = generated[0][encoded["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        content, calls = parse_assistant_text(text)
        return LLMResponse(content=content, tool_calls=calls)
