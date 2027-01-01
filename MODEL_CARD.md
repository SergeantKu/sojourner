# Model Card: Sojourner-1.5B (LoRA adapter on DeepSeek-R1-Distill-Qwen-1.5B)

## Summary

Sojourner-1.5B is a small experimental LoRA adapter that teaches a DeepSeek open-weight model to
speak the **Sojourner tool-call protocol**: it emits DeepSeek-native tool calls (`write_file`,
`run_shell`, `finish`, ...) that the Sojourner agent runtime can parse and execute locally.

- Base model: [`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
  (DeepSeek-R1 release, MIT license; base architecture Qwen2.5, Apache-2.0)
- Adapter: LoRA, r=16, alpha=32, dropout=0.05, on q/k/v/o/gate/up/down projections
- Trainable parameters: 18,464,768 / 1,795,552,768 (1.03%)
- Precision: fp16 (trained on an NVIDIA GTX 1060 6GB, Pascal sm_61)
- Runtime: 102 optimizer steps, 1578.8 s (~26.3 min), 6 epochs on 40 examples (34 train / 6 validation),
  early stopping fired at epoch 6 (`--early-stop-patience 2`)
- Loss: assistant-only (prompt and tool-result tokens masked with -100)
- Train loss: 0.4625 average; validation loss by epoch: 0.757 → 0.496 → 0.459 → 0.458 → 0.466 → 0.468
- Checkpoint selection: the merged model is built from the best adapter (epoch 4, eval_loss 0.4577);
  the last-epoch adapter is kept at `checkpoints/sojourner-lora/` and the best one at `best/`

Artifacts (not stored in the git repo; publish separately, e.g. on Hugging Face Hub):

| Artifact | Size | Notes |
| --- | --- | --- |
| `checkpoints/sojourner-lora/` | ~163 MB | last-epoch adapter (root, ~82 MB) + best adapter (`best/`, ~82 MB) + `training_summary.json` |
| `checkpoints/sojourner-lora-merged/` | ~3.4 GB | best adapter merged into the base model (fp16) |

## Training data

`data/sft.jsonl` — 40 conversations hand-written for this project
(generator: `data/make_seed_sft.py`), rendered with the DeepSeek native tool format
(`sojourner/native_format.py`). No external, leaked, or proprietary source code or model outputs
are used. Token lengths after rendering: 192–964. Split with seed 42: 34 train / 6 validation.

The adapter was trained with `--assistant-only` (prompt and tool-result tokens get label -100;
trainable token share 14–48%, median 42%), `--val-ratio 0.15` and `--early-stop-patience 2`.
Training command: `--epochs 6 --lr 1.5e-4 --lora-r 16 --lora-alpha 32 --max-len 992
--batch-size 1 --grad-accum 2 --val-ratio 0.15 --assistant-only --early-stop-patience 2 --merge`.

The DeepSeek-R1 chat template ships with a quirk: it only renders `tool_calls` when the assistant
message has `content=None`, and it interleaves tool outputs between calls of the same turn. Sojourner
therefore uses its own deterministic transcript format, shared by training and local inference:

```
prompt  : <|begin_of_sentence|>{system}<|User|>{task}<|Assistant|>
call    : <|tool_calls_begin|><|tool_call_begin|>function<|tool_sep|>{name}
          ```json
          {arguments}
          ```<|tool_call_end|><|tool_calls_end|><|end_of_sentence|>
results : <|tool_outputs_begin|><|tool_output_begin|>{result}<|tool_output_end|><|tool_outputs_end|><|end_of_sentence|>
```

## Intended use

- Local experimentation, education and research on small-GPU tool-calling agents.
- Demonstrating an end-to-end open pipeline: agent traces → SFT export → LoRA training → local inference.

## Out-of-scope and limitations

- **Not a general-purpose coding model.** 40 training examples only make the model memorize the
  tool-call protocol and a set of templated tasks; content quality is low and generalization is weak.
  The validation split has just 6 examples and validation loss rises slightly after epoch 4.
  On the first 4 seed tasks (artifact/command checks) it passes 0/4 (4/4 loops complete); on
  `mathops` it creates both files but the generated unittest class does not subclass `TestCase`.
- Long prompts can still trigger repetitive degenerate tool-call arguments; cap generation and
  review outputs.
- Tool-call arguments degrade on unseen tasks; always review file writes and shell commands.
- Serving through OpenAI-compatible servers (vLLM, llama.cpp) requires a chat template and tool-call
  parser that match the native format above; only the built-in `--local-model` backend has been tested.
- Not affiliated with or endorsed by Anthropic or DeepSeek.

## How to use

```bash
python -m sojourner.cli run "Create hello.py that prints 'hi' and run it." \
  --local-model checkpoints/sojourner-lora-merged --mode auto --workspace ./playground
```

Merge the adapter yourself:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", torch_dtype="float16")
model = PeftModel.from_pretrained(base, "checkpoints/sojourner-lora").merge_and_unload()
model.save_pretrained("checkpoints/sojourner-lora-merged")
```

## License and attribution

- Adapter weights and training data: MIT (see `LICENSE`).
- Base model: MIT (DeepSeek-R1); keep the DeepSeek copyright and license notice when redistributing.
  Base architecture Qwen2.5 is Apache-2.0.
- When publishing on the Hub, include the base model license and state the modifications (LoRA fine-tune).
