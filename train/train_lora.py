"""Sojourner LoRA / QLoRA SFT on an open-weight DeepSeek checkpoint.

The base model must be distributed under a license that allows fine-tuning
and distillation (for example deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,
MIT licensed). Training data comes from ``sojourner.trace export``: JSONL
records of ``{"messages": [...]}`` captured from your own agent runs.

Example (single 6–16 GB GPU):
    python train/train_lora.py \
        --base deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
        --data data/sft.jsonl \
        --output checkpoints/sojourner-lora \
        --epochs 6 --val-ratio 0.15 --assistant-only --merge
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA/QLoRA SFT for Sojourner")
    p.add_argument("--base", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                   help="HF id or local path of an open-weight DeepSeek checkpoint")
    p.add_argument("--data", default="data/sft.jsonl", help="SFT jsonl with {'messages': [...]} records")
    p.add_argument("--output", default="checkpoints/sojourner-lora", help="adapter output directory")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-ratio", type=float, default=0.0,
                   help="held-out validation fraction (e.g. 0.15); eval loss is reported each epoch")
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help="stop when eval_loss has not improved for N consecutive epochs (0 = off)")
    p.add_argument("--max-samples", type=int, default=0, help="0 = use all")
    p.add_argument("--max-steps", type=int, default=-1, help="optimizer steps cap; -1 = use --epochs")
    p.add_argument("--qlora", action="store_true", help="load the base in 4-bit NF4 (needs bitsandbytes + CUDA)")
    p.add_argument("--merge", action="store_true", help="also save merged weights as <output>-merged")
    p.add_argument("--assistant-only", action="store_true",
                   help="compute loss on assistant turns only (labels=-100 elsewhere); requires the DeepSeek native format")
    return p.parse_args(argv)


TOOL_MARKER = "tool\u2581calls\u2581begin"


def _render_deepseek(messages: list[dict]) -> str:
    """DeepSeek-R1 native tool format, shared with sojourner/local_hf.py."""
    from sojourner.native_format import render_transcript

    return render_transcript(messages)


def render_text(tokenizer, messages: list[dict]) -> str:
    """Use DeepSeek native tool tokens when applicable, else the template, else plain text."""
    template = getattr(tokenizer, "chat_template", None) or ""
    if TOOL_MARKER in template:
        return _render_deepseek(messages)
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if isinstance(text, str) and text.strip():
            return text
    except Exception:
        pass
    parts: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            parts.append("### System\n" + (m.get("content") or ""))
        elif role == "user":
            parts.append("### User\n" + (m.get("content") or ""))
        elif role == "assistant":
            block = ["### Assistant"]
            if m.get("content"):
                block.append(m["content"])
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                block.append(f"[tool_call:{fn.get('name')}] {fn.get('arguments')}")
            parts.append("\n".join(block))
        elif role == "tool":
            parts.append(f"### Tool result ({m.get('name', 'tool')})\n{m.get('content') or ''}")
    return "\n\n".join(parts) + "\n"


def split_indices(count: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic train/val index split; empty val list when val_ratio <= 0."""
    if val_ratio <= 0 or count < 2:
        return list(range(count)), []
    order = list(range(count))
    random.Random(seed).shuffle(order)
    val_count = min(count - 1, max(1, int(round(count * val_ratio))))
    val = set(order[:val_count])
    train = [i for i in range(count) if i not in val]
    return train, sorted(val)


def encode_example(tokenizer, messages: list[dict], max_len: int,
                   assistant_only: bool = False) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels). With assistant_only, non-assistant tokens get label -100."""
    template = getattr(tokenizer, "chat_template", None) or ""
    if assistant_only and TOOL_MARKER in template:
        from sojourner.native_format import render_segments

        ids: list[int] = []
        labels: list[int] = []
        for segment, trainable in render_segments(messages):
            segment_ids = tokenizer(segment, add_special_tokens=False)["input_ids"]
            ids.extend(segment_ids)
            labels.extend(segment_ids if trainable else [-100] * len(segment_ids))
        return ids[:max_len], labels[:max_len]
    text = render_text(tokenizer, messages)
    ids = tokenizer(text, truncation=True, max_length=max_len, padding=False)["input_ids"]
    return list(ids), list(ids)


def collate_batch(features: list[dict], pad_token_id: int, torch) -> dict:
    """Right-pad a variable-length batch into ``{input_ids, labels, attention_mask}``.

    Every sequence is padded to the batch's widest length with ``pad_token_id``;
    labels are padded with ``-100`` (so padded positions contribute no loss) and
    the attention mask marks real tokens ``1`` / padding ``0``. Extracted from
    ``main()`` so the padding contract is unit-testable without a running
    ``Trainer`` — ``torch`` is passed in so the tensor construction works with a
    stub in offline tests.
    """
    widest = max(len(f["input_ids"]) for f in features)
    input_ids, labels, attention = [], [], []
    for f in features:
        pad = widest - len(f["input_ids"])
        input_ids.append(f["input_ids"] + [pad_token_id] * pad)
        labels.append(f["labels"] + [-100] * pad)
        attention.append([1] * len(f["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


class BestAdapterSaver:
    """Save the adapter whenever eval_loss improves (no checkpoint rotation/deletion).

    Extracted from ``main()`` so the early-stopping decision logic is unit-testable
    without a running ``Trainer``: call :meth:`on_evaluate` directly with stub
    ``state``/``control`` objects. ``patience`` stale evals in a row (with a worse
    or equal loss) trigger ``control.should_training_stop = True``.
    """

    def __init__(self, model, tokenizer, target_dir, patience: int = 0):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.target_dir = Path(target_dir)
        self.best_loss: float | None = None
        self.best_epoch: float | None = None
        self.patience = patience
        self.stale_evals = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        loss = (metrics or {}).get("eval_loss")
        if loss is None:
            return
        if self.best_loss is None or loss < self.best_loss:
            self.best_loss = float(loss)
            self.best_epoch = float(state.epoch) if state.epoch is not None else None
            self.stale_evals = 0
            self.target_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(self.target_dir))
            self.tokenizer.save_pretrained(str(self.target_dir))
            print(f"new best eval_loss {loss:.4f} at epoch {state.epoch} -> {self.target_dir}")
        elif self.patience > 0:
            self.stale_evals += 1
            if self.stale_evals >= self.patience:
                print(f"early stopping: eval_loss did not improve for {self.stale_evals} "
                      f"epoch(s); best was {self.best_loss:.4f} at epoch {self.best_epoch}")
                control.should_training_stop = True


def main() -> int:
    args = parse_args()
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                                  TrainerCallback, TrainingArguments)
    except ImportError as exc:
        print("Missing training dependency:", exc)
        print("Install on a CUDA machine:  pip install -r requirements.txt")
        return 1

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.is_file():
        print(f"Dataset not found: {data_path}\nCollect traces first (see README) and export them.")
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=str(data_path), split="train")
    if args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    train_idx, val_idx = split_indices(len(dataset), args.val_ratio, args.seed)
    raw_eval = dataset.select(val_idx) if val_idx else None
    dataset = dataset.select(train_idx)

    native_format = TOOL_MARKER in (getattr(tokenizer, "chat_template", None) or "")
    if args.assistant_only and not native_format:
        print("WARNING: --assistant-only needs the DeepSeek native format; falling back to full-sequence loss.")
    masking = args.assistant_only and native_format
    if masking:
        print("assistant-only loss enabled: prompt and tool-result tokens get label -100")

    def tokenize(example: dict) -> dict:
        if example.get("text"):
            encoded = tokenizer(example["text"], truncation=True, max_length=args.max_len, padding=False)
            ids, labels = list(encoded["input_ids"]), list(encoded["input_ids"])
        else:
            ids, labels = encode_example(tokenizer, example.get("messages") or [],
                                         args.max_len, assistant_only=masking)
        return {"input_ids": ids, "labels": labels}

    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
    eval_dataset = None
    if raw_eval is not None:
        eval_dataset = raw_eval.map(tokenize, remove_columns=raw_eval.column_names)
    print(f"loaded {len(dataset)} train / {len(eval_dataset) if eval_dataset else 0} val example(s) from {data_path}")

    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        print("WARNING: CUDA not available; training a 1.5B+ model on CPU is not practical.")
    bf16_ok = False
    if use_cuda:
        major, _ = torch.cuda.get_device_capability(0)
        # Pascal (sm_61) reports bf16 as "supported" on some builds but runs it very slowly.
        bf16_ok = major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16

    model_kwargs: dict = {"trust_remote_code": True}
    if args.qlora:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    else:
        model_kwargs["torch_dtype"] = dtype
    if use_cuda:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.base, **model_kwargs)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / max(total, 1):.2f}%)")

    def collate(features: list[dict]) -> dict:
        return collate_batch(features, tokenizer.pad_token_id, torch)

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,  # eval batch 8 x long sequences OOMs on 6 GB cards
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1,
        # No intermediate checkpoints: rotation deletes old checkpoint folders, which we avoid.
        save_strategy="no",
        bf16=bf16_ok,
        fp16=use_cuda and not bf16_ok,
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    best_dir = output / "best"
    saver = None
    if eval_dataset is not None:
        saver = BestAdapterSaver(model, tokenizer, best_dir, patience=args.early_stop_patience)

    started = time.time()
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset,
                      eval_dataset=eval_dataset, data_collator=collate,
                      callbacks=[saver] if saver else None)
    trainer.train()
    runtime = time.time() - started

    train_losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    best_adapter = str(best_dir) if saver and saver.best_loss is not None else str(output)
    merged_dir = output.with_name(output.name + "-merged")
    summary = {
        "base": args.base,
        "epochs": args.epochs,
        "steps": trainer.state.global_step,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "assistant_only": bool(masking),
        "val_ratio": args.val_ratio,
        "early_stop_patience": args.early_stop_patience,
        "train_examples": len(dataset),
        "val_examples": len(eval_dataset) if eval_dataset else 0,
        "train_loss": round(sum(train_losses) / len(train_losses), 4) if train_losses else None,
        "best_eval_loss": round(saver.best_loss, 4) if saver and saver.best_loss is not None else None,
        "best_epoch": saver.best_epoch if saver else None,
        "runtime_seconds": round(runtime, 1),
        "last_adapter": str(output),
        "best_adapter": best_adapter,
        "merged_model": str(merged_dir) if args.merge else None,
    }

    # Last-epoch adapter is always kept at the output root.
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    print(f"last adapter saved to {output}")
    summary_path = output / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"training summary: {summary_path}")

    if args.merge:
        # Merge the best adapter when a validation set exists, otherwise the last-epoch adapter.
        merged_dir.mkdir(parents=True, exist_ok=True)
        source = Path(best_adapter)
        del trainer, model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        merge_kwargs: dict = {"trust_remote_code": True, "torch_dtype": dtype,
                              "low_cpu_mem_usage": True}
        if use_cuda:
            # Explicit single-GPU map: "auto" offloaded layers to CPU while the trainer was still cached.
            merge_kwargs["device_map"] = {"": 0}
        base = AutoModelForCausalLM.from_pretrained(args.base, **merge_kwargs)
        from peft import PeftModel
        merged = PeftModel.from_pretrained(base, str(source)).merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        del merged, base
        if use_cuda:
            torch.cuda.empty_cache()
        print(f"merged model saved to {merged_dir} (adapter source: {source})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
