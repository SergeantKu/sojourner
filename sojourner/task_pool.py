"""Persistent, deduplicated task pool shared by SFT / self-play / RL.

The evolution engine and the self-play loop both generate tasks on the fly with
``sojourner.evolution.generate_specs``. Without a stable store, every run draws a
fresh random sample and the task distribution drifts, making it impossible to
compare cycles or feed a consistent curriculum to the RL loop.

This module turns the transient generators into a growing, auditable pool:

* ``grow`` appends freshly synthesised tasks, deduplicating on the task text so
  the pool only grows (never re-rolls the same exercise).
* The pool file is a JSONL of ``{"id","task","checks","builder","difficulty"}``
  records — the exact shape ``train/self_play.py`` and ``train/eval_agent.py``
  already consume, so it plugs straight into both.
* ``stats`` reports the difficulty distribution and per-builder counts, which
  the curriculum and the GRPO reward weighting can read.

The pool is intentionally independent of any model: it holds *tasks + checks*,
not rollouts, so the same exercises can be replayed against any checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .evolution import generate_specs


def task_key(task: dict) -> str:
    """Stable identity of a task: a hash of its instruction text.

    Hashing the instruction (not the id) means the same exercise re-parameterised
    with a different id is recognised as a duplicate. Checks are intentionally
    excluded so a task whose oracle/checks changed is treated as a new entry.
    """
    return hashlib.sha256(str(task.get("task", "")).encode("utf-8")).hexdigest()


def read_pool(path: str | Path) -> list[dict]:
    """Read all pool records; missing/empty file yields an empty list."""
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip a corrupt line rather than losing the whole pool
    return records


def grow(path: str | Path, seed: int, count: int,
         difficulty_weights: dict | None = None,
         tag_prefix: str = "pool") -> dict:
    """Synthesise ``count`` tasks and append the non-duplicate ones to the pool.

    Returns a summary ``{"generated", "added", "duplicates", "total"}``. The pool
    only grows: existing tasks are never overwritten or removed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    specs = generate_specs(seed, count, tag_prefix=f"{tag_prefix}{seed}_",
                           difficulty_weights=difficulty_weights)
    existing = {task_key(t) for t in read_pool(path)}
    added = 0
    duplicates = 0
    with path.open("a", encoding="utf-8") as sink:
        for spec in specs:
            record = {"id": spec.id, "task": spec.task, "checks": spec.checks,
                      "builder": spec.builder, "difficulty": spec.difficulty}
            if task_key(record) in existing:
                duplicates += 1
                continue
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            existing.add(task_key(record))
            added += 1
    return {"generated": len(specs), "added": added, "duplicates": duplicates,
            "total": len(existing)}


def stats(path: str | Path) -> dict:
    """Difficulty distribution and per-builder counts over the current pool."""
    records = read_pool(path)
    by_difficulty: dict[str, int] = {}
    by_builder: dict[str, int] = {}
    for record in records:
        d = record.get("difficulty") or "unknown"
        b = record.get("builder") or "unknown"
        by_difficulty[d] = by_difficulty.get(d, 0) + 1
        by_builder[b] = by_builder.get(b, 0) + 1
    return {"total": len(records), "by_difficulty": by_difficulty,
            "by_builder": by_builder}


__all__ = ["task_key", "read_pool", "grow", "stats"]
