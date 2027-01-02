"""Verified self-play data generation for Sojourner.

Runs the local model on small checkable tasks, verifies each rollout with
artifact/command checks, and appends only the passing transcripts to a JSONL
file that can be merged into the SFT set. No external API or platform tokens.

Tasks come from one of two sources:

* a JSONL file (``--tasks``, default ``data/selfplay_tasks.jsonl``) of
  ``{"id", "task", "checks"}`` records, or
* the evolution engine's deterministic task synthesizer (``--synthesize``),
  which reuses the same 9 generator families (with easy/medium/hard rungs)
  that feed ``sojourner evolve``. This turns self-play from a small fixed
  pool into an unbounded, difficulty-graded curriculum.

Example:
    python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
        --attempts 2 --samples 2 --out data/auto_sft.jsonl
    # synthesize 8 parameterised tasks instead of reading the fixed file:
    python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
        --synthesize --count 8 --seed 123
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from sojourner.agent import Agent  # noqa: E402
from sojourner.checks import all_pass, run_checks  # noqa: E402
from sojourner.local_hf import LocalHFLLM  # noqa: E402
from sojourner.permissions import Policy  # noqa: E402


def load_tasks(args) -> list[dict]:
    """Return the list of ``{id, task, checks}`` records to roll out.

    ``--synthesize`` reuses ``sojourner.evolution.generate_specs`` so the
    self-play pool inherits the same 9 deterministic task families and their
    easy/medium/hard difficulty rungs, instead of a handful of hand-written
    tasks. With ``--grow-pool PATH`` the synthesised tasks are also persisted
    (deduplicated) into a growing pool file that SFT / self-play / RL can all
    re-read, so the task distribution stays stable across runs.
    """
    if getattr(args, "synthesize", False):
        from sojourner.evolution import generate_specs
        specs = generate_specs(args.seed, args.count,
                               difficulty_weights=args.difficulty_weights or None)
        records = [{"id": spec.id, "task": spec.task, "checks": spec.checks,
                    "difficulty": spec.difficulty, "builder": spec.builder}
                   for spec in specs]
        pool_path = getattr(args, "grow_pool", None)
        if pool_path:
            from sojourner.task_pool import grow
            summary = grow(pool_path, args.seed, args.count,
                           difficulty_weights=args.difficulty_weights or None,
                           tag_prefix="selfplay")
            print(f"[pool] {summary['added']} new / {summary['duplicates']} dup "
                  f"-> {pool_path} (total {summary['total']})")
        return records
    path = Path(args.tasks)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verified self-play data generation")
    parser.add_argument("--local-model", required=True, help="path to a merged local checkpoint")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "selfplay_tasks.jsonl"))
    parser.add_argument("--synthesize", action="store_true",
                        help="generate tasks with the evolution synthesizer instead of --tasks")
    parser.add_argument("--count", type=int, default=8, help="tasks to synthesize (with --synthesize)")
    parser.add_argument("--seed", type=int, default=100, help="synthesis seed (with --synthesize)")
    parser.add_argument("--difficulty-weights", default=None,
                        help="optional JSON dict of easy/medium/hard weights (with --synthesize)")
    parser.add_argument("--grow-pool", default=None,
                        help="optional path to a persistent task pool to grow (deduplicated) "
                             "when synthesising, shared across SFT/self-play/RL")
    parser.add_argument("--attempts", type=int, default=2, help="rollouts per task")
    parser.add_argument("--samples", type=int, default=2, help="best-of-N samples per model step")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--out", default=str(ROOT / "data" / "auto_sft.jsonl"))
    parser.add_argument("--workdir", default=str(ROOT / "selfplay_runs"))
    parser.add_argument("--append", action="store_true", help="append to --out instead of overwriting")
    args = parser.parse_args()

    # Decode the optional difficulty-weights JSON before load_tasks consumes it.
    if args.difficulty_weights:
        try:
            args.difficulty_weights = json.loads(args.difficulty_weights)
        except json.JSONDecodeError as exc:
            print(f"invalid --difficulty-weights JSON: {exc}", file=sys.stderr)
            return 2

    tasks = load_tasks(args)
    if not tasks:
        print("no tasks to run (empty --tasks file or zero synthesised tasks)", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_root = Path(args.workdir) / time.strftime("%Y%m%d-%H%M%S")

    llm = LocalHFLLM(args.local_model, max_new_tokens=args.max_new_tokens,
                     samples=args.samples, temperature=args.temperature)
    kept = 0
    rollouts = 0
    per_task: list[dict] = []
    with out_path.open("a" if args.append else "w", encoding="utf-8") as sink:
        for task in tasks:
            task_passed = 0
            for attempt in range(args.attempts):
                rollouts += 1
                llm.seed = args.seed + attempt * 97 + sum(1 for _ in per_task) * 13
                ws = run_root / task["id"] / f"attempt{attempt + 1}" / "ws"
                traces = run_root / task["id"] / f"attempt{attempt + 1}" / "traces"
                agent = Agent(llm, ws, policy=Policy(ws, "auto"), max_steps=args.max_steps, trace_dir=traces)
                try:
                    result = agent.run(task["task"])
                    completed, messages, steps = result.success, result.messages, result.steps
                except Exception as exc:
                    completed, messages, steps = False, [], 0
                    print(f"[error] {task['id']} attempt {attempt + 1}: {exc}")
                checks = run_checks(ws, task.get("checks") or [])
                checks_ok = sum(1 for ok, _ in checks if ok)
                ok = completed and all_pass(checks)
                if ok:
                    sink.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                    sink.flush()
                    kept += 1
                    task_passed += 1
                print(f"[{'PASS' if ok else 'FAIL'}] {task['id']} #{attempt + 1} "
                      f"(steps={steps}, completed={completed}, checks={checks_ok}/{len(checks)})")
            per_task.append({"id": task["id"], "passed": task_passed, "attempts": args.attempts,
                             "difficulty": task.get("difficulty"), "builder": task.get("builder")})

    summary = {"model": args.local_model, "rollouts": rollouts, "kept": kept,
               "pass_rate": round(kept / rollouts, 3) if rollouts else 0.0,
               "out": str(out_path), "tasks": per_task,
               "synthesized": bool(getattr(args, "synthesize", False))}
    (run_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nkept {kept}/{rollouts} verified trajectories ({100 * kept / max(rollouts, 1):.0f}%) -> {out_path}")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
