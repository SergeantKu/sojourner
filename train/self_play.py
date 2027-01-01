"""Verified self-play data generation for Sojourner.

Runs the local model on small checkable tasks, verifies each rollout with
artifact/command checks, and appends only the passing transcripts to a JSONL
file that can be merged into the SFT set. No external API or platform tokens.

Example:
    python train/self_play.py --local-model checkpoints/sojourner-lora-merged \
        --attempts 2 --samples 2 --out data/auto_sft.jsonl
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
from sojourner.local_hf import LocalHFLLM  # noqa: E402
from sojourner.permissions import Policy  # noqa: E402
from eval_agent import run_checks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verified self-play data generation")
    parser.add_argument("--local-model", required=True, help="path to a merged local checkpoint")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "selfplay_tasks.jsonl"))
    parser.add_argument("--attempts", type=int, default=2, help="rollouts per task")
    parser.add_argument("--samples", type=int, default=2, help="best-of-N samples per model step")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=100, help="base sampling seed per task")
    parser.add_argument("--out", default=str(ROOT / "data" / "auto_sft.jsonl"))
    parser.add_argument("--workdir", default=str(ROOT / "selfplay_runs"))
    parser.add_argument("--append", action="store_true", help="append to --out instead of overwriting")
    args = parser.parse_args()

    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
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
                ok = completed and bool(checks) and checks_ok == len(checks)
                if ok:
                    sink.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                    sink.flush()
                    kept += 1
                    task_passed += 1
                print(f"[{'PASS' if ok else 'FAIL'}] {task['id']} #{attempt + 1} "
                      f"(steps={steps}, completed={completed}, checks={checks_ok}/{len(checks)})")
            per_task.append({"id": task["id"], "passed": task_passed, "attempts": args.attempts})

    summary = {"model": args.local_model, "rollouts": rollouts, "kept": kept,
               "pass_rate": round(kept / rollouts, 3) if rollouts else 0.0,
               "out": str(out_path), "tasks": per_task}
    (run_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nkept {kept}/{rollouts} verified trajectories ({100 * kept / max(rollouts, 1):.0f}%) -> {out_path}")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
