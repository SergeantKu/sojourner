"""Evaluate a Sojourner endpoint on the seed tasks.

Each task runs in a fresh workspace directory. Success means the agent loop
ended through the finish tool; inspect the per-task traces for quality.

Example:
    python train/eval_agent.py --base-url http://localhost:8000/v1 \
        --model sojourner-merged --tasks data/seed_tasks.jsonl --limit 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sojourner.agent import Agent
from sojourner.checks import all_pass, run_checks  # re-exported for backwards compatibility
from sojourner.llm import OpenAICompatLLM
from sojourner.permissions import Policy


def load_tasks(args) -> list[dict]:
    """Return the ``{id, task, checks, ...}`` records to evaluate.

    ``--pool`` reuses the persistent task pool (``sojourner.task_pool.read_pool``)
    so evaluation, self-play and SFT all score the same stable task distribution;
    otherwise the records are read from ``--tasks`` verbatim. Both shapes already
    agree on the ``id/task/checks`` keys the agent consumes.
    """
    if getattr(args, "pool", None):
        from sojourner.task_pool import read_pool
        tasks = read_pool(args.pool)
    else:
        path = Path(args.tasks)
        tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if getattr(args, "limit", 0) > 0:
        tasks = tasks[: args.limit]
    return tasks


def summarize_results(tasks: list[dict], results: list[dict]) -> dict:
    """Aggregate per-task results into difficulty / builder breakdowns.

    ``results`` is the list of per-task dicts built by ``main`` (each has an
    ``ok`` flag). Tasks lacking a ``difficulty`` or ``builder`` field are folded
    into an ``unknown`` bucket so the summary is always well-defined.
    """
    by_difficulty: dict[str, dict] = {}
    by_builder: dict[str, dict] = {}
    for task, result in zip(tasks, results):
        d = task.get("difficulty") or "unknown"
        b = task.get("builder") or "unknown"
        for bucket, key in ((by_difficulty, d), (by_builder, b)):
            cell = bucket.setdefault(key, {"total": 0, "passed": 0})
            cell["total"] += 1
            cell["passed"] += int(result.get("ok", False))
    for bucket in (by_difficulty, by_builder):
        for cell in bucket.values():
            cell["pass_rate"] = round(cell["passed"] / cell["total"], 4) if cell["total"] else 0.0
    return {"by_difficulty": by_difficulty, "by_builder": by_builder}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run seed tasks through the Sojourner agent")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "seed_tasks.jsonl"))
    parser.add_argument("--pool", default=None,
                        help="read tasks from a persistent task pool JSONL instead of --tasks")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="sojourner-merged")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--local-model", default=None,
                        help="path to a merged local Sojourner checkpoint (fp16, CUDA) instead of an HTTP endpoint")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="generation cap for --local-model")
    parser.add_argument("--samples", type=int, default=1,
                        help="best-of-N sampled candidates per step for --local-model (1 = greedy)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="sampling temperature used when --samples > 1")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="device for --local-model")
    parser.add_argument("--workdir", default=str(ROOT / "eval_runs"))
    parser.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args()

    tasks = load_tasks(args)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.workdir) / stamp
    if args.local_model:
        from sojourner.local_hf import LocalHFLLM
        llm = LocalHFLLM(args.local_model, max_new_tokens=args.max_new_tokens,
                         samples=args.samples, temperature=args.temperature, device=args.device)
        model_name = args.local_model
    else:
        llm = OpenAICompatLLM(base_url=args.base_url, api_key=args.api_key, model=args.model)
        model_name = args.model
    passed = 0
    completed_count = 0
    summary = []
    for item in tasks:
        ws = run_root / item["id"] / "ws"
        traces = run_root / item["id"] / "traces"
        agent = Agent(llm, ws, policy=Policy(ws, "auto"), max_steps=args.max_steps, trace_dir=traces)
        try:
            result = agent.run(item["task"])
            completed, final, steps = result.success, result.final, result.steps
        except Exception as exc:
            completed, final, steps = False, f"error: {exc}", 0
        checks = run_checks(ws, item.get("checks") or [])
        checks_ok = sum(1 for ok, _ in checks if ok)
        # A task passes only when the loop completed AND every artifact/command check passed.
        ok = completed and all_pass(checks)
        completed_count += int(completed)
        passed += int(ok)
        summary.append({"id": item["id"], "ok": ok, "completed": completed, "steps": steps,
                        "final": final, "checks": [{"ok": flag, "desc": desc} for flag, desc in checks]})
        print(f"[{'PASS' if ok else 'FAIL'}] {item['id']} (steps={steps}, completed={completed}, "
              f"checks={checks_ok}/{len(checks)}) {final[:100]}")

    report = run_root / "report.json"
    breakdown = summarize_results(tasks, summary)
    report.write_text(json.dumps({"model": model_name, "passed": passed, "completed": completed_count,
                                  "total": len(tasks), "results": summary,
                                  **breakdown}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\npassed {passed}/{len(tasks)}  completed {completed_count}/{len(tasks)}  report: {report}")
    if breakdown["by_difficulty"]:
        print("by difficulty:", {k: f"{v['passed']}/{v['total']}" for k, v in
                                 sorted(breakdown["by_difficulty"].items())})
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
