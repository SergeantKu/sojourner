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
from sojourner.llm import OpenAICompatLLM
from sojourner.permissions import Policy


def main() -> int:
    parser = argparse.ArgumentParser(description="Run seed tasks through the Sojourner agent")
    parser.add_argument("--tasks", default=str(ROOT / "data" / "seed_tasks.jsonl"))
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="sojourner-merged")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--workdir", default=str(ROOT / "eval_runs"))
    parser.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args()

    tasks = [json.loads(line) for line in Path(args.tasks).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        tasks = tasks[:args.limit]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.workdir) / stamp
    llm = OpenAICompatLLM(base_url=args.base_url, api_key=args.api_key, model=args.model)
    passed = 0
    summary = []
    for item in tasks:
        ws = run_root / item["id"] / "ws"
        traces = run_root / item["id"] / "traces"
        agent = Agent(llm, ws, policy=Policy(ws, "auto"), max_steps=args.max_steps, trace_dir=traces)
        try:
            result = agent.run(item["task"])
            ok, final, steps = result.success, result.final, result.steps
        except Exception as exc:
            ok, final, steps = False, f"error: {exc}", 0
        passed += int(ok)
        summary.append({"id": item["id"], "ok": ok, "steps": steps, "final": final})
        print(f"[{'PASS' if ok else 'FAIL'}] {item['id']} ({steps} steps) {final[:120]}")

    report = run_root / "report.json"
    report.write_text(json.dumps({"model": args.model, "passed": passed, "total": len(tasks),
                                  "results": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\npassed {passed}/{len(tasks)}  report: {report}")
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
