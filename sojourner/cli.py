"""Command line entry point.

Examples:
  python -m sojourner.cli run "create hello.py that prints hi, then run it" --mode ask
  python -m sojourner.cli export ./traces -o data/sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import Agent
from .llm import OpenAICompatLLM
from .permissions import MODES, Policy
from .trace import export_sft


def _interactive_approval(prompt: str) -> bool:
    try:
        answer = input(f"\n[approval needed] {prompt}\nallow? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes")


def _event_printer(event: dict) -> None:
    """Compact live progress: one line per step, one line per tool result."""
    if event["type"] == "step":
        calls = event.get("tool_calls") or []
        if calls:
            text = ", ".join(
                f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)[:140]})"
                for c in calls)
        else:
            text = "(answer without tools)"
        print(f"[step {event['step']}] {text}", flush=True)
    elif event["type"] == "tool_result":
        status = "ok" if event.get("ok") else "FAILED"
        output = str(event.get("output", "")).replace("\n", " | ")[:160]
        print(f"          -> {event['name']} [{status}] {output}", flush=True)


def _cmd_run(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    if args.local_model:
        from .local_hf import LocalHFLLM
        llm = LocalHFLLM(args.local_model, max_new_tokens=args.max_new_tokens,
                         samples=args.samples, temperature=args.temperature, device=args.device)
        print(f"mode=local model={llm.model}  device={args.device}  max_new_tokens={args.max_new_tokens}  samples={args.samples}")
    else:
        llm = OpenAICompatLLM(base_url=args.base_url, api_key=args.api_key, model=args.model)
        print(f"mode=api model={llm.model}  endpoint={llm.base_url}")
    approve = _interactive_approval if args.mode in ("ask",) else None
    agent = Agent(llm, workspace, policy=Policy(workspace, args.mode),
                  max_steps=args.max_steps, trace_dir=args.trace_dir, approve=approve,
                  on_event=None if args.quiet else _event_printer)
    print(f"workspace={workspace}  mode={args.mode}")
    result = agent.run(args.task)
    print(f"\n--- result (steps={result.steps}, success={result.success}) ---")
    print(result.final)
    print(f"trace: {result.trace_path}")
    return 0 if result.success else 1


def start_companion_web(port: int):
    """Start the full web platform (data lab, evolution, downloads) in-process."""
    from .web.server import build_server
    return build_server(port=port)


def _cmd_serve(args: argparse.Namespace) -> int:
    from .local_hf import LocalHFLLM
    from .serve import build_server

    model_path = Path(args.local_model)
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[1] / model_path
    if not (model_path / "config.json").is_file():
        print(f"local model not found: {model_path}")
        print("Train first (see README) or pass --local-model <merged checkpoint>.")
        return 1
    llm = LocalHFLLM(str(model_path), max_new_tokens=args.max_new_tokens,
                     samples=args.samples, temperature=args.temperature, device=args.device)
    httpd = build_server(llm, model_name=args.model_name, host=args.host, port=args.port,
                         api_key=args.api_key)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Sojourner local server: {url}  (model={args.model_name}, device={args.device})")
    print("OpenAI-compatible endpoints: GET /v1/models, POST /v1/chat/completions (stream=false). Ctrl+C to stop.")

    import threading
    import webbrowser

    # Companion full web platform: the mini chat page only offers chatting,
    # while data lab / evolution / downloads live on the platform server.
    web_port = getattr(args, "web_port", None)
    web_port = args.port + 1 if web_port is None else int(web_port)
    web_url = None
    if web_port > 0:
        try:
            webd = start_companion_web(web_port)
            web_port = webd.server_address[1]
            web_url = f"http://127.0.0.1:{web_port}/"
            threading.Thread(target=webd.serve_forever, daemon=True, name="web-platform").start()
            print(f"Sojourner AI web platform: {web_url}  (▦ 数据 · ⟳ 自进化 · ⬇ 下载部署 · ⚙ 设置)")
        except OSError as exc:
            print(f"web platform not started on port {web_port}: {exc}")

    if getattr(args, "open", False):
        open_url = web_url or url
        threading.Timer(1.2, lambda: webbrowser.open(open_url)).start()
        print(f"opening {open_url} in your browser…")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    import os
    from .web.server import build_server

    port = args.port if args.port is not None else int(os.environ.get("PORT", 8766))
    host = args.host or os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    httpd = build_server(host=host, port=port)
    url = f"http://127.0.0.1:{port}/"
    print(f"Sojourner AI web: http://{host}:{port}/  (domain=sojourner-ai.com)", flush=True)
    if args.open:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    from .evolution import EvolutionConfig, evolve

    config = EvolutionConfig(
        cycles=args.cycles, dry_run=args.dry_run, per_cycle=args.per_cycle, seed=args.seed,
        base_model=args.base, seed_sft=args.seed_sft, auto_sft=args.auto_sft,
        state_dir=args.state_dir, best_model=args.best_model,
        epochs=args.epochs, max_steps=args.max_steps, lr=args.lr, max_len=args.max_len,
        grad_accum=args.grad_accum, eval_limit=args.eval_limit,
        eval_max_steps=args.eval_max_steps, eval_pool=args.eval_pool,
        samples=args.samples, device=args.device,
        self_play=args.self_play, self_play_attempts=args.self_play_attempts,
        self_play_synthesize=not args.self_play_fixed, self_play_count=args.self_play_count,
        grpo=args.grpo, grpo_steps=args.grpo_steps,
        eval_baseline=args.eval_baseline, min_delta=args.min_delta, quiet=args.quiet,
        endless=args.endless, stall_limit=args.stall_limit,
    )
    entries = evolve(config)
    # --cycles 0 --eval-baseline is a valid baseline-only operation with no cycle entries.
    return 0 if entries or (args.cycles == 0 and args.eval_baseline) else 1


def _cmd_export(args: argparse.Namespace) -> int:
    if not Path(args.trace).exists():
        print(f"trace path not found: {args.trace}")
        return 1
    count = export_sft(args.trace, args.out)
    print(f"exported {count} example(s) -> {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sojourner", description="Sojourner local coding agent")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one task in the workspace")
    run.add_argument("task", help="task description for the agent")
    run.add_argument("--workspace", default=".", help="workspace directory (default: current)")
    run.add_argument("--mode", choices=MODES, default="ask",
                     help="full | ask (需授权) | readonly (不允许写)；auto=full 的旧别名")
    run.add_argument("--model", default=None, help="model name for the endpoint")
    run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    run.add_argument("--api-key", default=None, help="API key (or env SOJOURNER_API_KEY)")
    run.add_argument("--local-model", default=None,
                     help="path to a merged local Sojourner checkpoint (fp16, CUDA)")
    run.add_argument("--max-new-tokens", type=int, default=512,
                     help="generation cap for --local-model (tool calls can be long)")
    run.add_argument("--samples", type=int, default=1,
                     help="--local-model best-of-N sampled candidates (1 = greedy)")
    run.add_argument("--temperature", type=float, default=0.7,
                     help="sampling temperature used when --samples > 1")
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                     help="device for --local-model (cpu uses fp32 and is slow but needs no GPU)")
    run.add_argument("--max-steps", type=int, default=12,
                     help="agent loop step cap before the run stops")
    run.add_argument("--quiet", action="store_true", help="do not print per-step progress lines")
    run.add_argument("--trace-dir", default=None, help="where to write trace jsonl (default: <ws>/.sojourner/traces)")
    run.set_defaults(func=_cmd_run)

    export = sub.add_parser("export", help="export successful traces as SFT jsonl")
    export.add_argument("trace", help="trace file or directory")
    export.add_argument("-o", "--out", required=True, help="output SFT jsonl path")
    export.set_defaults(func=_cmd_export)

    def add_serve_args(p: argparse.ArgumentParser, default_model: str | None) -> None:
        p.add_argument("--local-model", default=default_model,
                       required=default_model is None,
                       help="path to a merged local checkpoint (fp16)")
        p.add_argument("--model-name", default="sojourner-1.5b", help="model id reported by /v1/models")
        p.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
        p.add_argument("--port", type=int, default=8765, help="endpoint listen port")
        p.add_argument("--max-new-tokens", type=int, default=512,
                       help="generation cap (tool calls can be long)")
        p.add_argument("--samples", type=int, default=1, help="best-of-N candidates per reply (1 = greedy)")
        p.add_argument("--temperature", type=float, default=0.7,
                       help="sampling temperature used when --samples > 1")
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                       help="device to run the model on (cpu uses fp32 and is slow but needs no GPU)")
        p.add_argument("--api-key", default=None, help="optional Bearer token clients must send")
        p.add_argument("--web-port", type=int, default=None,
                       help="also serve the full web platform on this port (default: --port + 1; 0 disables)")
        p.add_argument("--open", action="store_true", help="open the local chat UI in a browser")

    serve = sub.add_parser("serve", help="serve a merged Sojourner model on a local OpenAI-compatible endpoint")
    add_serve_args(serve, None)
    serve.set_defaults(func=_cmd_serve)

    launch = sub.add_parser("launch", help="one-command desktop launch: local model + chat UI in a browser")
    add_serve_args(launch, "checkpoints/sojourner-lora-merged")
    launch.set_defaults(func=_cmd_serve, open=True)

    web = sub.add_parser("web", help="serve the Sojourner AI web app (sojourner-ai.com)")
    web.add_argument("--host", default=None, help="bind address (default: PORT env -> 0.0.0.0, else 127.0.0.1)")
    web.add_argument("--port", type=int, default=None, help="port (default: PORT env or 8766)")
    web.add_argument("--open", action="store_true", help="open the web app in a browser")
    web.set_defaults(func=_cmd_web)

    evolve = sub.add_parser("evolve", help="run environment-verified self-evolution cycles")
    evolve.add_argument("--cycles", type=int, default=1, help="number of cycles to run")
    evolve.add_argument("--dry-run", action="store_true",
                        help="only synthesise + verify data (CPU only, no training/eval)")
    evolve.add_argument("--per-cycle", type=int, default=6, help="synthesised tasks per cycle")
    evolve.add_argument("--seed", type=int, default=42, help="base RNG seed (deterministic tasks)")
    evolve.add_argument("--base", default="models/DeepSeek-R1-Distill-Qwen-1.5B",
                        help="base model (HF id or local path) to fine-tune each cycle")
    evolve.add_argument("--seed-sft", default="data/sft.jsonl",
                        help="seed SFT data JSONL (hand-authored examples)")
    evolve.add_argument("--auto-sft", default="data/auto_sft.jsonl",
                        help="auto-verified SFT data JSONL (appended each cycle)")
    evolve.add_argument("--state-dir", default="evolution",
                        help="directory for cycle state, history and logs")
    evolve.add_argument("--best-model", default="checkpoints/sojourner-lora-merged",
                        help="path of the currently promoted (best) merged model")
    evolve.add_argument("--epochs", type=float, default=2.0,
                        help="SFT epochs per candidate (overridden by --max-steps when set)")
    evolve.add_argument("--max-steps", type=int, default=-1, help="training step cap; -1 = use --epochs")
    evolve.add_argument("--lr", type=float, default=1.5e-4, help="SFT learning rate")
    evolve.add_argument("--max-len", type=int, default=1024, help="SFT sequence length cap")
    evolve.add_argument("--grad-accum", type=int, default=2, help="SFT gradient accumulation steps")
    evolve.add_argument("--eval-limit", type=int, default=4, help="tasks evaluated per cycle")
    evolve.add_argument("--eval-max-steps", type=int, default=8, help="agent steps per evaluation rollout")
    evolve.add_argument("--eval-pool", default=None,
                        help="evaluate against a persistent task pool instead of seed_tasks")
    evolve.add_argument("--samples", type=int, default=1,
                        help="best-of-N candidates per reply (1 = greedy)")
    evolve.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="device to run the model on")
    evolve.add_argument("--self-play", action="store_true",
                        help="also collect verified rollouts from the current best model (slow)")
    evolve.add_argument("--self-play-attempts", type=int, default=1,
                        help="rollout attempts per self-play task")
    evolve.add_argument("--self-play-fixed", action="store_true",
                        help="self-play on the fixed data/selfplay_tasks.jsonl list instead of "
                             "freshly synthesised tasks (default: synthesise)")
    evolve.add_argument("--self-play-count", type=int, default=8,
                        help="tasks to synthesise per self-play cycle")
    evolve.add_argument("--grpo", action="store_true",
                        help="RL-refine the SFT candidate with GRPO before promotion (SFT cold-start -> RL)")
    evolve.add_argument("--grpo-steps", type=int, default=4,
                        help="GRPO policy update steps per refinement")
    evolve.add_argument("--eval-baseline", action="store_true",
                        help="measure the current best model on the held-out subset before the first cycle")
    evolve.add_argument("--min-delta", type=float, default=0.0,
                        help="minimum pass-rate gain required before promotion")
    evolve.add_argument("--endless", action="store_true",
                        help="keep cycling until a STOP file appears or the stall limit hits")
    evolve.add_argument("--stall-limit", type=int, default=3,
                        help="stop endless evolution after N consecutive cycles without promotion (0 = never)")
    evolve.add_argument("--quiet", action="store_true", help="suppress per-cycle log lines")
    evolve.set_defaults(func=_cmd_evolve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
