"""Trace recording and SFT dataset export.

Each agent run writes JSONL events to ``<trace_dir>/<run_id>.jsonl``.
Successful runs end with a ``transcript`` event holding the full message
list; ``export_sft`` turns those into ``{"messages": [...]}`` records that
``train/train_lora.py`` can consume.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path


class TraceRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def record(self, event: dict) -> None:
        payload = {"ts": round(time.time(), 3), **event}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def new_run_id() -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def export_sft(trace_path: str | Path, out_path: str | Path) -> int:
    """Export successful runs from a trace file (or directory of traces)."""
    traces = sorted(Path(trace_path).glob("*.jsonl")) if Path(trace_path).is_dir() else [Path(trace_path)]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8") as sink:
        for trace in traces:
            try:
                text = trace.read_text(encoding="utf-8")
            except OSError:
                continue
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    # A trace is appended live; a crashed writer or a truncated
                    # tail can leave a malformed JSON line.  Skip it and keep
                    # exporting the remaining valid records instead of aborting
                    # the whole export over one bad line.
                    continue
                if event.get("type") == "transcript" and event.get("success"):
                    messages = event.get("messages") or []
                    if len(messages) >= 3:
                        sink.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sojourner.trace", description="Sojourner trace tools")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="export successful traces to SFT jsonl")
    export.add_argument("trace", help="trace file or directory")
    export.add_argument("-o", "--out", required=True, help="output jsonl path")
    args = parser.parse_args(argv)
    if args.command == "export":
        count = export_sft(args.trace, args.out)
        print(f"exported {count} example(s) -> {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
