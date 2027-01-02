"""The agent loop: model -> tool calls -> permission gate -> tool results -> repeat."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .llm import ChatModel
from .permissions import Policy
from .tools import ToolContext, execute, schemas
from .trace import TraceRecorder, new_run_id

SYSTEM_PROMPT = """You are Sojourner, a local coding agent that works inside one workspace directory.

How to work:
- Inspect before you change: list_dir / read_file first, then edit.
- Prefer small, verifiable steps. After writing or editing files, run tests or commands to check them.
- A command that fails is not the end: read the error, fix the cause and try again before finishing.
- For unittest files: subclass unittest.TestCase, use assert methods, then run python -m unittest <module>.
- A task that asks for both a script and input/data files needs both written before you run anything.
- Paths are relative to the workspace root. Writes outside the workspace are blocked.
- Never claim a result without a tool result backing it.

Permissions (three tiers, like DeepSeek):
- readonly: you may only read files and run read-only commands. Writes and GUI actions are denied.
- ask: state-changing actions (writes, shell, browser/desktop control) require user approval each time.
- full: you may act directly, including editing, running commands, and driving desktop apps / web pages.

GUI control: browser_open / browser_type / browser_click / browser_screenshot (web) and
computer_open_app / computer_click / computer_type / computer_key / computer_screenshot (desktop)
let you operate apps and pages. They only work when the corresponding connector is enabled;
otherwise they return a clear "capability not enabled" error — report that honestly.

When the task is done and verified, call the finish tool with a short summary of what you changed and verified.
If you are blocked (denied permission, failing tests you cannot fix), call finish explaining why.
"""


@dataclass
class RunResult:
    final: str
    success: bool
    steps: int
    messages: list[dict] = field(default_factory=list)
    trace_path: str | None = None


class Agent:
    def __init__(self, llm: ChatModel, workspace: str | Path, policy: Policy | None = None,
                 max_steps: int = 12, trace_dir: str | Path | None = None,
                 approve: Callable[[str], bool] | None = None,
                 max_context_chars: int = 60_000,
                 on_event: Callable[[dict], None] | None = None,
                 gui: Callable[[str, dict], object] | None = None):
        self.llm = llm
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.policy = policy or Policy(self.workspace, mode="ask")
        self.max_steps = max_steps
        self.trace_dir = Path(trace_dir) if trace_dir else self.workspace / ".sojourner" / "traces"
        self.approve = approve
        self.max_context_chars = max_context_chars
        self.on_event = on_event
        self.gui = gui

    def _emit(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            pass  # display callbacks must never break a run

    def run(self, task: str, run_id: str | None = None) -> RunResult:
        run_id = run_id or new_run_id()
        recorder = TraceRecorder(self.trace_dir / f"{run_id}.jsonl")
        ctx = ToolContext(self.workspace, self.policy, self.approve, gui=self.gui)
        tool_schemas = schemas()
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        recorder.record({"type": "run_start", "run_id": run_id, "task": task,
                         "workspace": str(self.workspace), "mode": self.policy.mode,
                         "model": getattr(self.llm, "model", type(self.llm).__name__)})

        final = ""
        success = False
        steps = 0
        finish_summary: str | None = None

        for step in range(1, self.max_steps + 1):
            steps = step
            self._compact(messages)
            try:
                response = self.llm.chat(messages, tools=tool_schemas)
            except Exception as exc:
                final = f"model call failed: {exc}"
                recorder.record({"type": "error", "step": step, "error": str(exc)})
                break

            assistant: dict = {"role": "assistant", "content": response.content or ""}
            if response.tool_calls:
                assistant["tool_calls"] = [{
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name,
                                 "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                } for call in response.tool_calls]
            messages.append(assistant)
            recorder.record({
                "type": "llm_response", "step": step, "content": response.content or "",
                "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls],
                "usage": response.usage,
            })
            self._emit({
                "type": "step", "step": step, "content": response.content or "",
                "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls],
            })

            if not response.tool_calls:
                final = response.content.strip() or "(model returned an empty reply)"
                success = True
                break

            for call in response.tool_calls:
                if call.name == "finish":
                    finish_summary = str(call.arguments.get("summary", "")).strip() or "done"
                    result_text = json.dumps({"ok": True, "output": finish_summary}, ensure_ascii=False)
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "name": "finish", "content": result_text})
                    recorder.record({"type": "tool_result", "step": step, "name": "finish",
                                     "ok": True, "output": finish_summary})
                    self._emit({"type": "tool_result", "step": step, "name": "finish",
                                "ok": True, "output": finish_summary})
                    continue
                result = execute(call.name, call.arguments, ctx)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "name": call.name, "content": result.as_text()})
                recorder.record({"type": "tool_result", "step": step, "name": call.name,
                                 "arguments": call.arguments, "ok": result.ok,
                                 "output": result.output[:2000]})
                self._emit({"type": "tool_result", "step": step, "name": call.name,
                            "ok": result.ok, "output": result.output[:400]})

            if finish_summary is not None:
                final = finish_summary
                success = True
                break
        else:
            final = "Stopped: step budget exhausted before the model called finish."

        recorder.record({"type": "run_end", "run_id": run_id, "success": success,
                         "steps": steps, "final": final})
        recorder.record({"type": "transcript", "run_id": run_id, "success": success,
                         "messages": messages})
        return RunResult(final=final, success=success, steps=steps,
                         messages=messages, trace_path=str(recorder.path))

    def _compact(self, messages: list[dict]) -> None:
        """Drop the oldest tool outputs when the conversation grows too large."""
        if len(json.dumps(messages, ensure_ascii=False)) <= self.max_context_chars:
            return
        tool_indexes = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        for index in tool_indexes[:-3]:
            if len(messages[index].get("content", "")) > 120:
                # Honesty: the original tool result is dropped, so we must NOT
                # claim it succeeded. Mark it unknown so the model re-checks
                # instead of trusting a phantom "ok: true".
                messages[index]["content"] = ('{"ok": false, "output": '
                                              '"[older tool output omitted; re-run the tool to verify]"}')
