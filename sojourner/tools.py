"""Tool registry and the built-in workspace tools.

Every handler receives a :class:`ToolContext` and keyword arguments parsed
from the model's tool call, and returns a :class:`ToolResult`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .permissions import Policy

MAX_OUTPUT_CHARS = 6000
MAX_LIST_ENTRIES = 200


@dataclass
class ToolResult:
    ok: bool
    output: str

    def as_text(self) -> str:
        return json.dumps({"ok": self.ok, "output": self.output}, ensure_ascii=False)


@dataclass
class ToolContext:
    workspace: Path
    policy: Policy
    approve: Callable[[str], bool] | None = None  # resolves "ask" decisions
    gui: Callable[[str, dict], ToolResult] | None = None  # browser/computer delegate


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _as_bool(value) -> bool:
    """Parse a model-supplied boolean, tolerating JSON string forms.

    OpenAI tool calls occasionally deliver booleans as the strings "true" /
    "false" (or mixed case). A bare ``bool(value)`` would treat "false" as
    truthy and silently invert the flag; this coerces the common spellings and
    falls back to plain truthiness only for genuinely ambiguous input.
    """
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    return bool(value)


# --------------------------------------------------------------------------
# handlers
# --------------------------------------------------------------------------

def _read_file(ctx: ToolContext, path: str, start_line: int = 1,
               end_line: int | None = None) -> ToolResult:
    target = ctx.policy.resolve(path)
    if not target.is_file():
        return ToolResult(False, f"file not found: {path}")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return ToolResult(True, "(empty file)")
    # The model may pass non-integer or string line numbers; fail with a
    # friendly message instead of leaking a ValueError that the model cannot
    # act on ("invalid literal for int()..." is useless as a repair hint).
    try:
        start = int(start_line)
        end = len(lines) if end_line is None else int(end_line)
    except (TypeError, ValueError):
        return ToolResult(False, f"start_line/end_line must be integers, got "
                                 f"{start_line!r}/{end_line!r}")
    start = max(1, start)
    end = len(lines) if end_line is None else min(len(lines), end)
    if start > end:
        return ToolResult(False, f"invalid range {start}-{end} (file has {len(lines)} lines)")
    body = "\n".join(f"{no:>5}| {lines[no - 1]}" for no in range(start, end + 1))
    return ToolResult(True, _truncate(body))


def _write_file(ctx: ToolContext, path: str, content: str) -> ToolResult:
    target = ctx.policy.resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return ToolResult(True, f"wrote {len(content)} chars to {path}")


def _edit_file(ctx: ToolContext, path: str, old: str, new: str,
               replace_all: bool = False) -> ToolResult:
    target = ctx.policy.resolve(path)
    if not target.is_file():
        return ToolResult(False, f"file not found: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    # The model may emit the boolean as a JSON string ("false"/"true"), and a
    # non-empty string is truthy in Python — so "false" would silently flip to
    # replace-all and rewrite every occurrence. Parse it strictly instead.
    replace_all = _as_bool(replace_all)
    hits = text.count(old)
    if hits == 0:
        return ToolResult(False, "old text not found; read the file again and copy it exactly")
    if hits > 1 and not replace_all:
        return ToolResult(False, f"old text matches {hits} times; add context or set replace_all")
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    target.write_text(updated, encoding="utf-8", newline="\n")
    return ToolResult(True, f"replaced {hits if replace_all else 1} occurrence(s) in {path}")


def _list_dir(ctx: ToolContext, path: str = ".") -> ToolResult:
    target = ctx.policy.resolve(path)
    if not target.is_dir():
        return ToolResult(False, f"not a directory: {path}")
    entries = []
    for child in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        entries.append(child.name + ("/" if child.is_dir() else ""))
    shown = entries[:MAX_LIST_ENTRIES]
    suffix = f"\n...[+{len(entries) - len(shown)} more]" if len(entries) > len(shown) else ""
    return ToolResult(True, ("\n".join(shown) or "(empty directory)") + suffix)


def _normalize_command(command: str) -> str:
    """On Windows 'python3' is usually not on PATH; rewrite it to 'python'."""
    if os.name == "nt":
        return re.sub(r"(^|[;&|]\s*)python3(?:\.exe)?\b", r"\1python", command)
    return command


def _run_shell(ctx: ToolContext, command: str, timeout: int = 30) -> ToolResult:
    cwd = ctx.policy.resolve(".")
    command = _normalize_command(command)
    # Clamp the timeout up front with a friendly error on non-numeric input
    # (the model may pass a string), matching read_file's line-number handling.
    try:
        timeout = max(1, min(int(timeout), 120))
    except (TypeError, ValueError):
        return ToolResult(False, f"timeout must be an integer, got {timeout!r}")
    try:
        proc = subprocess.run(
            command, shell=True, cwd=str(cwd),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(False, f"command timed out after {timeout}s: {command}")
    except OSError as exc:
        return ToolResult(False, f"failed to start command: {exc}")
    parts = []
    if proc.stdout:
        parts.append(proc.stdout.rstrip())
    if proc.stderr:
        parts.append("[stderr]\n" + proc.stderr.rstrip())
    body = "\n".join(parts) or "(no output)"
    return ToolResult(proc.returncode == 0, _truncate(f"[exit code {proc.returncode}]\n{body}"))


def _finish(ctx: ToolContext, summary: str = "") -> ToolResult:  # handled by the agent loop
    return ToolResult(True, summary)


# --------------------------------------------------------------------------
# GUI / browser control (DeepSeek-style "operate desktop apps & web pages")
#
# These handlers delegate to the installed browser-use / computer-use
# connectors when present. Without them they return an honest "capability
# not enabled" result rather than silently pretending to act. The permission
# gate in permissions.py still controls whether the model may even request
# these actions (full / ask / readonly).
# --------------------------------------------------------------------------

def _gui_unavailable(verb: str) -> ToolResult:
    return ToolResult(False, (
        f"GUI capability '{verb}' is not enabled in this environment. "
        "Install and authorise the browser-use / computer-use connector "
        "(Settings → Browser / Agent → Computer control) to let Sojourner "
        "actually drive desktop apps and web pages."))


def _gui_delegate(ctx: ToolContext, verb: str, args: dict) -> ToolResult:
    delegate = getattr(ctx, "gui", None)
    if delegate is None:
        return _gui_unavailable(verb)
    try:
        return delegate(verb, args)
    except Exception as exc:  # keep the agent loop alive
        return ToolResult(False, f"{verb} failed: {type(exc).__name__}: {exc}")


def _browser_open(ctx: ToolContext, url: str) -> ToolResult:
    return _gui_delegate(ctx, "browser_open", {"url": url})


def _browser_type(ctx: ToolContext, selector: str, text: str) -> ToolResult:
    return _gui_delegate(ctx, "browser_type", {"selector": selector, "text": text})


def _browser_click(ctx: ToolContext, selector: str) -> ToolResult:
    return _gui_delegate(ctx, "browser_click", {"selector": selector})


def _browser_screenshot(ctx: ToolContext) -> ToolResult:
    return _gui_delegate(ctx, "browser_screenshot", {})


def _computer_open_app(ctx: ToolContext, app: str) -> ToolResult:
    return _gui_delegate(ctx, "computer_open_app", {"app": app})


def _computer_click(ctx: ToolContext, x: int, y: int) -> ToolResult:
    return _gui_delegate(ctx, "computer_click", {"x": x, "y": y})


def _computer_type(ctx: ToolContext, text: str) -> ToolResult:
    return _gui_delegate(ctx, "computer_type", {"text": text})


def _computer_key(ctx: ToolContext, key: str) -> ToolResult:
    return _gui_delegate(ctx, "computer_key", {"key": key})


def _computer_screenshot(ctx: ToolContext) -> ToolResult:
    return _gui_delegate(ctx, "computer_screenshot", {})


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

def _params(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


TOOLS: dict[str, dict[str, Any]] = {
    "read_file": {
        "description": "Read a text file with line numbers. Paths are relative to the workspace root.",
        "parameters": _params({
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "start_line": {"type": "integer", "description": "First line to return (1-based)."},
            "end_line": {"type": "integer", "description": "Last line to return (inclusive)."},
        }, ["path"]),
        "handler": _read_file,
    },
    "write_file": {
        "description": "Create or overwrite a file inside the workspace with the given text content.",
        "parameters": _params({
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "content": {"type": "string", "description": "Full file content to write."},
        }, ["path", "content"]),
        "handler": _write_file,
    },
    "edit_file": {
        "description": "Replace an exact text snippet in a file. The old text must be unique unless replace_all is true.",
        "parameters": _params({
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "old": {"type": "string", "description": "Exact text to replace."},
            "new": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence."},
        }, ["path", "old", "new"]),
        "handler": _edit_file,
    },
    "list_dir": {
        "description": "List entries in a workspace directory. Subdirectories end with a slash.",
        "parameters": _params({
            "path": {"type": "string", "description": "Directory path relative to the workspace root."},
        }, []),
        "handler": _list_dir,
    },
    "run_shell": {
        "description": "Run a shell command with the workspace root as the working directory and return its output.",
        "parameters": _params({
            "command": {"type": "string", "description": "Command line to execute."},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 30, max 120)."},
        }, ["command"]),
        "handler": _run_shell,
    },
    "finish": {
        "description": "Call this when the task is complete (or you are blocked) with a short summary of what was done.",
        "parameters": _params({
            "summary": {"type": "string", "description": "Summary of the result or blocking reason."},
        }, ["summary"]),
        "handler": _finish,
    },
    # --- GUI / browser control -------------------------------------------
    "browser_open": {
        "description": "Open a URL in a controlled browser (needs browser-use connector).",
        "parameters": _params({
            "url": {"type": "string", "description": "Full URL to open."},
        }, ["url"]),
        "handler": _browser_open,
    },
    "browser_type": {
        "description": "Type text into an element on a controlled web page (needs browser-use connector).",
        "parameters": _params({
            "selector": {"type": "string", "description": "CSS selector of the target element."},
            "text": {"type": "string", "description": "Text to type."},
        }, ["selector", "text"]),
        "handler": _browser_type,
    },
    "browser_click": {
        "description": "Click an element on a controlled web page (needs browser-use connector).",
        "parameters": _params({
            "selector": {"type": "string", "description": "CSS selector of the element to click."},
        }, ["selector"]),
        "handler": _browser_click,
    },
    "browser_screenshot": {
        "description": "Take a screenshot of the controlled browser viewport.",
        "parameters": _params({}, []),
        "handler": _browser_screenshot,
    },
    "computer_open_app": {
        "description": "Open a desktop application by name (needs computer-use connector).",
        "parameters": _params({
            "app": {"type": "string", "description": "Application name, e.g. \"记事本\" or \"Calculator\"."},
        }, ["app"]),
        "handler": _computer_open_app,
    },
    "computer_click": {
        "description": "Click at screen coordinates (needs computer-use connector).",
        "parameters": _params({
            "x": {"type": "integer", "description": "X pixel coordinate."},
            "y": {"type": "integer", "description": "Y pixel coordinate."},
        }, ["x", "y"]),
        "handler": _computer_click,
    },
    "computer_type": {
        "description": "Type text via the keyboard at the current focus (needs computer-use connector).",
        "parameters": _params({
            "text": {"type": "string", "description": "Text to type."},
        }, ["text"]),
        "handler": _computer_type,
    },
    "computer_key": {
        "description": "Press a key or key combination (needs computer-use connector).",
        "parameters": _params({
            "key": {"type": "string", "description": "Key name, e.g. \"enter\", \"ctrl+c\"."},
        }, ["key"]),
        "handler": _computer_key,
    },
    "computer_screenshot": {
        "description": "Capture the current desktop screen (needs computer-use connector).",
        "parameters": _params({}, []),
        "handler": _computer_screenshot,
    },
}


def schemas() -> list[dict]:
    """Tool definitions in OpenAI function-calling format."""
    return [
        {"type": "function", "function": {
            "name": name, "description": spec["description"], "parameters": spec["parameters"],
        }}
        for name, spec in TOOLS.items()
    ]


def execute(name: str, args: dict, ctx: ToolContext) -> ToolResult:
    """Evaluate permissions, then run one tool call."""
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(False, f"unknown tool: {name}")
    decision = ctx.policy.evaluate(name, args)
    if decision.action == "deny":
        return ToolResult(False, f"DENIED [{decision.layer}]: {decision.reason}")
    if decision.action == "ask":
        prompt = f"approve {name}({json.dumps(args, ensure_ascii=False)[:300]})?"
        if not (ctx.approve and ctx.approve(prompt)):
            return ToolResult(False, f"DENIED [approval]: {decision.reason}; user did not approve")
        ctx.policy.mark_approved(name, args)
    try:
        return spec["handler"](ctx, **args)
    except TypeError as exc:
        return ToolResult(False, f"invalid arguments for {name}: {exc}")
    except Exception as exc:  # keep the agent loop alive on tool bugs
        return ToolResult(False, f"{type(exc).__name__}: {exc}")
