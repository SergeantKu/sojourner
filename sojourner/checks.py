"""Environment-side verification of agent workspaces.

The verifier is the "reward" signal for Sojourner's evolution loop: it decides
whether a generated trajectory is worth training on. It only looks at files and
command results inside a workspace - no model, no external API, no human label.

Kept in the package (rather than in train/) so that train/eval_agent.py,
train/self_play.py and sojourner/evolution.py all share exactly the same rules.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def run_checks(workspace: Path, checks: list[dict]) -> list[tuple[bool, str]]:
    """Verify task artifacts: file existence and shell commands with exit code/substring checks."""
    results: list[tuple[bool, str]] = []
    for check in checks or []:
        kind = check.get("type")
        if kind == "file_exists":
            target = workspace / str(check.get("path", ""))
            results.append((target.is_file(), f"file_exists {check.get('path')}"))
        elif kind == "cmd":
            command = str(check.get("command", ""))
            try:
                proc = subprocess.run(command, shell=True, cwd=str(workspace), capture_output=True,
                                      text=True, encoding="utf-8", errors="replace",
                                      timeout=int(check.get("timeout", 60)))
            except Exception as exc:  # timeout or launch failure
                results.append((False, f"cmd {command!r} failed to run: {exc}"))
                continue
            output = (proc.stdout or "") + (proc.stderr or "")
            ok = proc.returncode == int(check.get("expect_exit", 0))
            needle = check.get("expect_substring")
            if ok and needle is not None:
                ok = str(needle) in output
            results.append((ok, f"cmd {command!r} -> exit {proc.returncode}"))
        else:
            results.append((False, f"unknown check type: {kind!r}"))
    return results


def all_pass(results: list[tuple[bool, str]]) -> bool:
    """True only when there is at least one check and every check passed."""
    return bool(results) and all(ok for ok, _ in results)


def summarize(results: list[tuple[bool, str]]) -> dict:
    return {"passed": sum(1 for ok, _ in results if ok), "total": len(results),
            "ok": all_pass(results),
            "details": [{"ok": ok, "desc": desc} for ok, desc in results]}
