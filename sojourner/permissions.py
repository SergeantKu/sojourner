"""Layered permission gate for agent tool calls.

Layers, checked in order:
  1. sandbox   - every path must resolve inside the workspace root
  2. denylist  - hard-blocked destructive commands regardless of mode
  3. allowlist - read-only shell commands are auto-approved
  4. mode      - readonly / ask / auto decides the rest

This mirrors the layered "independent failure" idea described in public
write-ups of modern coding agents. It is a policy layer, not a security
sandbox: real isolation still requires a container or VM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MODES = ("readonly", "ask", "auto")


@dataclass
class Decision:
    action: str  # "allow" | "deny" | "ask"
    reason: str
    layer: str


# (pattern, human-readable reason) - always denied, even in auto mode.
_DENY_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\brm\s+(?:-[a-z]+\s+)*(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r)\b", re.I),
     "recursive forced delete"),
    (re.compile(r"\b(mkfs|fdisk|parted|diskpart|wipefs)\b", re.I),
     "disk partitioning or formatting"),
    (re.compile(r"\bformat\s+[a-z]:", re.I),
     "drive-level format"),
    (re.compile(r"\b(shutdown|reboot|poweroff|halt)\b", re.I),
     "machine power control"),
    (re.compile(r"\breg\s+delete\b", re.I),
     "registry deletion"),
    (re.compile(r"\b(net\s+user|net\s+localgroup)\b", re.I),
     "local account management"),
    (re.compile(r"\b(curl|wget|iwr|invoke-webrequest)\b[^|;\n]*\|\s*(sh|bash|zsh|pwsh|powershell|python|node)\b", re.I),
     "piping a download into an interpreter"),
    (re.compile(r"\bpowershell(?:\.exe)?\b[^\n]*(-enc|-encodedcommand|\biex\b|downloadstring)", re.I),
     "encoded or in-memory powershell"),
    (re.compile(r"\bcertutil\b[^\n]*-urlcache", re.I),
     "certutil file download"),
    (re.compile(r"\b(bcdedit|bootrec|vssadmin\s+delete|cipher\s+/w)\b", re.I),
     "boot or recovery tampering"),
    (re.compile(r"\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
     "fork bomb"),
]

# Read-only commands that never modify the workspace.
_READONLY_CMD = re.compile(
    r"^\s*(?:pytest|git\s+(?:status|diff|log|show|branch)\b|ls\b|dir\b|cat\b|type\b|"
    r"pwd\b|python\s+-m\s+(?:pytest|unittest)\b)",
    re.I,
)

PATH_TOOLS = {"read_file", "write_file", "edit_file", "list_dir"}


@dataclass
class Policy:
    workspace: Path
    mode: str = "ask"

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    def resolve(self, path: str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        return candidate.resolve()

    def in_workspace(self, path: Path) -> bool:
        try:
            path.relative_to(self.workspace)
            return True
        except ValueError:
            return False

    # -- layer 1 ---------------------------------------------------------
    def _sandbox(self, tool: str, args: dict) -> Decision | None:
        if tool not in PATH_TOOLS:
            return None
        raw = args.get("path", ".")
        target = self.resolve(str(raw))
        if not self.in_workspace(target):
            return Decision("deny", f"path escapes workspace: {raw}", "sandbox")
        return None

    # -- layer 2 ---------------------------------------------------------
    @staticmethod
    def _denylist(command: str) -> Decision | None:
        for pattern, reason in _DENY_RULES:
            if pattern.search(command):
                return Decision("deny", f"blocked command ({reason})", "denylist")
        return None

    # -- public ----------------------------------------------------------
    def evaluate(self, tool: str, args: dict) -> Decision:
        sandbox = self._sandbox(tool, args)
        if sandbox:
            return sandbox

        if tool in ("read_file", "list_dir", "finish"):
            return Decision("allow", "read-only or control tool", "allow")

        if tool in ("write_file", "edit_file"):
            if self.mode == "readonly":
                return Decision("deny", "workspace is read-only", "mode")
            if self.mode == "ask":
                return Decision("ask", f"{tool} inside workspace", "mode")
            return Decision("allow", "auto-approved workspace write", "mode")

        if tool == "run_shell":
            command = str(args.get("command", ""))
            if self.mode == "readonly":
                return Decision("deny", "workspace is read-only", "mode")
            denied = self._denylist(command)
            if denied:
                return denied
            if self.mode == "auto":
                return Decision("allow", "auto-approved shell command (passed denylist)", "mode")
            if _READONLY_CMD.search(command):
                return Decision("allow", "read-only shell command", "allowlist")
            return Decision("ask", "shell command may modify state", "mode")

        return Decision("deny", f"unknown tool {tool!r}", "default")
