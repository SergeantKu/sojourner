"""Layered permission gate for agent tool calls.

DeepSeek-style three-tier permission model:

    full     完全操作 — the AI may act directly: edit files, run commands,
             and drive desktop apps / web pages (GUI & browser control).
    ask      需授权 — every state-changing or risky action first asks the user.
    readonly 不允许 — nothing that mutates state; reads and safe queries only.

Checked in order:
  1. sandbox   - every path must resolve inside the workspace root
  2. denylist  - hard-blocked destructive commands regardless of tier
  3. tier      - full / ask / readonly decides the rest, per capability

Compatibility: the legacy mode names ``auto`` (-> full) and ``ask``/``readonly``
are still accepted. ``full`` is the new canonical name for auto-approve.

This is a *policy* layer, not a security sandbox: driving a real desktop or
browser still requires an isolation boundary (container / VM), and the GUI
capabilities only work when the corresponding browser-use / computer-use
connectors are installed and authorised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# Canonical permission tiers (DeepSeek-style).
TIERS = ("full", "ask", "readonly")

# Backward-compatible alias for the legacy name (auto was the old "full").
MODES = ("readonly", "ask", "full", "auto")

# Legacy mode names, mapped onto the canonical tiers.
_LEGACY_ALIASES = {
    "auto": "full",
}

# A capability must be at least this tier to be auto-approved. Anything in
# TIER_REQUIRES_ASK is denied under readonly and asks under ask. Anything in
# TIER_DENIED is always blocked (subject to the denylist too).
TIER_FULL = "full"
TIER_ASK = "ask"
TIER_DENIED = "denied"

# Capability -> minimum tier for silent auto-approval.
# "denied" capabilities can never be auto-approved; they only run under
# "full" after the (optional) approve hook, or are hard-blocked.
CAPABILITY_TIER: dict[str, str] = {
    # --- read-only / control -------------------------------------------------
    "read_file": TIER_FULL,       # safe read, allowed even in readonly
    "list_dir": TIER_FULL,
    "finish": TIER_FULL,
    "search_web": TIER_FULL,      # read-only web lookup
    "browser_click": TIER_ASK,    # read-ish UI action, but acts on a live page
    "browser_screenshot": TIER_FULL,
    "computer_screenshot": TIER_FULL,
    # --- workspace writes -----------------------------------------------------
    "write_file": TIER_ASK,
    "edit_file": TIER_ASK,
    # --- shell ----------------------------------------------------------------
    "run_shell": TIER_ASK,
    # --- GUI / browser control (deepseek-style "operate apps & web") ----------
    "browser_open": TIER_ASK,     # opening a URL is benign, still gated
    "browser_type": TIER_ASK,
    "browser_click": TIER_ASK,
    "computer_type": TIER_ASK,
    "computer_click": TIER_ASK,
    "computer_key": TIER_ASK,
    "computer_open_app": TIER_ASK,
}

# Read-only capabilities: always allowed regardless of tier.
READONLY_CAPABILITIES = {"read_file", "list_dir", "finish", "search_web",
                         "browser_screenshot", "computer_screenshot"}


@dataclass
class Decision:
    action: str  # "allow" | "deny" | "ask"
    reason: str
    layer: str
    tier: str | None = None


# (pattern, human-readable reason) - always denied, even in full tier.
_DENY_RULES: list[tuple[re.Pattern, str]] = [
    # Recursive + forced delete. rm's -r and -f may be combined (-rf/-fr/-Rf),
    # separated (rm -r -f), or given long-form (rm --recursive --force); all
    # are the same irreversible operation, so the rule matches the flags
    # *individually* within the rm argument list instead of assuming one flag.
    (re.compile(
        r"\brm\b(?=\s+[^\r\n;&|]*?-[a-z]*r[a-z]*\b)"
        r"(?=\s+[^\r\n;&|]*?-[a-z]*f[a-z]*\b)",
        re.I),
     "recursive forced delete"),
    # Windows equivalents of recursive forced delete: del /s /q, rmdir /s /q,
    # erase. These are just as irreversible as rm -rf but live under a different
    # shell syntax, so they get their own denylist entry rather than relying on
    # the ask tier to (inconsistently) only prompt.
    (re.compile(r"\b(?:del|erase)\s+(?:/[a-z]+\s+)*/s(?:/[a-z]+|\s|\b)", re.I),
     "recursive delete (del /s)"),
    (re.compile(r"\brmdir\s+(?:/[a-z]+\s+)*/s(?:/[a-z]+|\s|\b)", re.I),
     "recursive directory removal (rmdir /s)"),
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

# Read-only shell commands that never modify the workspace. The pattern is
# anchored at *both* ends and explicitly rejects shell metacharacters that
# would let a command chain / redirect / background a second, mutating command
# (e.g. "ls; rm -rf ." would otherwise match the "ls" prefix and be
# auto-approved under the ask tier). Anything with a separator is NOT read-only.
# ``git branch`` is the one read-only verb whose flags can mutate state
# (``-d``/``-D``/``-m``/``-M`` delete or rename branches), so its arguments are
# restricted to the read-only listing flags instead of any token.
_READONLY_CMD = re.compile(
    r"^(?:pytest(?:\.exe)?(?:\s+[^\s;&|<>]*)*|"
    r"git\s+(?:status|diff|log|show)(?:\s+[^\s;&|<>]*)*|"
    r"git\s+branch(?:\s+(?:-[ar]|--list|--all|--remotes|-v|--verbose))*\s*|"
    r"ls(?:\.exe)?(?:\s+[^\s;&|<>]*)*|dir(?:\s+[^\s;&|<>]*)*|"
    r"cat(?:\.exe)?(?:\s+[^\s;&|<>]*)*|type(?:\s+[^\s;&|<>]*)*|"
    r"pwd(?:\.exe)?|python\s+-m\s+(?:pytest|unittest)(?:\s+\S+)*)\s*$",
    re.I,
)

PATH_TOOLS = {"read_file", "write_file", "edit_file", "list_dir"}


def normalize_tier(tier: str) -> str:
    """Map a user-facing mode string to a canonical tier."""
    tier = str(tier).strip().lower()
    tier = _LEGACY_ALIASES.get(tier, tier)
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    return tier


@dataclass
class Policy:
    workspace: Path
    mode: str = "ask"  # alias for tier, kept for backward compat
    # Session-scoped approval memory: a capability (or capability+target key)
    # the user already approved this session may skip the next prompt.
    remember: bool = True
    _approved: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        self.mode = normalize_tier(self.mode)

    @property
    def tier(self) -> str:
        return self.mode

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

    # -- session approval memory -----------------------------------------
    def _approval_key(self, tool: str, args: dict) -> str:
        return tool

    def mark_approved(self, tool: str, args: dict | None = None) -> None:
        self._approved.add(self._approval_key(tool, args or {}))

    def was_approved(self, tool: str, args: dict | None = None) -> bool:
        return self._approval_key(tool, args or {}) in self._approved

    # -- public ----------------------------------------------------------
    def evaluate(self, tool: str, args: dict) -> Decision:
        sandbox = self._sandbox(tool, args)
        if sandbox:
            return sandbox

        # Read-only capabilities always pass (still subject to sandbox above).
        if tool in READONLY_CAPABILITIES:
            return Decision("allow", "read-only or control tool", "tier", self.tier)

        required = CAPABILITY_TIER.get(tool)
        if required is None:
            return Decision("deny", f"unknown tool {tool!r}", "default", self.tier)

        # run_shell needs extra denylist + readonly-command checks.
        if tool == "run_shell":
            command = str(args.get("command", ""))
            if self.tier == "readonly":
                return Decision("deny", "workspace is read-only", "tier", self.tier)
            denied = self._denylist(command)
            if denied:
                return denied
            if self.tier == "full":
                return Decision("allow", "auto-approved shell command (passed denylist)", "tier", self.tier)
            if _READONLY_CMD.search(command):
                return Decision("allow", "read-only shell command", "allowlist", self.tier)
            if self.remember and self.was_approved(tool, args):
                return Decision("allow", "user approved this command earlier in the session", "remember", self.tier)
            return Decision("ask", "shell command may modify state", "tier", self.tier)

        # Generic tier decision for every other capability.
        if required == TIER_DENIED:
            return Decision("deny", f"{tool} is disabled in this environment", "tier", self.tier)
        if self.tier == "readonly":
            return Decision("deny", f"{tool} writes or mutates state; blocked in readonly", "tier", self.tier)
        if self.tier == "full":
            if required == TIER_FULL:
                return Decision("allow", f"auto-approved {tool} (full tier)", "tier", self.tier)
            if self.remember and self.was_approved(tool, args):
                return Decision("allow", f"user approved {tool} earlier this session", "remember", self.tier)
            return Decision("allow", f"auto-approved {tool} (full tier)", "tier", self.tier)
        # ask tier
        if required == TIER_ASK:
            if self.remember and self.was_approved(tool, args):
                return Decision("allow", f"user approved {tool} earlier this session", "remember", self.tier)
            return Decision("ask", f"{tool} may change state; awaiting authorisation", "tier", self.tier)
        return Decision("allow", f"auto-approved {tool}", "tier", self.tier)
