"""Tests for the DeepSeek-style three-tier permission model."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sojourner.permissions import (
    CAPABILITY_TIER,
    READONLY_CAPABILITIES,
    TIERS,
    Decision,
    Policy,
    normalize_tier,
)
from sojourner.tools import TOOLS, ToolContext, execute


class TierNormalizationTests(unittest.TestCase):
    def test_canonical_tiers(self):
        self.assertEqual(normalize_tier("full"), "full")
        self.assertEqual(normalize_tier("ask"), "ask")
        self.assertEqual(normalize_tier("readonly"), "readonly")

    def test_legacy_auto_maps_to_full(self):
        self.assertEqual(normalize_tier("auto"), "full")

    def test_invalid_tier_raises(self):
        with self.assertRaises(ValueError):
            normalize_tier("everything")

    def test_every_capability_has_a_tier(self):
        for name in TOOLS:
            if name in READONLY_CAPABILITIES:
                continue
            self.assertIn(name, CAPABILITY_TIER, f"{name} missing from CAPABILITY_TIER")


class ThreeTierDecisionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _policy(self, tier):
        return Policy(self.ws, tier)

    def test_readonly_blocks_all_writes(self):
        p = self._policy("readonly")
        for tool in ("write_file", "edit_file", "run_shell"):
            d = p.evaluate(tool, {"path": "a.txt", "content": "x", "command": "echo hi"})
            self.assertEqual(d.action, "deny", f"{tool} should be denied in readonly")

    def test_readonly_allows_reads(self):
        p = self._policy("readonly")
        self.assertEqual(p.evaluate("read_file", {"path": "a.txt"}).action, "allow")
        self.assertEqual(p.evaluate("list_dir", {}).action, "allow")
        self.assertEqual(p.evaluate("finish", {}).action, "allow")

    def test_ask_requires_authorisation_for_writes(self):
        p = self._policy("ask")
        d = p.evaluate("write_file", {"path": "a.txt", "content": "x"})
        self.assertEqual(d.action, "ask")

    def test_full_auto_approves_writes(self):
        p = self._policy("full")
        d = p.evaluate("write_file", {"path": "a.txt", "content": "x"})
        self.assertEqual(d.action, "allow")

    def test_gui_tools_are_gated(self):
        # GUI/browser control is denied in readonly and asks in ask tier.
        gui_tools = [n for n in TOOLS if n.startswith(("browser_", "computer_"))]
        self.assertTrue(gui_tools, "expected GUI tools to be registered")
        readonly = self._policy("readonly")
        for tool in gui_tools:
            args = {"url": "https://x", "selector": "a", "text": "t",
                    "app": "calc", "x": 0, "y": 0, "key": "enter"}
            decision = readonly.evaluate(tool, args)
            # screenshots are read-only and allowed; the rest are denied
            if tool in ("browser_screenshot", "computer_screenshot"):
                self.assertEqual(decision.action, "allow", tool)
            else:
                self.assertEqual(decision.action, "deny", tool)

    def test_ask_tier_asks_for_gui_actions(self):
        p = self._policy("ask")
        d = p.evaluate("computer_open_app", {"app": "calc"})
        self.assertEqual(d.action, "ask")

    def test_full_tier_approves_gui_actions(self):
        p = self._policy("full")
        d = p.evaluate("computer_open_app", {"app": "calc"})
        self.assertEqual(d.action, "allow")

    def test_denylist_blocks_even_in_full(self):
        p = self._policy("full")
        d = p.evaluate("run_shell", {"command": "rm -rf /"})
        self.assertEqual(d.action, "deny")
        self.assertEqual(d.layer, "denylist")

    def test_denylist_blocks_windows_recursive_delete(self):
        # Windows recursive deletes (del /s, rmdir /s, erase /s) are the
        # equivalent of rm -rf and must be hard-blocked in every tier, not just
        # prompted under ask.
        p = self._policy("full")
        for command in (
            "del /s /q foldername",
            "del /s foldername",
            "rmdir /s /q foldername",
            "rmdir /s foldername",
            "erase /s a.txt",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertEqual(d.action, "deny", command)
            self.assertEqual(d.layer, "denylist", command)

    def test_nonrecursive_delete_is_not_denylisted(self):
        # A single-file or empty-dir delete has no recursive /s flag and must
        # NOT be swept up by the recursive-delete denylist.
        p = self._policy("full")
        for command in ("del a.txt", "rmdir foldername", "del /q a.txt"):
            d = p.evaluate("run_shell", {"command": command})
            self.assertNotEqual(d.layer, "denylist", command)

    def test_rm_recursive_forced_variants_are_denied(self):
        # rm -rf must be blocked however the -r and -f flags are spelled:
        # combined, separated, or long-form. These all perform the same
        # irreversible recursive forced delete, and the old rule only matched
        # the combined -rf/-fr spelling (a full-tier bypass for "rm -r -f").
        p = self._policy("full")
        for command in (
            "rm -rf /",
            "rm -fr /",
            "rm -Rf /",
            "rm -r -f /",
            "rm -f -r /",
            "rm -r -f -i /",
            "rm --recursive --force /",
            "rm -rf x && rm -rf y",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertEqual(d.action, "deny", command)
            self.assertEqual(d.layer, "denylist", command)

    def test_rm_nonrecursive_is_not_denied(self):
        # Recursion-less rm (plain file delete, or only -r / only -f) is a
        # normal tier decision, and lookalike words (grep, prm) must not match.
        p = self._policy("full")
        for command in (
            "rm file.txt",
            "rm -r folder",
            "rm -f file.txt",
            "rm *.tmp",
            "grep -rf pattern x",
            "prm -rf /",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertNotEqual(d.layer, "denylist", command)

    def test_readonly_allowlist_rejects_command_chains(self):
        # A read-only command prefix must not let a trailing mutating command
        # (chained via ; / && / || / | / & / redirection) slip through the
        # allowlist as auto-approved. Such chains must fall back to "ask".
        p = self._policy("ask")
        for command in (
            "ls; del important.txt",
            "cat a.txt; echo hacked > out.txt",
            "git status; mv secret.txt /tmp/",
            "pwd && python -c 'x'",
            "dir & echo pwned",
            "ls | rm x",
            "cat a.txt > out.txt",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertEqual(d.action, "ask", f"chain should ask, got {d.action}: {command!r}")

    def test_readonly_allowlist_permits_plain_reads(self):
        p = self._policy("ask")
        for command in (
            "ls",
            "ls -la",
            "cat a.txt",
            "git status",
            "git diff",
            "pwd",
            "python -m pytest tests/test_permissions.py",
            "python -m unittest tests.test_agent",
            "dir",
            # reads with arguments are still read-only and must auto-approve
            "pytest tests/",
            "pytest -q tests/",
            "git log",
            "git log --oneline",
            "git show HEAD",
            "git branch -a",
            "git branch --list",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertEqual(d.action, "allow", f"plain read should allow, got {d.action}: {command!r}")

    def test_git_branch_mutating_flags_are_not_readonly(self):
        # git branch -d/-D/-m/-M delete or rename branches — a state change that
        # must NOT be auto-approved by the read-only allowlist. It falls back to
        # "ask" (or deny under denylist) instead.
        p = self._policy("ask")
        for command in (
            "git branch -D feature",
            "git branch -d feature",
            "git branch --delete feature",
            "git branch -m old new",
            "git branch -M main",
        ):
            d = p.evaluate("run_shell", {"command": command})
            self.assertEqual(d.action, "ask", f"mutating branch op should ask, got {d.action}: {command!r}")


class ApprovalMemoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "ws"
        self.ws.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_ask_tier_remembers_approval(self):
        p = Policy(self.ws, "ask", remember=True)
        args = {"path": "a.txt", "content": "x"}
        d1 = p.evaluate("write_file", args)
        self.assertEqual(d1.action, "ask")
        p.mark_approved("write_file", args)
        d2 = p.evaluate("write_file", args)
        self.assertEqual(d2.action, "allow")
        self.assertEqual(d2.layer, "remember")

    def test_ask_tier_remembers_run_shell_approval(self):
        # run_shell has its own branch (readonly allowlist + approval memory);
        # a mutating-but-denylist-clean command is remembered after approval.
        p = Policy(self.ws, "ask", remember=True)
        args = {"command": "mv a.txt b.txt"}
        d1 = p.evaluate("run_shell", args)
        self.assertEqual(d1.action, "ask")
        p.mark_approved("run_shell", args)
        d2 = p.evaluate("run_shell", args)
        self.assertEqual(d2.action, "allow")
        self.assertEqual(d2.layer, "remember")

    def test_unknown_tool_is_denied(self):
        # A tool not in CAPABILITY_TIER and not read-only must be hard-denied,
        # never silently allowed (default-deny for unknown capabilities).
        p = Policy(self.ws, "full")
        d = p.evaluate("nonexistent_tool", {})
        self.assertEqual(d.action, "deny")
        self.assertEqual(d.layer, "default")

    def test_tier_denied_capability_is_blocked_even_in_full(self):
        # Defensive branch: a capability mapped to TIER_DENIED must be blocked
        # in every tier, even full. Patch the map to exercise it directly.
        import sojourner.permissions as perms
        with mock.patch.dict(perms.CAPABILITY_TIER, {"dangerous_tool": perms.TIER_DENIED}):
            p = Policy(self.ws, "full")
            d = p.evaluate("dangerous_tool", {})
            self.assertEqual(d.action, "deny")
            self.assertEqual(d.layer, "tier")
            self.assertIn("disabled", d.reason)

    def test_full_tier_full_capability_is_auto_approved(self):
        # Defensive branch: a non-read-only capability whose required tier is
        # TIER_FULL auto-approves under full (distinct from the TIER_ASK path).
        import sojourner.permissions as perms
        with mock.patch.dict(perms.CAPABILITY_TIER, {"harmless_tool": perms.TIER_FULL}):
            p = Policy(self.ws, "full")
            d = p.evaluate("harmless_tool", {})
            self.assertEqual(d.action, "allow")
            self.assertEqual(d.layer, "tier")

    def test_full_tier_remembers_approved_ask_capability(self):
        # Under full, an ASK-tier capability (write_file) that the user already
        # approved this session is allowed via the "remember" layer (not the
        # plain full-tier auto-approve), so the approval memory still records it.
        p = Policy(self.ws, "full", remember=True)
        args = {"path": "a.txt", "content": "x"}
        p.mark_approved("write_file", args)
        d = p.evaluate("write_file", args)
        self.assertEqual(d.action, "allow")
        self.assertEqual(d.layer, "remember")

    def test_ask_tier_full_capability_is_auto_approved(self):
        # The fallthrough at the end of evaluate(): under ask, a capability
        # requiring only TIER_FULL (i.e. safe) is allowed without a prompt.
        import sojourner.permissions as perms
        with mock.patch.dict(perms.CAPABILITY_TIER, {"harmless_tool": perms.TIER_FULL}):
            p = Policy(self.ws, "ask")
            d = p.evaluate("harmless_tool", {})
            self.assertEqual(d.action, "allow")
            self.assertEqual(d.layer, "tier")

    def test_gui_unavailable_without_connector(self):
        ctx = ToolContext(self.ws, Policy(self.ws, "full"))
        result = execute("computer_open_app", {"app": "calc"}, ctx)
        self.assertFalse(result.ok)
        self.assertIn("not enabled", result.output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
