"""Tests for the shared wire-protocol validation (sojourner.protocol).

``protocol.validate_messages`` is the single source of truth for message shape;
both the OpenAI-compatible server (``sojourner.serve``) and the web platform
(``sojourner.web.server``) must apply *exactly the same* function so a message
that is invalid for one can never silently pass through the other. These tests
lock that invariant and the normalisation behaviour in one place.
"""

from __future__ import annotations

import unittest

from sojourner import protocol
from sojourner.protocol import (
    MAX_MESSAGES,
    MAX_MESSAGE_CHARS,
    VALID_ROLES,
    validate_messages,
)


class TestSharedInvariant(unittest.TestCase):
    def test_servers_reference_the_same_function_object(self):
        # The whole point of protocol.py is that there is ONE validator. If
        # either server imports its own copy, a divergence can creep back in.
        from sojourner import serve
        from sojourner.web import server

        self.assertIs(serve.validate_messages, validate_messages)
        self.assertIs(server.validate_messages, validate_messages)

    def test_roles_match_between_servers(self):
        from sojourner import serve
        from sojourner.web import server

        self.assertEqual(protocol.VALID_ROLES, VALID_ROLES)
        # Both servers expose the shared constants rather than private copies.
        self.assertIs(server.VALID_ROLES, VALID_ROLES)


class TestValidateMessages(unittest.TestCase):
    def test_accepts_minimal_user_message(self):
        out = validate_messages([{"role": "user", "content": "hi"}])
        self.assertEqual(out, [{"role": "user", "content": "hi"}])

    def test_accepts_all_valid_roles(self):
        for role in VALID_ROLES:
            out = validate_messages([{"role": role, "content": "x"}])
            self.assertEqual(out[0]["role"], role)

    def test_accepts_none_content(self):
        # Assistant messages with tool_calls carry content=None.
        out = validate_messages([{"role": "assistant", "content": None}])
        self.assertEqual(out, [{"role": "assistant", "content": None}])

    def test_drops_unknown_keys(self):
        # Extra fields (name, tool_call_id, ...) are stripped: only role and
        # content survive normalisation. This keeps the downstream engine safe.
        out = validate_messages(
            [{"role": "tool", "content": "ok", "tool_call_id": "abc", "name": "run_shell"}]
        )
        self.assertEqual(out, [{"role": "tool", "content": "ok"}])

    def test_rejects_non_list(self):
        for bad in (None, "messages", 42, {"role": "user"}):
            with self.assertRaises(ValueError):
                validate_messages(bad)

    def test_rejects_empty_list(self):
        with self.assertRaises(ValueError):
            validate_messages([])

    def test_rejects_too_many_messages(self):
        msgs = [{"role": "user", "content": "x"}] * (MAX_MESSAGES + 1)
        with self.assertRaises(ValueError):
            validate_messages(msgs)

    def test_accepts_exactly_max_messages(self):
        msgs = [{"role": "user", "content": "x"}] * MAX_MESSAGES
        self.assertEqual(len(validate_messages(msgs)), MAX_MESSAGES)

    def test_rejects_non_dict_element(self):
        for bad in ([["not", "a", "dict"]], [None], [42], ["string"]):
            with self.assertRaises(ValueError):
                validate_messages(bad)

    def test_rejects_invalid_role(self):
        for bad_role in ("hacker", "", "system ", "SYSTEM", "developer"):
            with self.assertRaises(ValueError):
                validate_messages([{"role": bad_role, "content": "x"}])

    def test_rejects_missing_role(self):
        with self.assertRaises(ValueError):
            validate_messages([{"content": "no role"}])

    def test_rejects_non_string_content(self):
        for bad in (42, 3.14, ["arr"], {"obj": 1}, True):
            with self.assertRaises(ValueError):
                validate_messages([{"role": "user", "content": bad}])

    def test_rejects_oversized_content(self):
        with self.assertRaises(ValueError):
            validate_messages([{"role": "user", "content": "x" * (MAX_MESSAGE_CHARS + 1)}])

    def test_accepts_exactly_max_content(self):
        out = validate_messages([{"role": "user", "content": "x" * MAX_MESSAGE_CHARS}])
        self.assertEqual(len(out[0]["content"]), MAX_MESSAGE_CHARS)


if __name__ == "__main__":
    unittest.main()
