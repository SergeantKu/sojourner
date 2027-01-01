"""Offline tests for the environment-verified self-evolution engine.

No torch, no GPU, no network: synthesis, verification, dedup, gating and
state persistence are all pure Python plus local subprocess checks.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.evolution import (  # noqa: E402
    EvolutionConfig, TaskSpec, append_verified, build_dataset, evolve,
    generate_specs, load_state, normalise_metrics, read_jsonl, record_key,
    replay_spec, should_promote, transcript_key, verify_specs,
)
from sojourner.native_format import render_transcript  # noqa: E402


class SynthesisTests(unittest.TestCase):
    def test_deterministic_and_unique(self):
        a = generate_specs(123, 6)
        b = generate_specs(123, 6)
        c = generate_specs(124, 6)
        self.assertEqual([s.as_dict() for s in a], [s.as_dict() for s in b])
        self.assertNotEqual([s.task for s in a], [s.task for s in c])
        self.assertEqual(len({s.id for s in a}), 6)
        self.assertTrue(all(s.checks and s.actions for s in a))

    def test_family_rotation(self):
        specs = generate_specs(7, 6)
        self.assertEqual([s.id.split("_")[0] for s in specs],
                         ["cli", "unittest", "data", "cli", "unittest", "data"])


class VerificationTests(unittest.TestCase):
    def test_all_generated_specs_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            specs = generate_specs(2027, 3)
            records, reports = verify_specs(specs, Path(tmp) / "synth")
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["passed"] for r in reports))
            for record in records:
                messages = record["messages"]
                self.assertEqual(messages[0]["role"], "system")
                self.assertEqual(messages[1]["role"], "user")
                self.assertTrue(any(m.get("tool_calls") for m in messages))
                self.assertIn("<｜tool▁calls▁begin｜>", render_transcript(messages))
                self.assertTrue(any(m.get("name") == "finish" for m in messages if m.get("role") == "tool"))

    def test_key_ignores_environment_noise(self):
        """Same task + same actions must dedup even with different tool outputs."""
        spec = generate_specs(9, 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            first, _ = replay_spec(spec, Path(tmp) / "a")
            second, _ = replay_spec(spec, Path(tmp) / "b")
        self.assertEqual(transcript_key(first), transcript_key(second))
        dirty = [dict(m) for m in first]
        for message in dirty:
            if message.get("role") == "tool":
                message["content"] = '{"ok": true, "output": "different listing"}'
        self.assertEqual(transcript_key(dirty), transcript_key(first))
        changed = [dict(m) for m in first]
        changed[1] = {**changed[1], "content": "another task"}
        self.assertNotEqual(transcript_key(changed), transcript_key(first))

    def test_verify_specs_uses_fresh_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "synthesis"
            verify_specs(generate_specs(3, 1), base)
            verify_specs(generate_specs(3, 1), base)
            runs = sorted(p.name for p in base.iterdir() if p.is_dir())
            self.assertEqual(len(runs), 2)

    def test_bad_check_fails_verification(self):
        spec = TaskSpec(id="bad", task="write a.py",
                       checks=[{"type": "file_exists", "path": "never.txt"}],
                       actions=[[("write_file", {"path": "a.py", "content": "x"})],
                                [("finish", {"summary": "done"})]])
        with tempfile.TemporaryDirectory() as tmp:
            messages, report = replay_spec(spec, Path(tmp) / "ws")
            self.assertTrue(report["tool_ok"])
            self.assertFalse(report["checks"]["ok"])
            self.assertTrue(messages)

    def test_failed_tool_call_is_caught(self):
        spec = TaskSpec(id="badtool", task="nope", checks=[],
                       actions=[[("run_shell", {"command": 'python -c "import sys; sys.exit(3)"'})]])
        with tempfile.TemporaryDirectory() as tmp:
            _, report = replay_spec(spec, Path(tmp) / "ws")
            self.assertFalse(report["tool_ok"])


class DatasetTests(unittest.TestCase):
    def test_append_dedup_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed, auto, auto2, out = (root / "seed.jsonl", root / "auto.jsonl",
                                     root / "auto2.jsonl", root / "out.jsonl")
            seed.write_text(json.dumps({"messages": [{"role": "user", "content": "u"},
                                                      {"role": "assistant", "content": "a"}]}) + "\n",
                            encoding="utf-8")
            specs = generate_specs(55, 2)
            records, _ = verify_specs(specs, root / "synth")
            self.assertEqual(append_verified(auto, records), 2)
            self.assertEqual(append_verified(auto, records), 0)  # idempotent
            self.assertEqual(len(read_jsonl(auto)), 2)
            # an independent pool of one record
            auto2.write_text(json.dumps({"messages": records[0]["messages"]}) + "\n", encoding="utf-8")
            info = build_dataset(seed, auto, out)
            self.assertEqual(info["examples"], 3)
            self.assertEqual(info["duplicates"], 0)
            info2 = build_dataset(seed, auto2, out)
            self.assertEqual(info2["examples"], 2)
            self.assertEqual(record_key(read_jsonl(auto)[0]), transcript_key(records[0]["messages"]))


class GateTests(unittest.TestCase):
    def test_normalise(self):
        m = normalise_metrics({"passed": 2, "completed": 3, "total": 4})
        self.assertEqual(m["pass_rate"], 0.5)
        self.assertEqual(m["completion_rate"], 0.75)

    def test_no_baseline_requires_a_real_pass(self):
        ok, reason = should_promote(None, {"passed": 0, "completed": 2, "total": 2})
        self.assertFalse(ok)
        self.assertIn("baseline", reason)
        self.assertTrue(should_promote(None, {"passed": 1, "completed": 2, "total": 2})[0])

    def test_promotion_rules(self):
        best = {"passed": 1, "completed": 1, "total": 4, "best_eval_loss": 0.5}
        self.assertFalse(should_promote(best, {"passed": 1, "completed": 1, "total": 4})[0])
        self.assertTrue(should_promote(best, {"passed": 2, "completed": 2, "total": 4})[0])
        self.assertTrue(should_promote(best, {"passed": 1, "completed": 3, "total": 4})[0])
        self.assertTrue(should_promote(best, {"passed": 1, "completed": 1, "total": 4,
                                              "best_eval_loss": 0.4})[0])
        self.assertFalse(should_promote(best, {"passed": 0, "completed": 0, "total": 4})[0])
        # An unmeasured baseline loss must not be "beaten" by a measured candidate loss.
        self.assertFalse(should_promote({"passed": 0, "completed": 1, "total": 2},
                                       {"passed": 0, "completed": 1, "total": 2,
                                        "best_eval_loss": 0.9})[0])
        # min_delta requires a real gain
        self.assertFalse(should_promote(best, {"passed": 2, "completed": 2, "total": 8},
                                        min_delta=0.3)[0])

    def test_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = load_state(path, "checkpoints/best")
            self.assertIsNone(state["best"])
            state["cycles"] = 3
            from sojourner.evolution import save_state
            save_state(path, state)
            self.assertEqual(load_state(path, "other")["cycles"], 3)


class DryRunTests(unittest.TestCase):
    def test_evolve_dry_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data" / "sft.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "seed"}]}) + "\n",
                encoding="utf-8")
            config = EvolutionConfig(root=root, cycles=2, dry_run=True, per_cycle=3,
                                     state_dir="state", quiet=True)
            entries = evolve(config)
            self.assertEqual(len(entries), 2)
            self.assertEqual([e["cycle"] for e in entries], [1, 2])
            self.assertEqual(entries[0]["synthesis"]["verified"], 3)
            self.assertEqual(entries[0]["synthesis"]["new_examples"], 3)
            self.assertFalse(entries[0]["decision"]["promoted"])
            self.assertEqual(len(read_jsonl(root / "data" / "auto_sft.jsonl")), 6)
            history = read_jsonl(root / "state" / "history.jsonl")
            self.assertEqual(len(history), 2)
            self.assertEqual(load_state(root / "state" / "state.json", "x")["cycles"], 0)
            self.assertTrue((root / "state" / "cycle_001" / "sft.jsonl").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
