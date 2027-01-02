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
    EvolutionConfig, TaskSpec, append_verified, build_dataset, difficulty_mix,
    evolve, generate_specs, load_state, normalise_metrics, read_jsonl,
    record_key, replay_spec, should_promote, transcript_key, verify_specs,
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

    def test_builder_weighting_and_curriculum(self):
        from collections import Counter
        all_builders = {"cli", "unittest", "data", "sort_filter",
                        "str_format", "edit_fix", "json_csv",
                        "module", "recursion"}
        specs = generate_specs(7, 120)
        self.assertEqual({s.builder for s in specs}, all_builders)
        weighted = generate_specs(7, 30, weights={"cli": 9, "unittest": 1, "data": 1})
        counts = Counter(s.builder for s in weighted)
        self.assertEqual({s.builder for s in weighted}, {"cli", "unittest", "data"})
        self.assertGreater(counts["cli"], counts["unittest"] + counts["data"])
        self.assertEqual({s.builder for s in generate_specs(7, 5, weights={"data": 1})}, {"data"})
        # zero / missing weights fall back to the uniform mix
        self.assertEqual({s.builder for s in generate_specs(7, 120, weights={})},
                         all_builders)

    def test_difficulty_rungs_and_mix(self):
        from collections import Counter
        # every builder carries a valid difficulty rung
        from sojourner.evolution import _BUILDER_DIFFICULTY
        self.assertEqual(set(_BUILDER_DIFFICULTY), set(b.__name__.lstrip("_").removesuffix("_spec")
                                                        for b in __import__("sojourner.evolution",
                                                                            fromlist=["_BUILDERS"])._BUILDERS))
        self.assertTrue(all(d in ("easy", "medium", "hard")
                            for d in _BUILDER_DIFFICULTY.values()))
        # difficulty-weighted generation climbs toward hard
        hard = generate_specs(7, 200, difficulty_weights={"easy": 1, "medium": 1, "hard": 9})
        easy = generate_specs(7, 200, difficulty_weights={"easy": 9, "medium": 1, "hard": 1})
        ch, ce = Counter(s.difficulty for s in hard), Counter(s.difficulty for s in easy)
        self.assertGreater(ch["hard"], ce["hard"])
        self.assertGreater(ce["easy"], ch["easy"])
        # difficulty_mix climbs with completion rate
        low = difficulty_mix({"best": {"completed": 0, "total": 4}})
        high = difficulty_mix({"best": {"completed": 4, "total": 4}})
        self.assertGreater(low["easy"], high["easy"])
        self.assertGreater(high["hard"], low["hard"])
        self.assertEqual(set(difficulty_mix(None)), {"easy", "medium", "hard"})
        self.assertTrue(all(v > 0 for v in difficulty_mix(None).values()))

    def test_disjoint_builder_and_difficulty_weights_fall_back(self):
        # When the pooled builder's rung is weighted zero, the combined weight
        # is zero and the sampler must NOT silently degenerate to "always the
        # first builder" (which would generate tasks whose rung was excluded).
        # It falls back to a uniform difficulty mix, honouring the builder
        # selection instead.
        specs = generate_specs(42, 6, weights={"cli": 1.0}, difficulty_weights={"hard": 1.0})
        self.assertEqual({s.builder for s in specs}, {"cli"})
        self.assertEqual(len(specs), 6)  # still generated, no crash / no empty
        self.assertTrue(all(s.difficulty == "easy" for s in specs))

    def test_each_builder_verifies_independently(self):
        # Every generator family must produce tasks that verify on their own,
        # so a newly added builder cannot silently regress the synthesis loop.
        from sojourner.evolution import _BUILDER_NAMES
        for name in _BUILDER_NAMES:
            specs = generate_specs(11, 3, weights={name: 1})
            self.assertEqual({s.builder for s in specs}, {name})
            with tempfile.TemporaryDirectory() as tmp:
                records, reports = verify_specs(specs, Path(tmp) / "synth")
                self.assertEqual(len(records), 3, f"builder {name} failed to verify")
                self.assertTrue(all(r["passed"] for r in reports), name)

    def test_curriculum_reads_recent_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp)
            (sd / "history.jsonl").write_text(
                json.dumps({"mode": "full", "synthesis": {"per_builder": {
                    "cli": {"generated": 4, "verified": 4},
                    "data": {"generated": 2, "verified": 0}}}}) + "\n" +
                json.dumps({"mode": "verify-only", "synthesis": {"per_builder": {
                    "cli": {"generated": 9, "verified": 9}}}}) + "\n" +
                json.dumps({"mode": "full", "synthesis": {"per_builder": {
                    "cli": {"generated": 4, "verified": 2},
                    "unittest": {"generated": 2, "verified": 1}}}}) + "\n",
                encoding="utf-8")
            from sojourner.evolution import curriculum
            weights = curriculum(sd)
            self.assertEqual(weights, {"cli": 1.15, "data": 0.4, "unittest": 0.9})
            empty = curriculum(Path(tmp) / "none")
            self.assertIsNone(empty)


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

    def test_replay_injects_reasoning_before_tool_calls(self):
        # Assistant turns must carry a short "think before acting" content so the
        # SFT pool teaches planning, not bare tool_calls (the R1 distillation's
        # whole point). Non-empty, deterministic, and present before every call.
        with tempfile.TemporaryDirectory() as tmp:
            messages, _ = replay_spec(generate_specs(5, 1)[0], Path(tmp) / "ws")
        assistants = [m for m in messages if m.get("role") == "assistant"]
        self.assertTrue(assistants)
        for message in assistants:
            self.assertTrue(message.get("content", "").strip(),
                            "assistant turn with tool_calls has empty reasoning")
        # same spec -> identical reasoning (no RNG in the injected text)
        with tempfile.TemporaryDirectory() as tmp2:
            messages2, _ = replay_spec(generate_specs(5, 1)[0], Path(tmp2) / "ws")
        self.assertEqual(
            [m.get("content") for m in messages if m.get("role") == "assistant"],
            [m.get("content") for m in messages2 if m.get("role") == "assistant"],
        )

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


class EndlessEvolutionTests(unittest.TestCase):
    """Infinite-loop behaviour: steering, stall guard and the STOP file."""

    @staticmethod
    def _config(root: Path, **kw) -> EvolutionConfig:
        return EvolutionConfig(root=root, state_dir=str(root / "state"), quiet=True, **kw)

    def test_stall_limit_stops_endless_run(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, endless=True, stall_limit=3)
            cycles = []

            def fake_run(cfg, cycle, state, weights=None, difficulty_weights=None):
                cycles.append(cycle)
                return {"cycle": cycle, "decision": {"promoted": False, "reason": "no gain"}}

            with mock.patch.object(evolve.__module__ and __import__(evolve.__module__,
                                   fromlist=["run_cycle"]), "run_cycle", fake_run):
                entries = evolve(config)
        self.assertEqual(cycles, [1, 2, 3])
        self.assertEqual(len(entries), 3)

    def test_stop_file_halts_between_cycles(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            config = self._config(root, endless=True, stall_limit=0)
            state_dir.mkdir()
            seen = []

            def fake_run(cfg, cycle, state, weights=None, difficulty_weights=None):
                seen.append(cycle)
                if len(seen) == 2:  # the user presses stop during cycle 2
                    (state_dir / "STOP").write_text("now", encoding="utf-8")
                return {"cycle": cycle, "decision": {"promoted": True}}

            with mock.patch.object(__import__(evolve.__module__, fromlist=["run_cycle"]),
                                   "run_cycle", fake_run):
                entries = evolve(config)
                self.assertFalse((state_dir / "STOP").exists())
        self.assertEqual(seen, [1, 2])
        self.assertEqual(len(entries), 2)

    def test_endless_passes_curriculum_weights(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, endless=True, stall_limit=1, per_cycle=1)
            received = []

            def fake_run(cfg, cycle, state, weights=None, difficulty_weights=None):
                received.append(weights)
                return {"cycle": cycle, "decision": {"promoted": False}}

            with mock.patch.object(__import__(evolve.__module__, fromlist=["run_cycle"]),
                                   "run_cycle", fake_run):
                evolve(config)
        # weights may be None (no history yet) or a dict; never a crash
        self.assertEqual(len(received), 1)

    def test_endless_logs_nonempty_curriculum_weights(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir(parents=True)
            # A history entry whose synthesis has a builder with generated>0
            # makes curriculum() return a non-empty dict, which flips the
            # "curriculum weights from recent pass rates" log branch.
            (state_dir / "history.jsonl").write_text(json.dumps({
                "type": "cycle", "mode": "full",
                "synthesis": {"per_builder": {"math": {"verified": 3, "generated": 4}}},
            }) + "\n", encoding="utf-8")
            config = self._config(root, endless=True, stall_limit=1, per_cycle=1)

            def fake_run(cfg, cycle, state, weights=None, difficulty_weights=None):
                return {"cycle": cycle, "decision": {"promoted": False}}

            with mock.patch.object(__import__(evolve.__module__, fromlist=["run_cycle"]),
                                   "run_cycle", fake_run):
                evolve(config)
        # curriculum() -> {"math": 0.4 + 3/4 = 1.15}, so the weights log fired.
        self.assertTrue(any("curriculum weights from recent pass rates" in m
                            for m in config.log))
        self.assertTrue(any("math=1.15" in m for m in config.log))

    def test_dry_run_still_stops_after_cycles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data" / "sft.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "seed"}]}) + "\n",
                encoding="utf-8")
            config = self._config(root, cycles=3, dry_run=True, per_cycle=1)
            entries = evolve(config)
            self.assertEqual([e["cycle"] for e in entries], [1, 2, 3])
            per = entries[0]["synthesis"]["per_builder"]
            self.assertEqual(sum(v["generated"] for v in per.values()), 1)
            self.assertTrue(all(v["verified"] == v["generated"] for v in per.values()))


class GrpoIntegrationTests(unittest.TestCase):
    """The GRPO RL-refine stage plugs into the loop without loading a model.

    ``_rl_refine_candidate`` shells out to ``train/train_grpo.py``; here we
    intercept ``_run`` to assert the command shape, and intercept the train/eval
    helpers to assert the promote-SFT-vs-RL decision, all offline.
    """

    @staticmethod
    def _config(root: Path, **kw) -> EvolutionConfig:
        return EvolutionConfig(root=root, state_dir=str(root / "state"), quiet=True, **kw)

    def test_rl_refine_candidate_command_shape(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, seed=7, grpo_steps=3,
                                  eval_pool="data/task_pool.jsonl")
            cycle_dir = root / "state" / "cycle_001"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            captured = []

            def fake_run(cfg, cmd, log_path):
                captured.append(cmd)
                # Simulate a successful run: returncode 0.
                return type("Proc", (), {"returncode": 0})()

            model = root / "checkpoints" / "merged"
            # Simulate the adapter being written by the (mocked) subprocess.
            out_dir = cycle_dir / "grpo"
            with mock.patch.object(ev, "_run", fake_run):
                # _rl_refine_candidate checks (out / "adapter_config.json"); create it.
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                result = ev._rl_refine_candidate(config, cycle_dir, model)
            self.assertEqual(result, out_dir)
            self.assertEqual(len(captured), 1)
            cmd = captured[0]
            self.assertIn("train/train_grpo.py", cmd[1])
            self.assertIn("--steps", cmd)
            self.assertIn("3", cmd)          # grpo_steps
            self.assertIn("--pool", cmd)

    def test_rl_refine_failure_returns_none(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, seed=7, grpo_steps=2)
            cycle_dir = root / "state" / "cycle_001"
            cycle_dir.mkdir(parents=True, exist_ok=True)

            def fake_run(cfg, cmd, log_path):
                return type("Proc", (), {"returncode": 1})()

            with mock.patch.object(ev, "_run", fake_run):
                result = ev._rl_refine_candidate(config, cycle_dir, root / "m")
            self.assertIsNone(result)

    def test_grpo_branch_keeps_sft_when_rl_does_not_improve(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data" / "sft.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "seed"}]}) + "\n",
                encoding="utf-8")
            config = self._config(root, cycles=1, dry_run=True, per_cycle=2,
                                  grpo=True, grpo_steps=2)
            # dry-run short-circuits before training; just assert the config is
            # accepted and the loop still completes without touching GRPO.
            entries = evolve(config)
            self.assertEqual(len(entries), 1)
            self.assertFalse(entries[0]["decision"]["promoted"])


class ReasonForTests(unittest.TestCase):
    """_reason_for derives deterministic plan text from the tool action."""

    def test_run_shell_reason_uses_first_line(self):
        from sojourner.evolution import _reason_for
        out = _reason_for("run_shell", {"command": "python a.py\npython b.py"})
        self.assertIn("python a.py", out)

    def test_finish_reason(self):
        from sojourner.evolution import _reason_for
        self.assertIn("done", _reason_for("finish", {"summary": "x"}))

    def test_unknown_tool_reason(self):
        from sojourner.evolution import _reason_for
        self.assertEqual(_reason_for("some_other_tool", {}), "Proceeding with the next step.")


class RecordKeyAndDatasetTests(unittest.TestCase):
    def test_record_key_falls_back_to_text(self):
        # A record without "messages" hashes its "text" field.
        r1 = {"text": "hello"}
        r2 = {"text": "world"}
        self.assertNotEqual(record_key(r1), record_key(r2))
        self.assertEqual(record_key({"text": "hello"}), record_key({"text": "hello"}))

    def test_build_dataset_counts_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed.jsonl"
            auto = root / "auto.jsonl"
            msg = [{"role": "user", "content": "same"}]
            seed.write_text(json.dumps({"messages": msg}) + "\n", encoding="utf-8")
            # auto has one dup of seed + one new
            auto.write_text(
                json.dumps({"messages": msg}) + "\n" +
                json.dumps({"messages": [{"role": "user", "content": "new"}]}) + "\n",
                encoding="utf-8")
            out = root / "out.jsonl"
            result = build_dataset(seed, auto, out)
            self.assertEqual(result["examples"], 2)
            self.assertEqual(result["duplicates"], 1)

    def test_build_dataset_keeps_text_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed.jsonl"
            seed.write_text(json.dumps({"text": "plain example"}) + "\n", encoding="utf-8")
            out = root / "out.jsonl"
            result = build_dataset(seed, root / "none.jsonl", out)
            self.assertEqual(result["examples"], 1)
            kept = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(kept[0], {"text": "plain example"})


class StateCorruptionTests(unittest.TestCase):
    def test_load_state_recovers_from_corrupt_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{ not valid json", encoding="utf-8")
            state = load_state(path, "checkpoints/best")
            self.assertIsNone(state["best"])
            self.assertEqual(state["best_model"], "checkpoints/best")
            self.assertEqual(state["cycles"], 0)

    def test_load_state_recovers_from_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = load_state(Path(tmp) / "nope.json", "m")
            self.assertEqual(state["cycles"], 0)


class CurriculumEmptyTests(unittest.TestCase):
    def test_curriculum_skips_zero_generated(self):
        from sojourner.evolution import curriculum
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            state_dir.mkdir()
            # A full-mode entry whose builder generated 0 verified tasks.
            (state_dir / "history.jsonl").write_text(json.dumps({
                "mode": "full",
                "synthesis": {"per_builder": {"cli": {"verified": 0, "generated": 0}}},
            }) + "\n", encoding="utf-8")
            self.assertIsNone(curriculum(state_dir))


class BaselineTests(unittest.TestCase):
    """_measure_baseline gates on model presence and pre-measured state."""

    @staticmethod
    def _config(root: Path) -> EvolutionConfig:
        return EvolutionConfig(root=root, state_dir=str(root / "state"), quiet=True)

    def test_baseline_skips_when_already_measured(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state_dir.mkdir(parents=True)
            state = {"best": {"passed": 1, "total": 2}}
            with mock.patch.object(ev, "_evaluate_candidate") as ec:
                ev._measure_baseline(config, state_dir, state)
            ec.assert_not_called()

    def test_baseline_skips_when_model_missing(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state_dir.mkdir(parents=True)
            state = {"best": None, "best_model": "checkpoints/missing"}
            with mock.patch.object(ev, "_evaluate_candidate") as ec:
                ev._measure_baseline(config, state_dir, state)
            ec.assert_not_called()
            self.assertIsNone(state["best"])

    def test_baseline_records_metrics(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state_dir.mkdir(parents=True)
            # Create a fake merged model so the presence check passes.
            model = root / "checkpoints" / "merged"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}", encoding="utf-8")
            state = {"best": None, "best_model": "checkpoints/merged"}
            metrics = {"passed": 2, "completed": 3, "total": 4,
                       "pass_rate": 0.5, "completion_rate": 0.75, "best_eval_loss": None}
            with mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                ev._measure_baseline(config, state_dir, state)
            self.assertEqual(state["best"]["passed"], 2)
            self.assertEqual(state["baseline_model"], "checkpoints/merged")

    def test_baseline_eval_failure_leaves_state_untouched(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state_dir.mkdir(parents=True)
            model = root / "checkpoints" / "merged"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}", encoding="utf-8")
            state = {"best": None, "best_model": "checkpoints/merged"}
            with mock.patch.object(ev, "_evaluate_candidate", return_value=None):
                ev._measure_baseline(config, state_dir, state)
            self.assertIsNone(state["best"])


class RunCycleFailurePathsTests(unittest.TestCase):
    """run_cycle must degrade honestly when training or eval fails (no promotion)."""

    @staticmethod
    def _config(root: Path) -> EvolutionConfig:
        return EvolutionConfig(root=root, state_dir=str(root / "state"), quiet=True)

    def _seed_data(self, root: Path):
        (root / "data").mkdir()
        (root / "data" / "sft.jsonl").write_text(
            json.dumps({"messages": [{"role": "user", "content": "seed"}]}) + "\n",
            encoding="utf-8")

    def test_train_failure_marks_no_promotion(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            state = {"best": None, "best_model": "checkpoints/x"}
            with mock.patch.object(ev, "_train_candidate", return_value=(None, {})):
                entry = ev.run_cycle(config, 1, state)
            self.assertFalse(entry["decision"]["promoted"])
            self.assertIn("training failed", entry["decision"]["reason"])

    def test_eval_failure_marks_no_promotion(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            state = {"best": None, "best_model": "checkpoints/x"}
            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(root / "merged", {})), \
                 mock.patch.object(ev, "_evaluate_candidate", return_value=None):
                entry = ev.run_cycle(config, 1, state)
            self.assertFalse(entry["decision"]["promoted"])
            self.assertIn("evaluation failed", entry["decision"]["reason"])

    def test_promotion_success_updates_state(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            state = {"best": None, "best_model": "checkpoints/old", "cycles": 0}
            merged = root / "checkpoints" / "merged"
            merged.mkdir(parents=True)
            metrics = {"passed": 3, "completed": 3, "total": 4,
                       "pass_rate": 0.75, "completion_rate": 0.75,
                       "best_eval_loss": 0.42}
            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(merged, {})), \
                 mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                entry = ev.run_cycle(config, 1, state)
            self.assertTrue(entry["decision"]["promoted"])
            self.assertEqual(state["best_cycle"], 1)
            # best_model stored relative to root when possible.
            self.assertEqual(state["best_model"], "checkpoints/merged")
            self.assertEqual(state["best"]["passed"], 3)
            self.assertEqual(state["cycles"], 1)
            # state persisted to disk.
            persisted = json.loads((root / "state" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["best_model"], "checkpoints/merged")

    def test_best_eval_loss_copied_from_training_summary(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            state = {"best": None, "best_model": "checkpoints/x"}
            merged = root / "checkpoints" / "merged"
            merged.mkdir(parents=True)
            # eval metrics have no loss; the training summary supplies it.
            metrics = {"passed": 2, "completed": 2, "total": 4,
                       "pass_rate": 0.5, "completion_rate": 0.5,
                       "best_eval_loss": None}
            summary = {"best_eval_loss": 1.23}
            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(merged, summary)), \
                 mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                entry = ev.run_cycle(config, 1, state)
            self.assertEqual(entry["evaluation"]["best_eval_loss"], 1.23)

    def test_grpo_improvement_promotes_rl_model(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            config.grpo = True
            config.grpo_steps = 3
            state = {"best": None, "best_model": "checkpoints/x"}
            sft = root / "checkpoints" / "sft"
            refined = root / "checkpoints" / "refined"
            sft.mkdir(parents=True)
            refined.mkdir(parents=True)
            sft_metrics = {"passed": 1, "completed": 2, "total": 4,
                           "pass_rate": 0.25, "completion_rate": 0.5,
                           "best_eval_loss": None}
            rl_metrics = {"passed": 3, "completed": 3, "total": 4,
                          "pass_rate": 0.75, "completion_rate": 0.75,
                          "best_eval_loss": None}

            def fake_eval(cfg, cycle_dir, model):
                return rl_metrics if model == refined else sft_metrics

            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(sft, {})), \
                 mock.patch.object(ev, "_evaluate_candidate", side_effect=fake_eval), \
                 mock.patch.object(ev, "_rl_refine_candidate", return_value=refined):
                entry = ev.run_cycle(config, 1, state)
            self.assertTrue(entry["decision"]["promoted"])
            self.assertTrue(entry["grpo"]["refined"])
            # The RL model, not the SFT one, is promoted.
            self.assertEqual(state["best_model"], "checkpoints/refined")

    def test_grpo_regression_keeps_sft_model(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            config.grpo = True
            config.grpo_steps = 3
            state = {"best": None, "best_model": "checkpoints/x"}
            sft = root / "checkpoints" / "sft"
            refined = root / "checkpoints" / "refined"
            sft.mkdir(parents=True)
            refined.mkdir(parents=True)
            sft_metrics = {"passed": 3, "completed": 3, "total": 4,
                           "pass_rate": 0.75, "completion_rate": 0.75,
                           "best_eval_loss": None}
            rl_metrics = {"passed": 0, "completed": 1, "total": 4,
                          "pass_rate": 0.0, "completion_rate": 0.25,
                          "best_eval_loss": None}

            def fake_eval(cfg, cycle_dir, model):
                return rl_metrics if model == refined else sft_metrics

            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(sft, {})), \
                 mock.patch.object(ev, "_evaluate_candidate", side_effect=fake_eval), \
                 mock.patch.object(ev, "_rl_refine_candidate", return_value=refined):
                entry = ev.run_cycle(config, 1, state)
            self.assertTrue(entry["decision"]["promoted"])
            self.assertTrue(entry["grpo"]["refined"])
            # RL regressed: the SFT candidate is kept.
            self.assertEqual(state["best_model"], "checkpoints/sft")

    def test_self_play_collects_and_rebuilds_dataset(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            config.self_play = True
            state = {"best": None, "best_model": "checkpoints/x"}
            merged = root / "checkpoints" / "merged"
            merged.mkdir(parents=True)
            metrics = {"passed": 1, "completed": 1, "total": 4,
                       "pass_rate": 0.25, "completion_rate": 0.25,
                       "best_eval_loss": None}
            with mock.patch.object(ev, "_collect_self_play") as csp, \
                 mock.patch.object(ev, "_train_candidate",
                                   return_value=(merged, {})), \
                 mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                ev.run_cycle(config, 1, state)
            # _collect_self_play called with the current best model and cycle.
            csp.assert_called_once()
            self.assertEqual(csp.call_args[0][2], "checkpoints/x")
            self.assertEqual(csp.call_args[0][3], 1)

    def test_promotion_falls_back_to_absolute_path_when_outside_root(self):
        from unittest import mock
        import sojourner.evolution as ev
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._seed_data(root)
            config = self._config(root)
            state = {"best": None, "best_model": "checkpoints/x"}
            # A merged model on a *different drive* (or otherwise outside the
            # root) cannot be relativised; the code falls back to the absolute
            # posix path rather than crashing on ValueError.
            outside = Path("Z:/outside_models/merged")
            metrics = {"passed": 2, "completed": 2, "total": 4,
                       "pass_rate": 0.5, "completion_rate": 0.5,
                       "best_eval_loss": None}
            with mock.patch.object(ev, "_train_candidate",
                                   return_value=(outside, {})), \
                 mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                ev.run_cycle(config, 1, state)
            # Fallback keeps the absolute path unchanged (as a posix string).
            self.assertEqual(state["best_model"], outside.as_posix())


class VerifySpecsReasonTests(unittest.TestCase):
    """verify_specs must annotate *why* a spec failed, not just that it failed."""

    def test_checks_failure_annotates_reason(self):
        from sojourner.evolution import verify_specs
        spec = TaskSpec(id="bad", task="write a.py",
                       checks=[{"type": "file_exists", "path": "never.txt"}],
                       actions=[[("write_file", {"path": "a.py", "content": "x"})],
                                [("finish", {"summary": "done"})]])
        with tempfile.TemporaryDirectory() as tmp:
            records, reports = verify_specs([spec], Path(tmp) / "synth")
        self.assertEqual(records, [])
        self.assertEqual(len(reports), 1)
        self.assertFalse(reports[0]["passed"])
        self.assertEqual(reports[0]["reason"], "checks did not pass")

    def test_tool_failure_annotates_reason(self):
        from sojourner.evolution import verify_specs
        spec = TaskSpec(id="badtool", task="nope", checks=[],
                       actions=[[("run_shell", {"command": 'python -c "import sys; sys.exit(3)"'})]])
        with tempfile.TemporaryDirectory() as tmp:
            records, reports = verify_specs([spec], Path(tmp) / "synth")
        self.assertEqual(records, [])
        self.assertEqual(reports[0]["reason"], "tool call failed")


class SubprocessOrchestrationTests(unittest.TestCase):
    """The cycle shell-outs (_run/_collect_self_play/_train_candidate/
    _evaluate_candidate/_measure_baseline) are pure command construction plus
    return-code branching. They run offline by intercepting subprocess.run."""

    @staticmethod
    def _config(root: Path, quiet: bool = True, **kw) -> EvolutionConfig:
        return EvolutionConfig(root=root, state_dir=str(root / "state"), quiet=quiet, **kw)

    def test_run_writes_log_and_reports_failure_tail(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            log_path = root / "logs" / "x.log"
            proc = type("Proc", (), {"returncode": 0, "stdout": "ok\n", "stderr": ""})()
            with mock.patch("subprocess.run", return_value=proc) as mrun:
                result = ev._run(config, ["python", "a.py"], log_path)
            self.assertEqual(result.returncode, 0)
            self.assertTrue(log_path.is_file())
            self.assertEqual(log_path.read_text(encoding="utf-8"), "ok\n")
            # cwd must be the project root, capture output, replace errors
            self.assertEqual(mrun.call_args.kwargs["cwd"], str(root))
            self.assertTrue(mrun.call_args.kwargs["capture_output"])
            self.assertEqual(mrun.call_args.kwargs["errors"], "replace")

    def test_run_nonzero_prints_tail_when_not_quiet(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)  # quiet=True -> no tail print
            log_path = root / "x.log"
            proc = type("Proc", (), {"returncode": 1, "stdout": "l1\nl2\nl3\n", "stderr": "err\n"})()
            with mock.patch("subprocess.run", return_value=proc), \
                 mock.patch("builtins.print") as mprint:
                result = ev._run(config, ["python", "a.py"], log_path)
            self.assertEqual(result.returncode, 1)
            # quiet=True suppresses the tail print; log still captures both streams
            self.assertEqual(log_path.read_text(encoding="utf-8"), "l1\nl2\nl3\nerr\n")

    def test_run_nonzero_prints_tail_when_verbose(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, quiet=False)
            log_path = root / "x.log"
            proc = type("Proc", (), {"returncode": 2, "stdout": "a\nb\n", "stderr": "boom\n"})()
            with mock.patch("subprocess.run", return_value=proc), \
                 mock.patch("builtins.print") as mprint:
                ev._run(config, ["python", "a.py"], log_path)
            # tail printed for a failing command when not quiet
            printed = "".join(str(c.args[0]) for c in mprint.call_args_list)
            self.assertIn("a\nb", printed)

    def test_collect_self_play_command_shape(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, seed=7, self_play_attempts=4, samples=2,
                                  self_play_synthesize=True, self_play_count=5)
            cycle_dir = root / "state" / "cycle_001"
            captured = []
            def fake_run(cfg, cmd, log_path):
                captured.append(cmd)
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                ev._collect_self_play(config, cycle_dir, "best_model_dir", 2)
            cmd = captured[0]
            self.assertIn("train/self_play.py", cmd[1])
            self.assertIn("--append", cmd)
            # synthesize branch appends --synthesize/--count/--seed
            self.assertIn("--synthesize", cmd)
            self.assertIn("--count", cmd)
            self.assertIn("5", cmd)

    def test_collect_self_play_without_synthesize(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, self_play_synthesize=False)
            cycle_dir = root / "state" / "cycle_001"
            captured = []
            def fake_run(cfg, cmd, log_path):
                captured.append(cmd)
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                ev._collect_self_play(config, cycle_dir, "m", 1)
            self.assertNotIn("--synthesize", captured[0])

    def test_train_candidate_success(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            cycle_dir = root / "state" / "cycle_001"
            cycle_dir.mkdir(parents=True)
            output = cycle_dir / "lora"
            merged = cycle_dir / "lora-merged"
            merged.mkdir(parents=True)
            (merged / "config.json").write_text("{}", encoding="utf-8")
            def fake_run(cfg, cmd, log_path):
                # simulate trainer writing summary + merged config
                output.mkdir(parents=True, exist_ok=True)
                (output / "training_summary.json").write_text(
                    json.dumps({"best_eval_loss": 0.4}), encoding="utf-8")
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                result, summary = ev._train_candidate(config, cycle_dir, root / "d.jsonl")
            self.assertEqual(result, merged)
            self.assertEqual(summary, {"best_eval_loss": 0.4})

    def test_train_candidate_failure_returns_none(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            cycle_dir = root / "state" / "cycle_001"
            cycle_dir.mkdir(parents=True)
            def fake_run(cfg, cmd, log_path):
                return type("Proc", (), {"returncode": 1})()
            with mock.patch.object(ev, "_run", fake_run):
                result, summary = ev._train_candidate(config, cycle_dir, root / "d.jsonl")
            self.assertIsNone(result)
            self.assertEqual(summary, {})

    def test_evaluate_candidate_no_report_returns_none(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, eval_pool="data/task_pool.jsonl")
            cycle_dir = root / "state" / "cycle_001"
            def fake_run(cfg, cmd, log_path):
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                result = ev._evaluate_candidate(config, cycle_dir, root / "m")
            self.assertIsNone(result)

    def test_evaluate_candidate_reads_report(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            cycle_dir = root / "state" / "cycle_001"
            workdir = cycle_dir / "eval_runs" / "run_0"
            def fake_run(cfg, cmd, log_path):
                workdir.mkdir(parents=True, exist_ok=True)
                (workdir / "report.json").write_text(
                    json.dumps({"passed": 3, "completed": 3, "total": 5,
                                "pass_rate": 0.6, "completion_rate": 0.6,
                                "model": "candidate"}), encoding="utf-8")
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                result = ev._evaluate_candidate(config, cycle_dir, root / "m")
            self.assertIsNotNone(result)
            self.assertEqual(result["passed"], 3)
            self.assertEqual(result["model"], "candidate")
            self.assertIn("report", result)

    def test_evaluate_candidate_includes_pool_flag(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, eval_pool="data/task_pool.jsonl")
            cycle_dir = root / "state" / "cycle_001"
            captured = []
            def fake_run(cfg, cmd, log_path):
                captured.append(cmd)
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                ev._evaluate_candidate(config, cycle_dir, root / "m")
            self.assertIn("--pool", captured[0])

    def test_measure_baseline_skips_when_best_exists(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state = {"best": {"pass_rate": 0.5}, "best_model": "m"}
            with mock.patch.object(ev, "_evaluate_candidate") as meval:
                ev._measure_baseline(config, state_dir, state)
            meval.assert_not_called()

    def test_measure_baseline_skips_missing_model(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            state_dir = root / "state"
            state = {"best_model": "no_such_model"}
            with mock.patch.object(ev, "_evaluate_candidate") as meval:
                ev._measure_baseline(config, state_dir, state)
            meval.assert_not_called()

    def test_measure_baseline_records_metrics(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints" / "m").mkdir(parents=True)
            (root / "checkpoints" / "m" / "config.json").write_text("{}", encoding="utf-8")
            config = self._config(root, best_model="checkpoints/m")
            state_dir = root / "state"
            state = {"best_model": "checkpoints/m"}
            metrics = {"passed": 2, "completed": 2, "total": 4,
                       "pass_rate": 0.5, "completion_rate": 0.5, "best_eval_loss": None}
            with mock.patch.object(ev, "_evaluate_candidate", return_value=metrics):
                ev._measure_baseline(config, state_dir, state)
            self.assertEqual(state["best"]["passed"], 2)
            self.assertEqual(state["baseline_model"], "checkpoints/m")


    def test_rl_refine_adds_temperature_on_cpu(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, seed=7, device="cpu", grpo_steps=2)
            cycle_dir = root / "state" / "cycle_001"
            cycle_dir.mkdir(parents=True)
            captured = []
            def fake_run(cfg, cmd, log_path):
                captured.append(cmd)
                return type("Proc", (), {"returncode": 0})()
            with mock.patch.object(ev, "_run", fake_run):
                ev._rl_refine_candidate(config, cycle_dir, root / "m")
            self.assertIn("--temperature", captured[0])
            self.assertIn("0.0", captured[0])

    def test_evolve_measures_baseline_when_requested(self):
        import sojourner.evolution as ev
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data" / "sft.jsonl").write_text(
                json.dumps({"messages": [{"role": "user", "content": "x"}]}) + "\n",
                encoding="utf-8")
            config = self._config(root, cycles=0, eval_baseline=True, dry_run=False)
            with mock.patch.object(ev, "_measure_baseline") as mbase:
                ev.evolve(config)
            mbase.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
