"""Offline tests for the self-play task loader (no GPU, no model).

``train/self_play.py`` can either read a fixed ``{"id","task","checks"}``
JSONL file or synthesise tasks through the evolution engine's deterministic
generator families. These tests cover the loader only; the rollout loop needs
a real checkpoint and is exercised separately.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from train.self_play import load_tasks  # noqa: E402


def _args(**kw) -> argparse.Namespace:
    base = {"synthesize": False, "tasks": str(ROOT / "data" / "selfplay_tasks.jsonl"),
            "seed": 100, "count": 8, "difficulty_weights": None}
    base.update(kw)
    return argparse.Namespace(**base)


class SelfPlayTaskLoaderTests(unittest.TestCase):
    def test_file_mode_reads_fixed_pool(self):
        tasks = load_tasks(_args())
        self.assertTrue(tasks)
        self.assertTrue(all("id" in t and "task" in t and "checks" in t for t in tasks))

    def test_synthesize_mode_reuses_generator_families(self):
        from sojourner.evolution import _BUILDER_NAMES
        tasks = load_tasks(_args(synthesize=True, seed=123, count=24))
        self.assertEqual(len(tasks), 24)
        # synthesised tasks carry the builder + difficulty rungs, and their ids
        # are drawn from the same families as `sojourner evolve`.
        self.assertTrue(all("builder" in t and "difficulty" in t for t in tasks))
        self.assertTrue(set(t["builder"] for t in tasks).issubset(set(_BUILDER_NAMES)))
        self.assertTrue(set(t["difficulty"] for t in tasks).issubset({"easy", "medium", "hard"}))
        self.assertTrue(all(t["checks"] for t in tasks))

    def test_synthesize_is_deterministic(self):
        a = load_tasks(_args(synthesize=True, seed=42, count=6))
        b = load_tasks(_args(synthesize=True, seed=42, count=6))
        self.assertEqual([t["id"] for t in a], [t["id"] for t in b])
        self.assertEqual([t["task"] for t in a], [t["task"] for t in b])
        c = load_tasks(_args(synthesize=True, seed=43, count=6))
        self.assertNotEqual([t["task"] for t in a], [t["task"] for t in c])

    def test_difficulty_weights_steer_synthesis(self):
        from collections import Counter
        hard = load_tasks(_args(synthesize=True, seed=7, count=200,
                                difficulty_weights={"easy": 1, "medium": 1, "hard": 9}))
        easy = load_tasks(_args(synthesize=True, seed=7, count=200,
                                difficulty_weights={"easy": 9, "medium": 1, "hard": 1}))
        ch = Counter(t["difficulty"] for t in hard)
        ce = Counter(t["difficulty"] for t in easy)
        self.assertGreater(ch["hard"], ce["hard"])
        self.assertGreater(ce["easy"], ch["easy"])

    def test_empty_tasks_list_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            tasks = load_tasks(_args(tasks=str(empty)))
            self.assertEqual(tasks, [])

    def test_grow_pool_persists_deduplicated_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "pool.jsonl"
            args = _args(synthesize=True, seed=123, count=12, grow_pool=str(pool))
            tasks = load_tasks(args)
            # the loader returns the synthesised records ...
            self.assertEqual(len(tasks), 12)
            # ... and also persisted them to the growing pool.
            self.assertTrue(pool.is_file())
            from sojourner.task_pool import read_pool
            persisted = read_pool(pool)
            self.assertEqual(len(persisted), 12)
            self.assertTrue(all("builder" in t and "difficulty" in t for t in persisted))

    def test_grow_pool_dedupes_on_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "pool.jsonl"
            args = _args(synthesize=True, seed=123, count=8, grow_pool=str(pool))
            load_tasks(args)
            from sojourner.task_pool import read_pool
            first_total = len(read_pool(pool))
            # Same seed -> same tasks -> all duplicates on the second grow.
            load_tasks(args)
            self.assertEqual(len(read_pool(pool)), first_total)


class SelfPlayMainTests(unittest.TestCase):
    """The self-play entry point's early-exit branches (no model load).

    ``main()`` validates ``--difficulty-weights`` JSON and rejects an empty
    task set *before* loading a checkpoint, so those error paths are
    verifiable offline by driving ``sys.argv``.
    """

    def _run_main(self, argv):
        from unittest import mock
        from train import self_play
        import sys as _sys
        with mock.patch.object(_sys, "argv", ["self_play.py"] + argv):
            return self_play.main()

    def test_invalid_difficulty_weights_json_returns_two(self):
        code = self._run_main(["--local-model", "m",
                               "--difficulty-weights", "{not json"])
        self.assertEqual(code, 2)

    def test_empty_tasks_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            code = self._run_main(["--local-model", "m", "--tasks", str(empty)])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
