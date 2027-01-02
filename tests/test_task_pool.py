"""Offline tests for the persistent, deduplicated task pool (no GPU)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.task_pool import grow, read_pool, stats, task_key  # noqa: E402


class TaskKeyTests(unittest.TestCase):
    def test_key_is_text_based_not_id_based(self):
        self.assertEqual(task_key({"task": "same text", "id": "x"}),
                         task_key({"task": "same text", "id": "y"}))
        self.assertNotEqual(task_key({"task": "a"}), task_key({"task": "b"}))


class PoolGrowTests(unittest.TestCase):
    def test_grow_dedup_and_growth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.jsonl"
            first = grow(path, seed=42, count=8)
            self.assertEqual(first["added"], 8)
            self.assertEqual(first["duplicates"], 0)
            self.assertEqual(first["total"], 8)
            # same seed -> all duplicates, pool does not shrink
            again = grow(path, seed=42, count=8)
            self.assertEqual(again["added"], 0)
            self.assertEqual(again["duplicates"], 8)
            self.assertEqual(again["total"], 8)
            # new seed -> grows
            third = grow(path, seed=43, count=4)
            self.assertEqual(third["added"], 4)
            self.assertEqual(third["total"], 12)
            self.assertEqual(len(read_pool(path)), 12)

    def test_records_have_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.jsonl"
            grow(path, seed=7, count=5)
            for record in read_pool(path):
                self.assertTrue(all(k in record for k in
                                    ("id", "task", "checks", "builder", "difficulty")))
                self.assertTrue(record["checks"])

    def test_stats_reports_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.jsonl"
            grow(path, seed=9, count=30)
            info = stats(path)
            self.assertEqual(info["total"], 30)
            self.assertEqual(sum(info["by_difficulty"].values()), 30)
            self.assertEqual(sum(info["by_builder"].values()), 30)
            self.assertTrue(set(info["by_difficulty"]).issubset({"easy", "medium", "hard"}))

    def test_empty_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "none.jsonl"
            self.assertEqual(read_pool(path), [])
            self.assertEqual(stats(path)["total"], 0)

    def test_corrupt_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.jsonl"
            path.write_text('{"id":"ok","task":"t","checks":[]}\nNOT-JSON\n',
                            encoding="utf-8")
            self.assertEqual(len(read_pool(path)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
