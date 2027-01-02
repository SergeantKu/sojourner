"""Offline tests for the trimmed online-deployment builder."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_site  # noqa: E402


class BuildSiteTests(unittest.TestCase):
    def test_build_is_small_and_server_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            result = build_site.build(out)
            self.assertTrue((out / "sojourner" / "web" / "server.py").is_file())
            self.assertTrue((out / "pyproject.toml").is_file())
            self.assertTrue((out / "data" / "sft.jsonl").is_file() or
                            not (ROOT / "data" / "sft.jsonl").is_file())
            # no weights, checkpoints or cycle artifacts ever ship
            for banned in ("models", "checkpoints", "cycle_001", "__pycache__"):
                self.assertEqual(list(out.rglob(banned)), [], banned)
            self.assertLess(result["bytes"], 64 << 20)  # stays an upload-friendly size

    def test_no_data_build_omits_pool_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            build_site.build(out, include_data=False)
            self.assertFalse((out / "data" / "auto_sft.jsonl").exists())
            self.assertFalse((out / "evolution" / "state.json").exists())

    def test_build_overwrites_existing_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            out.mkdir()
            (out / "stale.txt").write_text("old", encoding="utf-8")
            build_site.build(out)  # rmtree the stale dir, then rebuild
            self.assertFalse((out / "stale.txt").exists())
            self.assertTrue((out / "pyproject.toml").is_file())

    def test_main_prints_summary_and_returns_zero(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "site")
            with mock.patch("builtins.print") as mprint:
                self.assertEqual(build_site.main(["--out", out]), 0)
            joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
            self.assertIn("files", joined)
            self.assertIn("deploy with", joined)
            self.assertTrue((Path(out) / "pyproject.toml").is_file())


if __name__ == "__main__":
    unittest.main()
