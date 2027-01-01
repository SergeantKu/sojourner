"""Offline tests for the standard-library icon and .lnk generators."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "desktop"))

import make_icon  # noqa: E402
import make_shortcut  # noqa: E402


class IconTests(unittest.TestCase):
    def test_ico_container(self):
        data = make_icon.build_ico()
        reserved, kind, count = struct.unpack_from("<HHH", data, 0)
        self.assertEqual((reserved, kind, count), (0, 1, 2))
        entry = struct.unpack_from("<BBBBHHII", data, 6)
        self.assertEqual((entry[0], entry[1], entry[5]), (64, 64, 32))
        self.assertEqual(data[entry[7]:entry[7] + 8], b"\x89PNG\r\n\x1a\n")
        self.assertTrue((ROOT / "desktop" / "sojourner.ico").is_file())


class ShortcutTests(unittest.TestCase):
    def test_lnk_roundtrip(self):
        target = r"C:\Python\python.exe"
        workdir = r"C:\sojourner"
        args = "-m sojourner.cli launch --port 8765"
        icon = r"C:\sojourner\desktop\sojourner.ico"
        blob = make_shortcut.build_lnk(target, workdir, args, icon)
        self.assertEqual(struct.unpack_from("<I", blob, 0)[0], 0x4C)
        self.assertEqual(blob[4:20], bytes.fromhex("0114020000000000c000000000000046"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.lnk"
            path.write_bytes(blob)
            parsed = make_shortcut.parse_lnk(path)
        self.assertEqual(parsed["target"], target)
        self.assertEqual(parsed["working_dir"], workdir)
        self.assertEqual(parsed["arguments"], args)
        self.assertEqual(parsed["icon"], icon)
        self.assertGreater(parsed["id_list_bytes"], 0)

    def test_id_list_starts_with_my_computer_and_drive(self):
        body = make_shortcut._target_id_list(r"C:\Python\python.exe")
        size = struct.unpack_from("<H", body, 0)[0]
        self.assertEqual(size, len(body) - 2)
        first = struct.unpack_from("<H", body, 2)[0]
        self.assertEqual(body[4:4 + first - 2], make_shortcut.ROOT_MY_COMPUTER)
        second = struct.unpack_from("<H", body, 2 + first)[0]
        drive = body[4 + first:2 + first + second]
        self.assertEqual(drive[:4], b"\x2fC:\\")


if __name__ == "__main__":
    unittest.main(verbosity=2)
