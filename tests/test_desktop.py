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
        data = (ROOT / "desktop" / "sojourner.ico").read_bytes()
        reserved, kind, count = struct.unpack_from("<HHH", data, 0)
        self.assertEqual((reserved, kind, count), (0, 1, 6))
        sizes = []
        for i in range(count):
            entry = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
            sizes.append(entry[0])
            self.assertEqual(entry[5], 32)
            self.assertEqual(data[entry[7]:entry[7] + 8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(sizes, [0, 128, 64, 48, 32, 16])  # 0 encodes 256 in ICO
        self.assertEqual(len(data), sum(struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)[6]
                                        for i in range(count)) + 6 + 16 * count)

    def test_brand_assets(self):
        png = (ROOT / "assets" / "sojourner-logo.png").read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        svg = (ROOT / "assets" / "sojourner-logo.svg").read_text(encoding="utf-8")
        self.assertIn("<svg", svg)
        self.assertIn("Sojourner AI", svg)
        self.assertIn("linearGradient", svg)

    def test_build_ico_with_synthetic_pngs(self):
        fake = b"\x89PNG\r\n\x1a\n" + b"x" * 20
        blob = make_icon.build_ico({"16": fake}, sizes=(16,))
        self.assertEqual(blob[:6], struct.pack("<HHH", 0, 1, 1))
        self.assertEqual(blob[6 + 16:], fake)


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
