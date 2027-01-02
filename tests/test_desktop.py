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

    def test_segment_missing_path_uses_zero_size(self):
        # A path that does not exist trips os.stat -> OSError fallback (size 0,
        # not a dir), yet still yields a well-formed SHITEMID without raising.
        seg = make_shortcut._segment(r"C:\does\not\exist.exe")
        self.assertEqual(struct.unpack_from("<HI", seg, 0)[0], 0x32)  # file (not dir)
        self.assertEqual(struct.unpack_from("<I", seg, 2)[0], 0)       # size 0

    def test_segment_directory_marks_dir_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            seg = make_shortcut._segment(tmp)
            self.assertEqual(struct.unpack_from("<HI", seg, 0)[0], 0x31)  # dir type

    def test_path_levels_and_volume_link_info(self):
        levels = make_shortcut._path_levels(r"C:\a\b\c.exe")
        self.assertEqual(levels, ["C:\\", r"C:\a", r"C:\a\b", r"C:\a\b\c.exe"])
        vol = make_shortcut._volume_id()
        self.assertEqual(struct.unpack_from("<I", vol, 0)[0], len(vol))  # size field
        info = make_shortcut._link_info(r"C:\target.exe")
        self.assertEqual(struct.unpack_from("<I", info, 0)[0], len(info))

    def test_dos_datetime_is_eight_bytes(self):
        dt = make_shortcut._dos_datetime(1700000000.0)
        self.assertEqual(len(dt), 4)  # two packed <H words (date + time)

    def test_default_desktop_prefers_userprofile_on_windows(self):
        from unittest import mock
        if make_shortcut.os.name == "nt":
            with mock.patch.object(make_shortcut.os, "environ",
                                   {"USERPROFILE": r"C:\Users\me"}), \
                 mock.patch.object(make_shortcut.Path, "is_dir", return_value=True):
                self.assertEqual(str(make_shortcut.default_desktop()),
                                 r"C:\Users\me\Desktop")
        else:
            self.assertEqual(str(make_shortcut.default_desktop()),
                             str(Path.home() / "Desktop"))

    def test_main_check_branch_parses_existing_shortcut(self):
        from unittest import mock
        target = r"C:\Python\python.exe"
        blob = make_shortcut.build_lnk(target, r"C:\sojourner",
                                       "-m sojourner.cli launch --port 8765",
                                       r"C:\sojourner\sojourner.ico")
        with tempfile.TemporaryDirectory() as tmp:
            lnk = Path(tmp) / "x.lnk"
            lnk.write_bytes(blob)
            with mock.patch.object(sys, "argv", ["make_shortcut.py", "--out", str(lnk), "--check"]), \
                 mock.patch("builtins.print") as mprint:
                self.assertEqual(make_shortcut.main(), 0)
            joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
            self.assertIn("target", joined)
            self.assertIn(target, joined)

    def test_main_icon_missing_returns_one(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(sys, "argv", ["make_shortcut.py", "--out", str(Path(tmp) / "x.lnk")]), \
                 mock.patch.object(make_shortcut, "ICON", Path(tmp) / "missing.ico"), \
                 mock.patch("builtins.print") as mprint:
                self.assertEqual(make_shortcut.main(), 1)
            joined = " ".join(str(a) for c in mprint.call_args_list for a in c[0])
            self.assertIn("icon missing", joined)

    def test_main_writes_shortcut(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            lnk = Path(tmp) / "Sojourner AI.lnk"
            # ICON exists in the real repo, so the write path proceeds.
            with mock.patch.object(sys, "argv", ["make_shortcut.py", "--out", str(lnk)]), \
                 mock.patch("builtins.print"):
                self.assertEqual(make_shortcut.main(), 0)
            self.assertTrue(lnk.is_file())
            parsed = make_shortcut.parse_lnk(lnk)
            self.assertIn("working_dir", parsed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
