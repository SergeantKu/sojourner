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

    def test_smoothstep(self):
        self.assertEqual(make_icon._smoothstep(0.0, 1.0, 0.5), 0.5)
        self.assertEqual(make_icon._smoothstep(0.0, 1.0, -1.0), 0.0)   # clamp low
        self.assertEqual(make_icon._smoothstep(0.0, 1.0, 2.0), 1.0)    # clamp high
        # Smoothstep is flat (zero derivative) at both endpoints.
        self.assertAlmostEqual(make_icon._smoothstep(0.0, 1.0, 0.0), 0.0)
        self.assertAlmostEqual(make_icon._smoothstep(0.0, 1.0, 1.0), 1.0)

    def test_gradient_stops_and_clamp(self):
        self.assertEqual(make_icon._gradient(0.0), (48.0, 102.0, 255.0))
        self.assertEqual(make_icon._gradient(1.0), (196.0, 74.0, 232.0))
        # Clamp beyond the last stop.
        self.assertEqual(make_icon._gradient(2.0), (196.0, 74.0, 232.0))
        self.assertEqual(make_icon._gradient(-1.0), (48.0, 102.0, 255.0))
        # Midpoint is strictly between cobalt and violet.
        mid = make_icon._gradient(0.24)
        self.assertGreater(mid[0], 48.0)
        self.assertLess(mid[0], 116.0)

    def test_rounded_box_sdf_center_and_outside(self):
        # Center of the tile is inside (negative SDF) at roughly -radius.
        self.assertAlmostEqual(make_icon._rounded_box_sdf(50.0, 50.0, 3.0, 24.0), -24.0)
        # Far outside is positive and grows with distance.
        self.assertGreater(make_icon._rounded_box_sdf(-100.0, -100.0, 3.0, 24.0), 100.0)

    def test_sparkle_coverage_center_and_far(self):
        cx, cy, r = make_icon.SPARKLE
        self.assertEqual(make_icon._sparkle_coverage(cx, cy, cx, cy, r, 0.5), 1.0)
        self.assertEqual(make_icon._sparkle_coverage(0.0, 0.0, cx, cy, r, 0.5), 0.0)

    def test_distance_to_spine_zero_on_spine(self):
        # The first sampled point lies exactly on the spine.
        x, y = make_icon.SPINE[0]
        self.assertAlmostEqual(make_icon._distance_to_spine(x, y), 0.0, places=3)

    def test_spine_sampling_counts(self):
        # 3 segments x (steps + 1) points.
        self.assertEqual(len(make_icon.SPINE), 3 * (48 + 1))

    def test_downsample_identity_when_size_not_smaller(self):
        grid = [[(1, 2, 3, 4)]]
        self.assertIs(make_icon._downsample(grid, 5), grid)

    def test_downsample_averages_opaque_and_transparent(self):
        opaque = [[(255, 255, 255, 255)] * 4 for _ in range(4)]
        d = make_icon._downsample(opaque, 2)
        self.assertEqual(d[0][0], (255, 255, 255, 255))
        self.assertEqual((len(d), len(d[0])), (2, 2))
        transparent = [[(255, 255, 255, 0)] * 4 for _ in range(4)]
        d2 = make_icon._downsample(transparent, 2)
        self.assertEqual(d2[0][0], (0, 0, 0, 0))  # fully transparent collapses

    def test_png_signature_and_dimensions(self):
        grid = [[(255, 0, 0, 255)] * 4 for _ in range(4)]
        png = make_icon._png(grid)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        import struct as _struct
        self.assertEqual(_struct.unpack(">II", png[16:24]), (4, 4))

    def test_render_hi_transparent_corners_opaque_center(self):
        hi = make_icon._render_hi(16)
        self.assertEqual((len(hi), len(hi[0])), (16, 16))
        self.assertEqual(hi[0][0][3], 0)       # corner outside the tile
        self.assertEqual(hi[8][8][3], 255)     # center inside the tile

    def test_build_svg_geometry(self):
        svg = make_icon.build_svg()
        self.assertIn("<svg", svg)
        self.assertIn("M 70.0 24.0", svg)
        self.assertIn("linearGradient", svg)
        self.assertIn("Sojourner AI", svg)

    def test_build_assets_sizes_and_signature(self):
        images = make_icon.build_assets()
        self.assertEqual(sorted(images, key=lambda k: int(k) if k.isdigit() else 999),
                         ["16", "32", "48", "64", "128", "256", "512"])
        for blob in images.values():
            self.assertEqual(blob[:8], b"\x89PNG\r\n\x1a\n")

    def test_main_writes_all_outputs(self):
        from unittest import mock
        png = b"\x89PNG\r\n\x1a\n" + b"png"
        svg = "<svg>logo</svg>"
        ico = b"\x00\x01\x01\x00" + b"ico"
        images = {"512": png}
        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "assets"
            ico_out = Path(tmp) / "sojourner.ico"
            with mock.patch.object(make_icon, "ASSETS", assets_dir), \
                 mock.patch.object(make_icon, "ICO_OUT", ico_out), \
                 mock.patch.object(make_icon, "build_assets", return_value=images), \
                 mock.patch.object(make_icon, "build_svg", return_value=svg), \
                 mock.patch.object(make_icon, "build_ico", return_value=ico), \
                 mock.patch("builtins.print"):
                self.assertEqual(make_icon.main(), 0)
            self.assertEqual((assets_dir / "sojourner-logo.png").read_bytes(), png)
            self.assertEqual((assets_dir / "sojourner-logo.svg").read_text(encoding="utf-8"), svg)
            self.assertEqual(ico_out.read_bytes(), ico)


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
