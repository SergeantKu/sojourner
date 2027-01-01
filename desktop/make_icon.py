"""Generate the Sojourner desktop icon (.ico) with the Python standard library.

No Pillow / ImageMagick / external asset needed: we rasterise a rounded
blue-violet gradient tile plus a bold block "S", encode as PNG, and wrap two
PNG sizes (64x64, 32x32) in an ICO container. Reproducible on any OS.

    python desktop/make_icon.py            # writes desktop/sojourner.ico
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent / "sojourner.ico"


def _rounded_alpha(x: float, y: float, size: int) -> float:
    """Coverage of a rounded square (supersampled 1 sample here, so 0..1)."""
    radius = size * 0.22
    pad = size * 0.04
    left, top, right, bottom = pad, pad, size - pad, size - pad
    if not (left <= x <= right and top <= y <= bottom):
        return 0.0
    cx = min(max(x, left + radius), right - radius)
    cy = min(max(y, top + radius), bottom - radius)
    dx, dy = x - cx, y - cy
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= radius - 0.8:
        return 1.0
    return max(0.0, min(1.0, radius - dist + 0.8))


def _in_s(x: float, y: float, size: int) -> bool:
    """Block-letter S: five thick strokes in a 100x100 design space."""
    u, v = x / size * 100.0, y / size * 100.0
    t = 11.0  # stroke thickness
    top = (22 <= u <= 78) and (20 <= v <= 20 + t)
    upper_left = (22 <= u <= 22 + t) and (20 <= v <= 50 + t)
    middle = (22 <= u <= 78) and (48 <= v <= 48 + t)
    lower_right = (78 - t <= u <= 78) and (48 <= v <= 80)
    bottom = (22 <= u <= 78) and (80 - t <= v <= 80)
    return top or upper_left or middle or lower_right or bottom


def _pixels(size: int) -> bytes:
    rows = []
    for y in range(size):
        row = bytearray(b"\x00")  # PNG filter: none
        for x in range(size):
            px, py = x + 0.5, y + 0.5
            alpha = _rounded_alpha(px, py, size)
            t = (px / size + py / size) / 2.0
            if _in_s(px, py, size):
                r, g, b = 248, 251, 255
            else:
                r = int(110 + (163 - 110) * t)
                g = int(168 + (123 - 168) * t)
                b = int(254 + (255 - 254) * t)
            row += bytes((r, g, b, int(alpha * 255)))
        rows.append(bytes(row))
    return b"".join(rows)


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def _png(size: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(_pixels(size), 9))
            + _chunk(b"IEND", b""))


def build_ico(sizes=(64, 32)) -> bytes:
    images = [_png(size) for size in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    for size, image in zip(sizes, images):
        entries += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32,
                              len(image), offset)
        offset += len(image)
    return header + bytes(entries) + b"".join(images)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(build_ico())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
