"""Generate the Sojourner AI brand mark with the Python standard library only.

Design language: a rounded squircle app tile with a multi-stop cobalt → violet →
orchid gradient, an original flowing "S" ribbon (a journey/path) and a four-point
sparkle. Supersampled distance-field rasterisation gives smooth anti-aliased
edges without Pillow / ImageMagick / any third-party package.

Outputs:
    desktop/sojourner.ico       multi-size PNG-in-ICO (256/128/64/48/32/16)
    assets/sojourner-logo.png   512x512 transparent PNG
    assets/sojourner-logo.svg   vector source (same geometry)
    assets/sojourner-favicon.svg small SVG for README / chat UI

    python desktop/make_icon.py
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "assets"
ICO_OUT = HERE / "sojourner.ico"

# ---------------------------------------------------------------------------
# Geometry in a 100x100 design space
# ---------------------------------------------------------------------------

TILE_PAD = 3.0
TILE_RADIUS = 24.0

# Cubic Bezier spine of the flowing "S" / journey ribbon.
SPINE_SEGMENTS = (
    ((70.0, 24.0), (52.0, 11.0), (25.0, 15.0), (27.0, 34.0)),
    ((27.0, 34.0), (29.0, 46.0), (73.0, 48.0), (71.0, 64.0)),
    ((71.0, 64.0), (69.0, 84.0), (38.0, 88.0), (27.0, 76.0)),
)
RIBBON_HALF = 5.6
SPARKLE = (79.0, 21.0, 8.8)  # cx, cy, radius


def _sample_spine(steps: int = 48) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for (p0, p1, p2, p3) in SPINE_SEGMENTS:
        for i in range(steps + 1):
            t = i / steps
            m = 1.0 - t
            x = m**3 * p0[0] + 3 * m*m*t * p1[0] + 3 * m*t*t * p2[0] + t**3 * p3[0]
            y = m**3 * p0[1] + 3 * m*m*t * p1[1] + 3 * m*t*t * p2[1] + t**3 * p3[1]
            pts.append((x, y))
    return pts


SPINE = _sample_spine()


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _rounded_box_sdf(x: float, y: float, pad: float, radius: float) -> float:
    left, top, right, bottom = pad, pad, 100.0 - pad, 100.0 - pad
    cx = min(max(x, left + radius), right - radius)
    cy = min(max(y, top + radius), bottom - radius)
    return ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 - radius


def _gradient(t: float) -> tuple[float, float, float]:
    """Cobalt -> violet -> orchid, smooth piecewise interpolation."""
    stops = ((0.0, (48.0, 102.0, 255.0)),
             (0.48, (116.0, 74.0, 255.0)),
             (1.0, (196.0, 74.0, 232.0)))
    t = max(0.0, min(1.0, t))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(c0[i] + (c1[i] - c0[i]) * f for i in range(3))
    return stops[-1][1]


def _distance_to_spine(x: float, y: float) -> float:
    """Minimum distance to the sampled cubic Bezier spine."""
    best = 1e9
    for (ax, ay), (bx, by) in zip(SPINE, SPINE[1:]):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        px, py = ax + t * dx, ay + t * dy
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best:
            best = d2
    return best ** 0.5


def _sparkle_coverage(x: float, y: float, cx: float, cy: float, r: float, aa: float) -> float:
    """Concave four-point star, |dx/a|^p + |dy/a|^p <= 1 (p < 1)."""
    dx, dy = abs(x - cx), abs(y - cy)
    s = (dx / r) ** 0.55 + (dy / r) ** 0.55
    return 1.0 - _smoothstep(1.0 - aa / r, 1.0 + aa / r, s)


def _render_hi(size: int) -> list[list[tuple[int, int, int, int]]]:
    """Render one RGBA pixel grid at ``size`` with an internal 2x supersample."""
    ss = 2
    buf = size * ss
    aa = 100.0 / buf * 0.9
    # Accumulate premultiplied-free channels over supersamples.
    acc = [[0.0, 0.0, 0.0, 0.0] for _ in range(size * size)]

    for by in range(buf):
        y = (by + 0.5) / buf * 100.0
        for bx in range(buf):
            x = (bx + 0.5) / buf * 100.0
            tile_a = 1.0 - _smoothstep(-aa, aa, _rounded_box_sdf(x, y, TILE_PAD, TILE_RADIUS))
            if tile_a <= 0.0:
                continue

            t = (0.35 * x + 0.65 * y) / 100.0
            r, g, b = _gradient(t)
            # Soft studio highlight in the upper-left corner
            glow = max(0.0, 1.0 - (((x - 27.0) / 58.0) ** 2 + ((y - 18.0) / 58.0) ** 2))
            glow = glow * glow * 0.22
            r += (225.0 - r) * glow
            g += (235.0 - g) * glow
            b += (255.0 - b) * glow

            # Subtle inner rim light along the tile edge
            edge_d = -_rounded_box_sdf(x, y, TILE_PAD, TILE_RADIUS)
            rim = (1.0 - _smoothstep(0.0, 2.2, edge_d)) * 0.18
            r += (255.0 - r) * rim
            g += (255.0 - g) * rim
            b += (255.0 - b) * rim

            # White "S" ribbon with a soft luminous halo and vertical tint
            d = _distance_to_spine(x, y)
            halo = (1.0 - _smoothstep(RIBBON_HALF + 0.5, RIBBON_HALF + 5.0, d)) * 0.14
            r += (255.0 - r) * halo
            g += (255.0 - g) * halo
            b += (255.0 - b) * halo
            mark_a = max(
                1.0 - _smoothstep(RIBBON_HALF - aa, RIBBON_HALF + aa, d),
                _sparkle_coverage(x, y, *SPARKLE, aa),
            )
            if mark_a > 0.0:
                mt = max(0.0, min(1.0, (y - 20.0) / 60.0))
                mr = 255.0
                mg = 255.0 - 8.0 * mt
                mb = 255.0 - 2.0 * mt
                r += (mr - r) * mark_a
                g += (mg - g) * mark_a
                b += (mb - b) * mark_a

            a = tile_a
            cell = acc[(by // ss) * size + (bx // ss)]
            cell[0] += r * a
            cell[1] += g * a
            cell[2] += b * a
            cell[3] += a

    out = []
    n = ss * ss
    for cell in acc:
        a = cell[3] / n
        if a <= 1e-6:
            out.append((0, 0, 0, 0))
        else:
            out.append((round(cell[0] / cell[3]), round(cell[1] / cell[3]),
                        round(cell[2] / cell[3]), round(min(1.0, a) * 255)))
    return [out[i * size:(i + 1) * size] for i in range(size)]


def _downsample(grid: list[list[tuple[int, int, int, int]]], size: int) -> list[list[tuple[int, int, int, int]]]:
    """Area-average an RGBA grid by an integer factor (premultiplied)."""
    src = len(grid)
    f = src // size
    if f <= 1:
        return grid
    out = []
    for oy in range(size):
        row = []
        for ox in range(size):
            sr = sg = sb = sa = 0.0
            for y in range(oy * f, (oy + 1) * f):
                for x in range(ox * f, (ox + 1) * f):
                    r, g, b, a = grid[y][x]
                    af = a / 255.0
                    sr += r * af; sg += g * af; sb += b * af; sa += af
            count = f * f
            a = sa / count
            if a <= 1e-6:
                row.append((0, 0, 0, 0))
            else:
                row.append((round(sr / sa), round(sg / sa), round(sb / sa), round(a * 255)))
        out.append(row)
    return out


def _png(grid: list[list[tuple[int, int, int, int]]]) -> bytes:
    size = len(grid)
    raw = bytearray()
    for row in grid:
        raw.append(0)  # PNG filter: none
        for r, g, b, a in row:
            raw += bytes((r, g, b, a))
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def build_assets() -> dict[str, bytes]:
    base = _render_hi(256)  # 256 with 2x supersampling = 512 effective
    images: dict[str, bytes] = {"512": _png(base)}
    for size in (256, 128, 64, 48, 32, 16):
        images[str(size)] = _png(_downsample(base, size))
    return images


def build_ico(images: dict[str, bytes], sizes=(256, 128, 64, 48, 32, 16)) -> bytes:
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = bytearray()
    for size in sizes:
        image = images[str(size)]
        entries += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32,
                              len(image), offset)
        offset += len(image)
    return header + bytes(entries) + b"".join(images[str(s)] for s in sizes)


def build_svg() -> str:
    d = SPINE_SEGMENTS
    def seg(p0, p1, p2, p3):
        return f"C {p1[0]:.1f} {p1[1]:.1f}, {p2[0]:.1f} {p2[1]:.1f}, {p3[0]:.1f} {p3[1]:.1f}"
    path = (f"M {d[0][0][0]:.1f} {d[0][0][1]:.1f} "
            + " ".join(seg(*s) for s in d))
    cx, cy, r = SPARKLE
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="512" height="512" role="img" aria-label="Sojourner AI">
  <defs>
    <linearGradient id="tile" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#3066ff"/>
      <stop offset="0.48" stop-color="#744aff"/>
      <stop offset="1" stop-color="#c44ae8"/>
    </linearGradient>
    <radialGradient id="shine" cx="0.27" cy="0.18" r="0.65">
      <stop offset="0" stop-color="#e1ebff" stop-opacity="0.28"/>
      <stop offset="1" stop-color="#e1ebff" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="mark" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff"/>
      <stop offset="1" stop-color="#f7faff"/>
    </linearGradient>
  </defs>
  <rect x="3" y="3" width="94" height="94" rx="24" fill="url(#tile)"/>
  <rect x="3" y="3" width="94" height="94" rx="24" fill="url(#shine)"/>
  <rect x="3.6" y="3.6" width="92.8" height="92.8" rx="23.4" fill="none" stroke="#ffffff" stroke-opacity="0.2" stroke-width="1.2"/>
  <path d="{path}" fill="none" stroke="#ffffff" stroke-opacity="0.14" stroke-width="21" stroke-linecap="round"/>
  <path d="{path}" fill="none" stroke="url(#mark)" stroke-width="11.2" stroke-linecap="round"/>
  <path d="M {cx} {cy-r} Q {cx+1.4} {cy-1.4} {cx+r} {cy} Q {cx+1.4} {cy+1.4} {cx} {cy+r} Q {cx-1.4} {cy+1.4} {cx-r} {cy} Q {cx-1.4} {cy-1.4} {cx} {cy-r} Z" fill="url(#mark)"/>
</svg>
"""


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    images = build_assets()
    (ASSETS / "sojourner-logo.png").write_bytes(images["512"])
    (ASSETS / "sojourner-logo.svg").write_text(build_svg(), encoding="utf-8")
    ICO_OUT.write_bytes(build_ico(images))
    print(f"wrote {ASSETS / 'sojourner-logo.png'} ({len(images['512'])} bytes)")
    print(f"wrote {ASSETS / 'sojourner-logo.svg'}")
    print(f"wrote {ICO_OUT} ({ICO_OUT.stat().st_size} bytes, {len(images)} sizes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
