"""Create a Windows .lnk shortcut for Sojourner using only the standard library.

Why not WScript.Shell COM? COM automation is often blocked by security policy,
while the Shell Link (.lnk) format is a documented binary format (MS-SHLLINK)
that can be written directly. This script emits a shortcut containing a real
LinkTargetIDList (My Computer -> drive -> path segments), plus LinkInfo as a
fallback, working directory, arguments and icon location.

Usage:
    python desktop/make_shortcut.py                 # writes to the current user's Desktop
    python desktop/make_shortcut.py --out "C:\\path\\Sojourner AI.lnk"
    python desktop/make_shortcut.py --check         # parse and print the shortcut
"""

from __future__ import annotations

import argparse
import ntpath
import os
import struct
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ICON = HERE / "sojourner.ico"

# MS-SHLLINK 3.1: root item for "My Computer" (CLSID 20D04FE0-...)
ROOT_MY_COMPUTER = bytes.fromhex("1f50e04fd020ea3a6910a2d808002b30309d")


def default_desktop() -> Path:
    """Resolve the real Desktop folder (works with redirected desktops)."""
    if os.name == "nt":
        candidate = Path(os.environ.get("USERPROFILE", ".")) / "Desktop"
        if candidate.is_dir():
            return candidate
    return Path.home() / "Desktop"


def _dos_datetime(stamp: float) -> bytes:
    """FAT date/time packed as two little-endian 16-bit words."""
    t = time.localtime(stamp)
    date = ((max(0, t.tm_year - 1980) & 0x7F) << 9) | ((t.tm_mon & 0xF) << 5) | (t.tm_mday & 0x1F)
    clock = ((t.tm_hour & 0x1F) << 11) | ((t.tm_min & 0x3F) << 5) | ((t.tm_sec // 2) & 0x1F)
    return struct.pack("<HH", date, clock)


def _segment(path: str) -> bytes:
    """One SHITEMID for a file/folder path segment (type 0x31/0x32 + Beef0004 block)."""
    try:
        st = os.stat(path)
        size, is_dir = st.st_size, os.path.isdir(path)
        modified, created, accessed = st.st_mtime, st.st_ctime, st.st_atime
    except OSError:
        size, is_dir = 0, False
        modified = created = accessed = time.time()
    name = ntpath.basename(path)
    short_name = name.encode("mbcs" if os.name == "nt" else "utf-8", "replace")
    padded = short_name + b"\x00" + (b"\x00" if len(short_name) % 2 == 0 else b"")
    out = bytearray(struct.pack("<HI", 0x31 if is_dir else 0x32, size))
    out += _dos_datetime(modified)
    out += struct.pack("<H", 0x10)
    out += padded
    # Beef0004 extension block (version 3): timestamps + unicode long name
    out += struct.pack("<HHHH", 24 + 2 * len(name), 3, 4, 0xBEEF)
    out += _dos_datetime(created) + _dos_datetime(accessed)
    out += struct.pack("<HH", 0x14, 0)
    out += name.encode("utf-16le") + b"\x00\x00"
    out += struct.pack("<H", 0x0E + len(padded))
    return bytes(out)


def _path_levels(path: str) -> list[str]:
    """Cumulative levels: ['C:\\', 'C:\\Users', ..., 'C:\\...\\python.exe']."""
    parent, base = ntpath.split(path)
    levels = _path_levels(parent) if base else []
    return levels + [path]


def _target_id_list(target: str) -> bytes:
    target = ntpath.normpath(target.replace("/", "\\"))
    levels = _path_levels(target)
    drive = levels[0].rstrip("\\/") + "\\"          # 'C:\\'
    items = [ROOT_MY_COMPUTER, b"\x2f" + drive.encode("ascii") + b"\x00" * 19]
    items += [_segment(level) for level in levels[1:]]
    body = b"".join(struct.pack("<H", len(item) + 2) + item for item in items) + b"\x00\x00"
    return struct.pack("<H", len(body)) + body


def _volume_id() -> bytes:
    label = b"\x00"  # empty, ANSI null-terminated
    return struct.pack("<IIII", 16 + len(label), 3, 0, 0x10) + label


def _link_info(target: str) -> bytes:
    """LinkInfo pointing at a local absolute path (fallback when the ID list is stale)."""
    local_base = target.encode("mbcs" if os.name == "nt" else "utf-8") + b"\x00"
    suffix = b"\x00"
    volume = _volume_id()
    header_size = 0x1C
    local_base_offset = header_size
    suffix_offset = header_size + len(local_base)
    volume_offset = suffix_offset + len(suffix)
    size = volume_offset + len(volume)
    return (struct.pack("<IIIIIII", size, header_size, 0x1,
                         volume_offset, local_base_offset, 0, suffix_offset)
            + local_base + suffix + volume)


def _string(text: str) -> bytes:
    encoded = text.encode("utf-16le")
    return struct.pack("<H", len(text)) + encoded


def build_lnk(target: str, working_dir: str, arguments: str, icon: str) -> bytes:
    flags = (0x00000001   # HasLinkTargetIDList
             | 0x00000002  # HasLinkInfo
             | 0x00000010  # HasWorkingDir
             | 0x00000020  # HasArguments
             | 0x00000040  # HasIconLocation
             | 0x00000080)  # IsUnicode
    clsid = bytes.fromhex("0114020000000000c000000000000046")
    header = (struct.pack("<I", 0x4C) + clsid
              + struct.pack("<II", flags, 0x00000020)  # FILE_ATTRIBUTE_ARCHIVE
              + b"\x00" * 24                            # creation/access/write FILETIME
              + struct.pack("<I", 0)                    # file size
              + struct.pack("<I", 0)                    # icon index
              + struct.pack("<I", 1)                    # SW_SHOWNORMAL
              + struct.pack("<H", 0)                    # hotkey
              + struct.pack("<HII", 0, 0, 0))
    assert len(header) == 0x4C, len(header)
    strings = _string(working_dir) + _string(arguments) + _string(icon)
    return (header + _target_id_list(target) + _link_info(target) + strings
            + struct.pack("<I", 0))  # terminal ExtraData block


def parse_lnk(path: Path) -> dict:
    """Read back the fields we wrote, for a fast sanity check."""
    data = Path(path).read_bytes()
    assert struct.unpack_from("<I", data, 0)[0] == 0x4C, "bad header size"
    flags = struct.unpack_from("<I", data, 20)[0]
    assert flags & 0x80, "expected unicode string data"
    offset = 0x4C
    out: dict = {"flags": hex(flags)}
    if flags & 0x1:
        id_size = struct.unpack_from("<H", data, offset)[0]
        out["id_list_bytes"] = id_size
        offset += 2 + id_size
    if flags & 0x2:
        info_size = struct.unpack_from("<I", data, offset)[0]
        base_offset = struct.unpack_from("<I", data, offset + 16)[0]
        base_start = offset + base_offset
        end = data.index(b"\x00", base_start)
        out["target"] = data[base_start:end].decode("mbcs" if os.name == "nt" else "utf-8", "replace")
        offset += info_size
    for flag, name in ((0x4, "description"), (0x8, "relative_path"),
                      (0x10, "working_dir"), (0x20, "arguments"), (0x40, "icon")):
        if flags & flag:
            count = struct.unpack_from("<H", data, offset)[0]
            offset += 2
            out[name] = data[offset:offset + count * 2].decode("utf-16le")
            offset += count * 2
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Create the Sojourner desktop shortcut")
    parser.add_argument("--out", default=None, help="explicit .lnk path")
    parser.add_argument("--python", default=None, help="python.exe to launch (default: sys.executable)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="only parse and print an existing shortcut")
    args = parser.parse_args()

    out = Path(args.out) if args.out else default_desktop() / "Sojourner AI.lnk"
    if args.check:
        for key, value in parse_lnk(out).items():
            print(f"{key}: {value}")
        return 0
    if not ICON.is_file():
        print(f"icon missing; run: python {HERE / 'make_icon.py'}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build_lnk(
        target=args.python or os.sys.executable,
        working_dir=str(PROJECT),
        arguments=f"-m sojourner.cli launch --port {args.port}",
        icon=str(ICON),
    )
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes)")
    for key, value in parse_lnk(out).items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
