"""Free, open-source download catalog and streaming artifact builder.

Everything generated here is pure stdlib and contains no platform tokens, no
private conversation data and no large model weights inside the source archive.
Model weights are streamed on demand from local checkpoints when present.
"""

from __future__ import annotations

import hashlib
import io
import os
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.1.0"
DOMAIN = os.environ.get("SOJOURNER_DOMAIN", "sojourner-ai.com")
BASE_MODEL_REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BASE_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
MODEL_DIRS = {
    "sojourner-1.5b-merged.zip": Path("checkpoints/sojourner-lora-merged"),
    "deepseek-r1-distill-qwen-1.5b-base.zip": Path("models/DeepSeek-R1-Distill-Qwen-1.5B"),
}

EXCLUDED_DIRS = frozenset((
    ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "models", "checkpoints",
    "evolution", "eval_runs", "selfplay_runs", "demo_run", "demo_run2", "downloads",
))
EXCLUDED_SUFFIXES = (".safetensors", ".bin", ".pt", ".log", ".pyc", ".miora", ".tmp")
EXCLUDED_FILES = frozenset((".gitignore", ".gitattributes", "soj_web.log", "eval_log.txt",
                            "eval_probe_log.txt", "selfplay_log.txt"))
SCRIPT_NAMES = frozenset((
    "start-windows.bat", "start-macos.sh", "start-linux.sh", "start-termux.sh",
    "start-ios.sh", "fetch-model.py",
))
SYNC_NAME = "sojourner-git-sync.zip"

_CACHE_DIR = ROOT / "sojourner/web/data/downloads"
_CACHE_LOCK = threading.Lock()
_CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# Cross-platform launch scripts (stdlib only, no external services)
# ---------------------------------------------------------------------------

def _script_texts() -> dict[str, str]:
    lan_hint = (
        "echo LAN access for phone / tablet: http://<this-pc-ip>:%PORT%/\n"
        "python -c \"import socket; print('  LAN:', socket.gethostbyname(socket.gethostname()))\"\n"
    )
    windows = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HOST=0.0.0.0
set PORT=8766
set SOJOURNER_EVOLUTION=1
set SOJOURNER_DATA_CODE=1
python -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" || (
  echo [Sojourner] Python 3.10+ is required: https://www.python.org/downloads/
  pause
  exit /b 1
)
"""
    windows += lan_hint
    windows += """echo [Sojourner] Starting free local web platform (MIT, zero tokens)...
echo [Sojourner] PC: http://localhost:%PORT%/   Phone/tablet: same Wi-Fi, URL above
echo [Sojourner] Self-evolution panel and data lab are enabled on this deployment.
python -m sojourner.web.server
pause
"""

    macos = """#!/bin/sh
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "[Sojourner] Python 3.10+ is required: https://www.python.org/downloads/" >&2
  exit 1
fi
export HOST=0.0.0.0
export PORT=8766
export SOJOURNER_EVOLUTION=1
export SOJOURNER_DATA_CODE=1
echo "[Sojourner] LAN: http://$(ipconfig getifaddr en0 2>/dev/null || hostname):8766/"
echo "[Sojourner] PC: http://localhost:8766/  |  Phone/tablet: same Wi-Fi"
echo "[Sojourner] Self-evolution panel and data lab are enabled on this deployment."
exec python3 -m sojourner.web.server
"""

    linux = """#!/bin/sh
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "[Sojourner] Python 3.10+ is required" >&2
  exit 1
fi
export HOST=0.0.0.0
export PORT=8766
export SOJOURNER_EVOLUTION=1
export SOJOURNER_DATA_CODE=1
echo "[Sojourner] LAN: http://$(hostname -I 2>/dev/null | awk '{print $1}' || hostname):8766/"
echo "[Sojourner] PC: http://localhost:8766/  |  Phone/tablet: same Wi-Fi"
echo "[Sojourner] Self-evolution panel and data lab are enabled on this deployment."
exec python3 -m sojourner.web.server
"""

    termux = """#!/data/data/com.termux/files/usr/bin/sh
set -e
cd "$(dirname "$0")"
if ! command -v python >/dev/null 2>&1; then
  pkg update -y && pkg install -y python
fi
python -m pip install -e . --no-deps
echo "[Sojourner] Android / tablet local web platform (stdlib core)"
echo "[Sojourner] On this device: http://127.0.0.1:8766/"
echo "[Sojourner] Full 1.5B local weights need ~4GB RAM + torch; for phone/tablet"
echo "            the recommended setup is connecting to your PC over the same Wi-Fi."
echo "[Sojourner] In Settings choose 'local' and set local URL to http://<PC-IP>:8765/v1"
export HOST=0.0.0.0
export PORT=8766
export SOJOURNER_EVOLUTION=1
export SOJOURNER_DATA_CODE=1
exec python -m sojourner.web.server
"""

    ios = """#!/bin/sh
set -e
cd "$(dirname "$0")"
echo "[Sojourner] iOS: run this in iSH (Python 3.10+) or connect with Safari to"
echo "            your computer's http://<PC-IP>:8766/ on the same Wi-Fi."
echo "[Sojourner] iOS sandbox cannot run PyTorch/1.5B fp16 locally; use the PC's"
echo "            local model or an OpenAI-compatible endpoint in Settings."
export HOST=0.0.0.0
export PORT=8766
export SOJOURNER_EVOLUTION=1
export SOJOURNER_DATA_CODE=1
exec python3 -m sojourner.web.server
"""

    fetch_model = '''#!/usr/bin/env python3
"""Download the MIT-licensed DeepSeek-R1-Distill-Qwen-1.5B base model with stdlib only.

Usage: python fetch-model.py
Resumes partial downloads. Run from the extracted Sojourner package root.
You can also download the fine-tuned Sojourner merged weights directly from the
web UI ("download" panel) if the host machine already has them.
"""
from __future__ import annotations
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = "''' + BASE_MODEL_REPO + '''"
FILES = ''' + repr(BASE_MODEL_FILES) + '''
OUT = Path(__file__).resolve().parent / "models" / REPO.split("/")[-1]


def download(name: str) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        existing = target.stat().st_size if target.is_file() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if resp.status == 206 and existing else "wb"
                total = existing + int(resp.headers.get("Content-Length") or 0)
                done = existing
                last = time.time()
                with target.open(mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 1.0:
                            pct = (done / total * 100) if total else 0
                            print(f"\\r  {name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
                            last = time.time()
                print(f"\\r  {name}: OK ({done / 1e6:.1f} MB)" + " " * 20)
                return
        except Exception as exc:
            print(f"\\n  retry {attempt + 1}/3 for {name}: {exc}", file=sys.stderr)
            time.sleep(2)
    raise RuntimeError(f"failed to download {name}")


def main() -> int:
    print(f"Fetching open-weight base model: {REPO}")
    print("License: DeepSeek-R1 MIT / Qwen2.5 Apache-2.0. Destination:", OUT)
    for name in FILES:
        download(name)
    print("Done. Start local inference: python -m sojourner.cli serve --local-model", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    return {
        "start-windows.bat": windows,
        "start-macos.sh": macos,
        "start-linux.sh": linux,
        "start-termux.sh": termux,
        "start-ios.sh": ios,
        "fetch-model.py": fetch_model,
    }


# ---------------------------------------------------------------------------
# Source archive
# ---------------------------------------------------------------------------

def _should_skip(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDED_DIRS for p in parts[:-1]):
        return True
    if parts[:3] == ("sojourner", "web", "data"):
        return True
    if rel.name in EXCLUDED_FILES:
        return True
    if rel.name.endswith(EXCLUDED_SUFFIXES):
        return True
    return False


def build_source_zip(root: Path = ROOT, dest: Path | None = None) -> Path:
    """Build a clean, self-contained MIT source bundle (no weights / no chats)."""
    root = Path(root)
    dest = Path(dest) if dest else _cache_dir()
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"sojourner-{VERSION}-source.zip"
    tmp = target.with_suffix(".zip.tmp")
    prefix = f"sojourner-{VERSION}/"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if _should_skip(rel):
                continue
            zf.write(path, prefix + rel.as_posix())
        for name, content in _script_texts().items():
            zf.writestr(prefix + name, content.encode("utf-8"))
    tmp.replace(target)
    return target


def _cache_dir() -> Path:
    return _CACHE_DIR


def _script_path(name: str, cache_dir: Path | None = None) -> Path:
    if name not in SCRIPT_NAMES:
        raise KeyError(name)
    cache = Path(cache_dir) if cache_dir else _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    target.write_text(_script_texts()[name], encoding="utf-8", newline="\n")
    return target


# ---------------------------------------------------------------------------
# Offline git sync: lets anyone obtain the newest commits without a GitHub token
# ---------------------------------------------------------------------------

def _git(root: Path, *args: str) -> bytes | None:
    """Run a read-only git command; return stdout or None on any failure."""
    try:
        cp = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return cp.stdout if cp.returncode == 0 else None


SYNC_README = """# Sojourner 离线同步包

本包用于在无法登录 GitHub / 没有推送凭据时，仍然可以取得并同步最新提交。
不含任何凭据、私人会话或模型权重。

包含：
- `sojourner-main.bundle`：完整 Git 历史（可用 `git clone` / `git fetch` 导入）
- `sojourner-updates.patch`：相对 `origin/main` 的未推送提交补丁
- `commits.txt`：本包覆盖的提交清单

用法 A（推荐，保留完整历史）：
    git clone sojourner-main.bundle sojourner-sync
    cd sojourner-sync
    git remote set-url origin https://github.com/SergeantKu/sojourner.git
    git push origin main            # 由仓库所有者执行，需自己的凭据

用法 B（把补丁应用到已有克隆）：
    cd sojourner
    git am sojourner-updates.patch   # 或 git apply --check 先预览

用法 C（已有克隆直接增量拉取）：
    git fetch sojourner-main.bundle main
    git merge --ff-only FETCH_HEAD

MIT 许可，永久免费、零平台 token。
"""


def _sync_zip(root: Path = ROOT, cache_dir: Path | None = None) -> Path | None:
    """Bundle full git history + pending patches; None outside a real checkout."""
    root = Path(root)
    if not (root / ".git").exists():
        return None
    cache = Path(cache_dir) if cache_dir else _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / SYNC_NAME
    marker = cache / (SYNC_NAME + ".head")
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        return None
    head_sha = head.decode("utf-8", "replace").strip()
    if head_sha and target.is_file() and marker.is_file() \
            and marker.read_text(encoding="utf-8", errors="replace").strip() == head_sha:
        return target

    tmp_bundle = cache / (SYNC_NAME + ".bundle.tmp")
    try:
        if _git(root, "bundle", "create", str(tmp_bundle), "--all") is None:
            return None
        bundle = tmp_bundle.read_bytes()
        patch = _git(root, "format-patch", "--stdout", "origin/main..main") or b""
        commits = _git(root, "log", "--oneline", "--no-decorate", "--all") or b""
        tmp = cache / (SYNC_NAME + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr("sojourner-main.bundle", bundle)
            zf.writestr("sojourner-updates.patch", patch)
            zf.writestr("commits.txt", commits)
            zf.writestr("SYNC.md", SYNC_README.encode("utf-8"))
        tmp.replace(target)
        marker.write_text(head_sha, encoding="utf-8")
    except OSError:
        return None
    finally:
        try:
            tmp_bundle.unlink(missing_ok=True)
        except OSError:
            pass
    return target


# ---------------------------------------------------------------------------
# Streaming ZIP for local model directories (no temp copy, constant memory)
# ---------------------------------------------------------------------------

def _dos_datetime(ts: float) -> tuple[int, int]:
    t = time.localtime(ts)
    year = max(1980, min(2107, t.tm_year))
    return ((t.tm_hour << 11) | (t.tm_min << 5) | (t.tm_sec // 2),
            ((year - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday)


def _crc32_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def model_zip_size(directory: Path, prefix: str) -> int:
    files = sorted(p for p in directory.iterdir() if p.is_file())
    total = 0
    for p in files:
        total += 30 + len((prefix + p.name).encode("utf-8")) + p.stat().st_size
    cd_size = sum(46 + len((prefix + p.name).encode("utf-8")) for p in files)
    return total + cd_size + 22


def iter_model_zip(directory: Path, prefix: str) -> Iterator[bytes]:
    """Yield a valid STORED zip archive without buffering the model in memory."""
    files = sorted(p for p in directory.iterdir() if p.is_file())
    offset = 0
    records = []
    central = bytearray()
    for p in files:
        name = (prefix + p.name).encode("utf-8")
        size = p.stat().st_size
        dt, dd = _dos_datetime(p.stat().st_mtime)
        crc = _crc32_file(p)
        local = (struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0x0800, 0, dt, dd,
                             crc, size, size, len(name), 0) + name)
        records.append((p, local))
        central += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0x0800, 0,
                               dt, dd, crc, size, size, len(name), 0, 0, 0, 0, 0, offset)
        central += name
        offset += len(local) + size
    for p, local in records:
        yield local
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK), b""):
                yield chunk
    yield bytes(central)
    yield struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(records), len(records),
                      len(central), offset, 0)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def _private_lan_ip(ip: str) -> str:
    """Only return RFC1918 addresses; skip loopback / link-local / benchmark ranges."""
    try:
        parts = [int(x) for x in ip.split(".")]
    except ValueError:
        return ""
    if len(parts) != 4:
        return ""
    a, b = parts[0], parts[1]
    if (a == 192 and b == 168) or a == 10 or (a == 172 and 16 <= b <= 31):
        return ip
    return ""


def lan_address() -> str:
    """Best-effort LAN IP without making any outbound network request."""
    candidates = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 80))  # UDP connect only selects a local route; no packet sent
        candidates.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        candidates.append(socket.gethostbyname(socket.gethostname()))
    except OSError:
        pass
    for ip in candidates:
        if _private_lan_ip(ip):
            return ip
    return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Artifact:
    name: str
    title: str
    platform: str
    kind: str
    size: int
    sha256: str
    note: str

    def to_dict(self) -> dict:
        return {
            "name": self.name, "title": self.title, "platform": self.platform,
            "kind": self.kind, "size": self.size, "sha256": self.sha256,
            "url": "/downloads/" + urllib.parse.quote(self.name),
            "note": self.note,
        }


_SCRIPT_META = {
    "start-windows.bat": ("Windows 一键启动", "Windows", "双击启动网页版并开放局域网访问；Python 3.10+"),
    "start-macos.sh": ("macOS 一键启动", "macOS", "终端运行 sh start-macos.sh，开放局域网访问"),
    "start-linux.sh": ("Linux 一键启动", "Linux", "终端运行 sh start-linux.sh，开放局域网访问"),
    "start-termux.sh": ("Android 手机 / 平板（Termux）", "Android", "Termux 内运行 sh start-termux.sh，零平台 token"),
    "start-ios.sh": ("iOS（iSH / Safari）", "iOS", "iSH 运行或 Safari 直连电脑端；iOS 不支持本地 fp16 大模型"),
    "fetch-model.py": ("开源底座模型下载器", "全部平台", "纯标准库从 Hugging Face 下载 MIT 底座 1.5B 权重，支持断点续传"),
}


def _artifact(name: str, title: str, platform: str, kind: str, path: Path, note: str) -> Artifact:
    size = path.stat().st_size
    if kind == "model":
        prefix = "sojourner-1.5b-merged/" if name.startswith("sojourner-") else "deepseek-r1-distill-qwen-1.5b-base/"
        size = model_zip_size(path, prefix)
        digest = "streamed-on-demand"
    else:
        digest = _sha256_file(path)
    return Artifact(name, title, platform, kind, size, digest, note)


def catalog(root: Path = ROOT, cache_dir: Path | None = None, refresh_source: bool = False) -> dict:
    """Return the downloadable artifacts plus LAN/PWA instructions."""
    with _CACHE_LOCK:
        src = build_source_zip(root, dest=cache_dir) if refresh_source else _ensure_source_zip(root, cache_dir)
        items = [_artifact(f"sojourner-{VERSION}-source.zip", "Sojourner 完整开源包", "全部平台",
                           "source", src, "MIT 许可，含 Agent 核心、训练流水线、网页版、脚本与示例数据；不含权重与私人会话")]
        for name, (title, platform, note) in _SCRIPT_META.items():
            path = _script_path(name, cache_dir)
            items.append(_artifact(name, title, platform, "script", path, note))
        sync = _sync_zip(root, cache_dir)
        if sync:
            items.append(_artifact(SYNC_NAME, "Git 离线同步包（完整历史 + 未推送补丁）", "开发者", "sync", sync,
                                   "无 GitHub 凭据也能取得最新提交：git clone / git fetch bundle 或 git am 补丁"))
        for name in MODEL_DIRS:
            directory = model_dir(name, root)
            if directory and (directory / "config.json").is_file() and (directory / "model.safetensors").is_file():
                title = ("Sojourner 1.5B 合并权重" if name.startswith("sojourner-")
                         else "DeepSeek-R1-Distill-Qwen-1.5B 底座权重")
                items.append(_artifact(name, title, "电脑 / 大内存设备", "model", directory,
                                       "按需流式打包下载（约 3.4GB，ZIP_STORED），解压后用 --local-model 指定目录"))
    ip = lan_address()
    return {
        "version": VERSION,
        "license": "MIT",
        "domain": DOMAIN,
        "price": "永久免费、开源、零平台 token、无限次使用",
        "lan_url": f"http://{ip}:8766/" if ip else "",
        "items": [a.to_dict() for a in items],
        "base_model": BASE_MODEL_REPO,
        "notes": [
            "电脑、平板、手机在同一 Wi-Fi 下访问电脑的局域网地址即可使用，手机浏览器「添加到主屏幕」后像 App 一样全屏运行。",
            "手机上直接运行 1.5B fp16 权重需要约 4GB 内存与 PyTorch，不推荐；推荐在电脑运行本地模型，手机/平板连接电脑。",
            "无本地模型时可选择「演示模式」或任意 OpenAI 兼容接口；选择本地模型时全程离线，不消耗任何平台 token。",
            "「Git 离线同步包」含完整提交历史与未推送补丁，无 GitHub 凭据也能同步/推送最新版本。",
        ],
    }


def model_dir(name: str, root: Path = ROOT) -> Path | None:
    rel = MODEL_DIRS.get(name)
    return Path(root) / rel if rel else None


def _source_stale(root: Path, zip_path: Path) -> bool:
    """Rebuild the cached bundle when any packaged source file changed."""
    built = zip_path.stat().st_mtime
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) == root / "sojourner/web" and d == "data")]
        for name in filenames:
            p = Path(dirpath) / name
            if _should_skip(p.relative_to(root)):
                continue
            if p.suffix in (".py", ".js", ".css", ".html", ".md", ".toml", ".json", ".txt", ".bat", ".sh", ".yml"):
                try:
                    if p.stat().st_mtime > built:
                        return True
                except OSError:
                    continue
    return False


def _ensure_source_zip(root: Path, cache_dir: Path | None = None) -> Path:
    target = (Path(cache_dir) if cache_dir else _cache_dir()) / f"sojourner-{VERSION}-source.zip"
    if not target.is_file() or _source_stale(root, target):
        return build_source_zip(root, dest=cache_dir)
    return target


def resolve_download(name: str, root: Path = ROOT,
                     cache_dir: Path | None = None) -> tuple[str, Path | tuple[Path, str]]:
    """Resolve a whitelisted download to a file path or (model_dir, zip_prefix)."""
    if name == f"sojourner-{VERSION}-source.zip":
        return "application/zip", _ensure_source_zip(root, cache_dir)
    if name in SCRIPT_NAMES:
        ctype = "text/plain; charset=utf-8" if name.endswith((".py", ".sh")) else "application/octet-stream"
        return ctype, _script_path(name, cache_dir)
    if name == SYNC_NAME:
        path = _sync_zip(root, cache_dir)
        if path is None:
            raise FileNotFoundError(name)
        return "application/zip", path
    if name in MODEL_DIRS:
        directory = model_dir(name, root)
        if directory is None or not ((directory / "config.json").is_file()
                                     and (directory / "model.safetensors").is_file()):
            raise FileNotFoundError(name)
        prefix = "sojourner-1.5b-merged/" if name.startswith("sojourner-") else "deepseek-r1-distill-qwen-1.5b-base/"
        return "application/zip", (directory, prefix)
    raise KeyError(name)
