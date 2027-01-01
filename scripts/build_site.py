#!/usr/bin/env python3
"""Build a trimmed deployment directory for publishing Sojourner AI online.

The full checkout carries gigabytes of model weights and training artifacts that
must not be uploaded to a hosting sandbox. This script copies only what the web
platform needs to run (the ``sojourner`` package, metadata and current evolution
state) into ``--out``, then reports the size.

Usage:
    python scripts/build_site.py --out ../sojourner-site
    python scripts/build_site.py --out ../sojourner-site --no-data   # stateless build
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COPY_TOP = ("sojourner", "pyproject.toml", "README.md", "LICENSE",
            "CONTRIBUTING.md", "MODEL_CARD.md")
COPY_DATA = ("data/sft.jsonl", "data/auto_sft.jsonl", "evolution/state.json")

# Never ship weights or run artifacts: the sandbox has no GPU and the payload
# must stay small enough for a fast upload.
EXCLUDE_NAMES = {"__pycache__", ".pytest_cache", "models", "checkpoints",
                 "eval_runs", "selfplay_runs", "demo_run", "demo_run2",
                 "cycle_001", "cycle_002", "cycle_003"}


def _copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*EXCLUDE_NAMES),
                    dirs_exist_ok=True)


def build(out: Path, include_data: bool = True) -> dict:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in COPY_TOP:
        src = ROOT / name
        if src.is_dir():
            _copy_tree(src, out / name)
        elif src.is_file():
            shutil.copy2(src, out / name)
    if include_data:
        for rel in COPY_DATA:
            src = ROOT / rel
            if src.is_file():
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out / rel)
    files = [f for f in out.rglob("*") if f.is_file()]
    return {"out": str(out), "files": len(files),
            "bytes": sum(f.stat().st_size for f in files)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="../sojourner-site",
                        help="deployment directory to create (default ../sojourner-site)")
    parser.add_argument("--no-data", action="store_true",
                        help="exclude SFT pool and evolution state for a stateless build")
    args = parser.parse_args(argv)
    result = build(Path(args.out), include_data=not args.no_data)
    print(f"[build-site] {result['files']} files, {result['bytes'] / 1e6:.1f} MB -> {result['out']}")
    print("[build-site] deploy with: workbuddy_sites_deploy(directory=<out>, "
          "language=python, startCmd='python -m sojourner.web.server')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
