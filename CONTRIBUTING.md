# Contributing to Sojourner

Thanks for wanting to help. Sojourner is small on purpose: the agent core uses only the Python
standard library, and training extras live behind an optional dependency group.

## Ground rules

1. **Only clean-room code and self-owned data.** Do not paste code, prompts, weights, outputs or
   datasets from leaked, proprietary or unlicensed sources. Contributions must be your own work or
   clearly licensed for reuse (MIT / Apache-2.0 / BSD-style).
2. **Keep the core dependency-free.** `sojourner/` (except `local_hf.py`) must import only the
   standard library. Heavy dependencies belong in `train/` or inside function bodies.
3. **Tests first.** `python -m unittest discover -s tests -v` must pass offline (no API keys, no GPU).
4. One focused change per pull request, with a short description of what and why.

## Development setup

```bash
git clone <your-fork-url>
cd sojourner
python -m pip install -e .            # agent core, no dependencies
python -m unittest discover -s tests -v

# optional: training extras on a CUDA machine
python -m pip install -e ".[train]"
```

## Good first contributions

- Add unit tests for `permissions.Policy` edge cases (Windows paths, drive letters, absolute paths).
- Add tools (e.g. `grep`, `glob`) with schemas and permission rules.
- Add tasks to `data/seed_tasks.jsonl` with clear, verifiable acceptance criteria.
- Add a new task family to `sojourner/evolution.py`: it must ship a deterministic oracle action
  sequence and executable checks, and only pass after a real replay in a fresh workspace.
- Improve `train/train_lora.py`: label masking for assistant tokens only, held-out validation split.
- Docs: English README translation, tutorials, examples.

## Reporting issues

Include OS, Python version, `torch`/`transformers` versions when relevant, and the full trace
(`<workspace>/.sojourner/traces/*.jsonl`). Redact secrets before posting.

## Code style

- Python 3.10+, type hints with `from __future__ import annotations`.
- Standard library `argparse` / `dataclasses` / `unittest`; no formatter is enforced.
- Keep functions short and comments explaining *why*, not *what*.

By contributing you agree your contributions are licensed under the MIT License.
