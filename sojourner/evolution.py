"""Environment-verified self-evolution for Sojourner.

The loop never calls an external model or a paid API. Its only source of truth
is the executable environment: a synthesised task comes with an oracle tool
trajectory and machine-checkable checks, and the trajectory is *replayed*
through the real tool executor before it is allowed into the training set.

One cycle:

  1. synthesise       deterministic, parameterised tasks (no model involved)
  2. verify           replay oracle actions, run artifact/command checks
  3. accumulate      append only verified transcripts to the auto SFT pool
  4. optionally      collect real self-play rollouts from the current best model
  5. train            LoRA SFT on seed SFT + auto SFT -> candidate merged model
  6. evaluate         held-out seed tasks with the *same* verifier
  7. gate             promote the candidate only if it beats the best score,
                     otherwise roll back (the best pointer is never moved)

State is a small JSON file plus an append-only JSONL history, so every cycle is
auditable and restartable. ``--dry-run`` runs steps 1-3 (CPU only, seconds),
which makes the whole data engine reproducible without a GPU.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .agent import SYSTEM_PROMPT
from .checks import run_checks, summarize
from .permissions import Policy
from .tools import ToolContext, execute

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# 1. deterministic task synthesis
# --------------------------------------------------------------------------

@dataclass
class TaskSpec:
    id: str
    task: str
    checks: list[dict]
    actions: list[list[tuple[str, dict]]]  # groups = assistant turns
    builder: str = "cli"  # which generator family produced this task
    difficulty: str = "easy"  # "easy" | "medium" | "hard" — curriculum difficulty rung

    def as_dict(self) -> dict:
        return {"id": self.id, "task": self.task, "checks": self.checks,
                "actions": [[[name, args] for name, args in group] for group in self.actions],
                "builder": self.builder, "difficulty": self.difficulty}


def _file_check(path: str) -> dict:
    return {"type": "file_exists", "path": path}


def _cmd_check(command: str, expect: str | None = None) -> dict:
    check: dict = {"type": "cmd", "command": command, "expect_exit": 0}
    if expect is not None:
        check["expect_substring"] = expect
    return check


def _cli_spec(rng: random.Random, tag: str) -> TaskSpec:
    stem = f"scale_{tag}"
    factor, offset, arg = rng.randint(2, 9), rng.randint(1, 15), rng.randint(2, 20)
    expected = arg * factor + offset
    code = ("import sys\n\n"
            f"def transform(n):\n    return n * {factor} + {offset}\n\n"
            "if __name__ == '__main__':\n"
            "    print(transform(int(sys.argv[1])))\n")
    task = (f"Create {stem}.py that reads an integer from argv[1] and prints "
            f"{factor} times it plus {offset}. Then run it with {arg}.")
    return TaskSpec(
        id=f"cli_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"), _cmd_check(f"python {stem}.py {arg}", str(expected))],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": code})],
            [("run_shell", {"command": f"python {stem}.py {arg}"})],
            [("finish", {"summary": f"Created {stem}.py and verified it prints {expected}."})],
        ], difficulty="easy")


def _unittest_spec(rng: random.Random, tag: str) -> TaskSpec:
    stem = f"ops_{tag}"
    factor, offset = rng.randint(2, 7), rng.randint(1, 9)
    a, b = rng.randint(1, 12), rng.randint(13, 30)
    code = f"def transform(n):\n    return n * {factor} + {offset}\n"
    tests = (f"import unittest\nfrom {stem} import transform\n\n\n"
             f"class TransformTest(unittest.TestCase):\n"
             f"    def test_values(self):\n"
             f"        self.assertEqual(transform({a}), {a * factor + offset})\n"
             f"        self.assertEqual(transform({b}), {b * factor + offset})\n"
             f"        self.assertEqual(transform(0), {offset})\n\n\n"
             "if __name__ == '__main__':\n    unittest.main()\n")
    task = (f"Create {stem}.py with transform(n) returning {factor} times n plus {offset}, "
            f"and test_{stem}.py using unittest with assertEqual. "
            f"Run the tests with python -m unittest test_{stem}.")
    return TaskSpec(
        id=f"unittest_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"), _file_check(f"test_{stem}.py"),
                _cmd_check(f"python -m unittest test_{stem}", "OK")],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": code}),
             ("write_file", {"path": f"test_{stem}.py", "content": tests})],
            [("run_shell", {"command": f"python -m unittest test_{stem}"})],
            [("finish", {"summary": f"Created {stem}.py and test_{stem}.py; unittest passed."})],
        ], difficulty="medium")


def _data_spec(rng: random.Random, tag: str) -> TaskSpec:
    stem = f"tally_{tag}"
    numbers = [rng.randint(1, 20) for _ in range(rng.randint(4, 7))]
    data_name = f"{stem}.txt"
    data = "\n".join(str(n) for n in numbers) + "\n"
    script = ("import sys\n\n"
              "def main():\n"
              "    path = sys.argv[1]\n"
              "    with open(path, encoding='utf-8') as handle:\n"
              "        values = [int(line) for line in handle if line.strip()]\n"
              "    print(len(values), sum(values))\n\n"
              "if __name__ == '__main__':\n    main()\n")
    task = (f"Create {data_name} containing one integer per line, and {stem}.py that "
            f"prints the count and the sum of the integers in the file named by argv[1]. "
            f"Then run python {stem}.py {data_name}.")
    return TaskSpec(
        id=f"data_{tag}", task=task,
        checks=[_file_check(data_name), _file_check(f"{stem}.py"),
                _cmd_check(f"python {stem}.py {data_name}", f"{len(numbers)} {sum(numbers)}")],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": data_name, "content": data}),
             ("write_file", {"path": f"{stem}.py", "content": script})],
            [("run_shell", {"command": f"python {stem}.py {data_name}"})],
            [("finish", {"summary": f"Wrote {data_name} and {stem}.py; verified count and sum."})],
        ], difficulty="medium")


def _sort_filter_spec(rng: random.Random, tag: str) -> TaskSpec:
    """Sorting / filtering over a generated list; verifies via exact stdout."""
    stem = f"sort_{tag}"
    numbers = [rng.randint(-20, 20) for _ in range(rng.randint(5, 9))]
    threshold = rng.randint(-10, 10)
    # deterministic oracle: filter evens, then sort ascending
    evens = sorted(n for n in numbers if n % 2 == 0)
    expected = ",".join(str(n) for n in evens)
    code = ("import sys\n\n"
            "def filter_sort(values, threshold):\n"
            "    return sorted(n for n in values if n > threshold)\n\n"
            "if __name__ == '__main__':\n"
            "    nums = [int(x) for x in sys.argv[1].split(',')]\n"
            "    print(','.join(str(n) for n in filter_sort(nums, int(sys.argv[2]))))\n")
    filtered = sorted(n for n in numbers if n > threshold)
    expected = ",".join(str(n) for n in filtered)
    data = ",".join(str(n) for n in numbers)
    task = (f"Create {stem}.py with filter_sort(values, threshold) that returns the values "
            f"greater than {threshold} sorted ascending. Read a comma-separated list and the "
            f"threshold from argv, print the result as comma-separated values. "
            f"Run it on '{data}' with threshold {threshold}.")
    return TaskSpec(
        id=f"sort_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"),
                _cmd_check(f"python {stem}.py {data} {threshold}", expected)],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": code})],
            [("run_shell", {"command": f"python {stem}.py {data} {threshold}"})],
            [("finish", {"summary": f"Created {stem}.py; filtered+sorting verified."})],
        ], difficulty="medium")


def _str_format_spec(rng: random.Random, tag: str) -> TaskSpec:
    """String transformation / formatting; verifies via exact stdout."""
    stem = f"str_{tag}"
    word = rng.choice(["hello", "world", "sojourner", "python", "coding", "agent"])
    mode = rng.choice(["upper", "reverse", "title", "repeat"])
    n = rng.randint(2, 4)
    if mode == "upper":
        expected = word.upper()
        func = "return text.upper()"
        argv = "sys.argv[1]"
        call = word
        desc = "uppercase"
    elif mode == "reverse":
        expected = word[::-1]
        func = "return text[::-1]"
        argv = "sys.argv[1]"
        call = word
        desc = "reversed"
    elif mode == "title":
        expected = word.title()
        func = "return text.title()"
        argv = "sys.argv[1]"
        call = word
        desc = "title-case"
    else:  # repeat
        expected = word * n
        func = "return text * count"
        argv = "sys.argv[1], int(sys.argv[2])"
        call = f"{word} {n}"
        desc = f"repeated {n} times"
    code = (f"import sys\n\n"
            f"def transform(text{', count' if mode == 'repeat' else ''}):\n"
            f"    {func}\n\n"
            f"if __name__ == '__main__':\n"
            f"    print(transform({argv}))\n")
    task = (f"Create {stem}.py with transform that returns the {desc} form, "
            f"then run it with '{call}'.")
    return TaskSpec(
        id=f"str_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"),
                _cmd_check(f"python {stem}.py {call}", expected)],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": code})],
            [("run_shell", {"command": f"python {stem}.py {call}"})],
            [("finish", {"summary": f"Created {stem}.py; transform verified."})],
        ], difficulty="easy")


def _edit_fix_spec(rng: random.Random, tag: str) -> TaskSpec:
    """Fix a pre-seeded broken file: read, edit, verify (exercises edit_file)."""
    stem = f"fix_{tag}"
    target = rng.randint(2, 9)
    # seed a *wrong* transform function that the model must fix
    broken = (f"def transform(n):\n    return n * {target}  # BUG: missing offset\n")
    fixed = (f"def transform(n):\n    return n * {target} + {target}\n")
    arg = rng.randint(1, 15)
    expected = arg * target + target
    task = (f"{stem}.py already exists but its transform(n) is buggy: it returns n * {target} "
            f"instead of n * {target} + {target}. Read it, fix the bug with edit_file, then run "
            f"python -c \"from {stem} import transform; print(transform({arg}))\" and finish.")
    return TaskSpec(
        id=f"fix_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"),
                _cmd_check(f"python -c \"from {stem} import transform; print(transform({arg}))\"",
                           str(expected))],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": broken})],
            [("read_file", {"path": f"{stem}.py"})],
            [("edit_file", {"path": f"{stem}.py", "old": f"return n * {target}  # BUG: missing offset",
                            "new": f"return n * {target} + {target}"})],
            [("run_shell", {"command": f"python -c \"from {stem} import transform; print(transform({arg}))\""})],
            [("finish", {"summary": f"Fixed {stem}.py; transform({arg}) == {expected}."})],
        ], difficulty="medium")


def _json_csv_spec(rng: random.Random, tag: str) -> TaskSpec:
    """JSON <-> CSV conversion; verifies via exact stdout of a round-trip."""
    stem = f"conv_{tag}"
    n = rng.randint(3, 5)
    rows = [{"id": i, "name": f"item{i}", "score": rng.randint(0, 100)} for i in range(n)]
    import json as _json
    expected = ",".join(f"{r['id']}:{r['score']}" for r in rows)
    code = ("import csv, json, sys\n\n"
            "def csv_to_json(path):\n"
            "    with open(path, encoding='utf-8') as f:\n"
            "        return list(csv.DictReader(f))\n\n"
            "if __name__ == '__main__':\n"
            "    rows = csv_to_json(sys.argv[1])\n"
            "    print(','.join(f\"{r['id']}:{r['score']}\" for r in rows))\n")
    csv_text = "id,name,score\n" + "\n".join(f"{r['id']},{r['name']},{r['score']}" for r in rows) + "\n"
    data_name = f"{stem}.csv"
    task = (f"Create {data_name} with a CSV of id,name,score rows, and {stem}.py with "
            f"csv_to_json(path) that reads the CSV and prints 'id:score' pairs joined by commas. "
            f"Run python {stem}.py {data_name}.")
    return TaskSpec(
        id=f"conv_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"), _file_check(data_name),
                _cmd_check(f"python {stem}.py {data_name}", expected)],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": data_name, "content": csv_text}),
             ("write_file", {"path": f"{stem}.py", "content": code})],
            [("run_shell", {"command": f"python {stem}.py {data_name}"})],
            [("finish", {"summary": f"Wrote {data_name} and {stem}.py; conversion verified."})],
        ], difficulty="medium")


def _module_spec(rng: random.Random, tag: str) -> TaskSpec:
    """Multi-file library + importer: the hard rung of the curriculum.

    Requires the model to author *two* files with a cross-module import and a
    second script that consumes the first. Unlike the single-file builders this
    forces the model to keep a public name stable across a module boundary, the
    first concrete step past template-filling.
    """
    stem = f"mod_{tag}"
    lib_name, app_name = f"{stem}_math.py", f"{stem}_app.py"
    a, b = rng.randint(2, 12), rng.randint(1, 12)
    lib = (f"def add(x, y):\n    return x + y\n\n\n"
           f"def scale(n, factor={a}):\n    return n * factor\n\n\n"
           f"OFFSET = {b}\n")
    app = (f"from {stem}_math import add, scale, OFFSET\n\n"
           "if __name__ == '__main__':\n"
           "    print(add(scale(3), OFFSET))\n")
    expected = 3 * a + b
    task = (f"Create {lib_name} with add(x, y), scale(n) that multiplies by {a}, "
            f"and a module constant OFFSET={b}. Then create {app_name} that imports "
            f"add, scale and OFFSET from {stem}_math and prints add(scale(3), OFFSET). "
            f"Run python {app_name}.")
    return TaskSpec(
        id=f"module_{tag}", task=task,
        checks=[_file_check(lib_name), _file_check(app_name),
                _cmd_check(f"python {app_name}", str(expected))],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": lib_name, "content": lib}),
             ("write_file", {"path": app_name, "content": app})],
            [("run_shell", {"command": f"python {app_name}"})],
            [("finish", {"summary": f"Created {lib_name} and {app_name}; cross-module import verified."})],
        ], difficulty="hard")


def _recursion_spec(rng: random.Random, tag: str) -> TaskSpec:
    """Recursive algorithm task: the top rung of the curriculum.

    A closed-form solution (linear, no loops needed) that a model can only
    express if it reasons about a base case and a self-call. Deliberately kept
    minimal so the *structure* of recursion — not library knowledge — is what
    is being taught.
    """
    stem = f"rec_{tag}"
    base, step = rng.randint(1, 5), rng.randint(1, 5)
    n = rng.randint(5, 9)
    # sum_down(n) = base + step * (n + (n-1) + ... + 0)
    expected = base + step * (n * (n + 1) // 2)
    code = (f"def sum_down(n):\n"
            f"    if n == 0:\n"
            f"        return {base}\n"
            f"    return {step} * n + sum_down(n - 1)\n\n"
            "if __name__ == '__main__':\n"
            "    import sys\n"
            "    print(sum_down(int(sys.argv[1])))\n")
    task = (f"Create {stem}.py with a recursive function sum_down(n) that returns "
            f"{base} when n==0 and otherwise {step}*n + sum_down(n-1). "
            f"Run python {stem}.py {n}.")
    return TaskSpec(
        id=f"recursion_{tag}", task=task,
        checks=[_file_check(f"{stem}.py"),
                _cmd_check(f"python {stem}.py {n}", str(expected))],
        actions=[
            [("list_dir", {"path": "."})],
            [("write_file", {"path": f"{stem}.py", "content": code})],
            [("run_shell", {"command": f"python {stem}.py {n}"})],
            [("finish", {"summary": f"Created {stem}.py; recursion verified."})],
        ], difficulty="hard")


_BUILDERS = (_cli_spec, _unittest_spec, _data_spec,
             _sort_filter_spec, _str_format_spec, _edit_fix_spec, _json_csv_spec,
             _module_spec, _recursion_spec)
_BUILDER_NAMES = tuple(b.__name__.lstrip("_").removesuffix("_spec") for b in _BUILDERS)
_DIFFICULTIES = ("easy", "medium", "hard")

# Difficulty rung each generator family produces. The curriculum uses this to
# climb from consolidation (easy) to exploration (hard) as the model improves,
# instead of sampling every family uniformly forever.
_BUILDER_DIFFICULTY: dict[str, str] = {
    "cli": "easy", "str_format": "easy",
    "unittest": "medium", "data": "medium", "sort_filter": "medium",
    "edit_fix": "medium", "json_csv": "medium",
    "module": "hard", "recursion": "hard",
}


def generate_specs(seed: int, count: int, tag_prefix: str = "c",
                   weights: dict | None = None,
                   difficulty_weights: dict | None = None) -> list[TaskSpec]:
    """Deterministic, parameterised tasks; the same seed always yields the same specs.

    ``weights`` maps builder names ("cli", "unittest", "data") to positive floats so
    endless evolution can steer generation towards generator families that verify well.

    ``difficulty_weights`` maps "easy"/"medium"/"hard" to positive floats that scale
    every builder in that rung. The final sampling probability of a builder is its
    builder weight multiplied by its rung weight, which lets the curriculum climb the
    difficulty ladder (easy -> hard) as the model improves while still favouring the
    builders that verified reliably. Omit either map for a uniform fallback.
    """
    rng = random.Random(seed)
    names = list(_BUILDER_NAMES)
    weights = weights or {}
    difficulty_weights = difficulty_weights or {}
    builder_vals = {n: float(weights.get(n) or 0) for n in names}
    diff_vals = {d: float(difficulty_weights.get(d) or 0) for d in _DIFFICULTIES}
    pool = [n for n in names if builder_vals[n] > 0]
    if not pool:
        pool = names
        builder_vals = {n: 1.0 for n in names}
    if not any(diff_vals[d] > 0 for d in _DIFFICULTIES):
        diff_vals = {d: 1.0 for d in _DIFFICULTIES}
    # combined weight = builder weight x rung weight (never zero for pooled builders)
    combined = {n: builder_vals[n] * diff_vals[_BUILDER_DIFFICULTY[n]] for n in pool}
    total = sum(combined.values())
    if total <= 0.0:
        # The builder weights and difficulty weights selected *disjoint* rungs
        # (e.g. only ``cli`` pooled, but its "easy" rung weighted zero). Every
        # combined weight is then zero and the weighted sampler below would
        # silently degenerate to "always the first builder" — generating tasks
        # whose rung was explicitly excluded. Fall back to a uniform difficulty
        # mix so the caller's builder selection still takes effect, but no
        # zero-weighted difficulty is silently honoured.
        diff_vals = {d: 1.0 for d in _DIFFICULTIES}
        combined = {n: builder_vals[n] * diff_vals[_BUILDER_DIFFICULTY[n]] for n in pool}
        total = sum(combined.values())
    specs: list[TaskSpec] = []
    for index in range(max(0, count)):
        pick = rng.random() * total
        acc = 0.0
        name = pool[-1]
        for n in pool:
            acc += combined[n]
            if pick <= acc:
                name = n
                break
        spec = _BUILDERS[names.index(name)](rng, f"{tag_prefix}{seed}x{index}")
        spec.builder = name
        specs.append(spec)
    return specs


def curriculum(state_dir: Path | str, history_limit: int = 6) -> dict | None:
    """Steering weights from recent synthesis pass rates; None means uniform.

    Generators whose oracle tasks verify reliably produce most of the training
    pool; unreliable ones are down-weighted (never removed, so exploration keeps
    discovering whether they became viable again).
    """
    entries = read_jsonl(Path(state_dir) / "history.jsonl")
    agg: dict[str, list[int]] = {}
    for e in entries:
        if not isinstance(e, dict) or e.get("mode") != "full":
            continue
        stats = (e.get("synthesis") or {}).get("per_builder") or {}
        for name, stat in stats.items():
            cell = agg.setdefault(str(name), [0, 0])
            cell[0] += int(stat.get("verified") or 0)
            cell[1] += int(stat.get("generated") or 0)
    weights: dict[str, float] = {}
    for name, (verified, generated) in agg.items():
        if generated <= 0:
            continue
        weights[name] = round(0.4 + verified / generated, 3)
    return weights or None


def difficulty_mix(state: dict | None) -> dict[str, float]:
    """Difficulty rung quotas that climb as the model improves.

    The curriculum should start on easy tasks (consolidate the tool-call
    protocol) and shift toward hard tasks (multi-file, recursive) as the best
    model's completion rate rises. No measured baseline -> a gentle easy-heavy
    start; a model that already completes most held-out tasks -> hard-heavy.

    Returns ``{"easy": w, "medium": w, "hard": w}`` with positive weights.
    """
    best = state or {}
    metrics = normalise_metrics(best.get("best"))
    completion = metrics["completion_rate"]  # 0..1, defaults to 0
    # Smooth climb: easy weight decays, hard weight grows with completion.
    easy = round(max(0.25, 1.0 - completion), 3)
    hard = round(min(1.0, 0.25 + completion), 3)
    medium = round(max(0.35, 1.0 - abs(completion - 0.5)), 3)  # anchored, peaks mid-progress
    # Floor each rung so the curriculum never abandons a difficulty entirely.
    return {"easy": max(0.1, easy), "medium": max(0.1, medium), "hard": max(0.1, hard)}


# --------------------------------------------------------------------------
# 2. verification by replaying actions through the real tool executor
# --------------------------------------------------------------------------

def _reason_for(name: str, args: dict) -> str:
    """Deterministic, short 'think before acting' reasoning for a tool step.

    Injected as the assistant ``content`` that precedes a tool call, so the SFT
    pool teaches the model to *plan* rather than emit bare tool_calls. The text
    is derived purely from the action (no RNG), keeping synthesis reproducible
    and dedup stable. Kept terse and action-grounded so a 1.5B model can imitate
    it without drifting into format theatre.
    """
    if name == "list_dir":
        return f"I'll check what is already in '{args.get('path', '.')}' first."
    if name == "read_file":
        return f"I need to read '{args.get('path', '')}' before changing anything."
    if name == "write_file":
        return f"I'll write '{args.get('path', '')}' with the intended content."
    if name == "edit_file":
        return "I'll fix just the buggy line instead of rewriting the whole file."
    if name == "run_shell":
        cmd = str(args.get("command", "")).split("\n")[0]
        return f"Now I'll run '{cmd}' to verify the result."
    if name == "finish":
        return "The task is done and verified; I'll report the outcome."
    return "Proceeding with the next step."


def replay_spec(spec: TaskSpec, workspace: Path) -> tuple[list[dict], dict]:
    """Replay the oracle actions and return (SFT transcript, verification report)."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(workspace, Policy(workspace, "auto"))
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": spec.task},
    ]
    tool_ok = True
    for group in spec.actions:
        calls = [{"id": f"call_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                for i, (name, args) in enumerate(group, 1)]
        # A single reasoning line for the whole turn (group) so the model learns
        # to think once then act, rather than a chain per call.
        reasoning = _reason_for(group[0][0], group[0][1])
        messages.append({"role": "assistant", "content": reasoning, "tool_calls": calls})
        for call, (name, args) in zip(calls, group):
            if name == "finish":
                content = json.dumps({"ok": True, "output": str(args.get("summary", ""))},
                                    ensure_ascii=False)
            else:
                result = execute(name, args, ctx)
                content = result.as_text()
                if not result.ok:
                    tool_ok = False
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "name": name, "content": content})
    report = {"tool_ok": tool_ok, "checks": summarize(run_checks(workspace, spec.checks))}
    return messages, report


def transcript_key(messages: list[dict]) -> str:
    """Hash the *trainable* content (system/user task + assistant turns).

    Tool results are non-trainable under --assistant-only and can contain
    environment noise (directory listings, absolute paths, timings). Hashing
    only the prompt + assistant actions means a replay of the same task is
    recognised as the same example even if the workspace was not pristine.
    """
    parts = [json.dumps(m, ensure_ascii=False, sort_keys=True)
             for m in messages if m.get("role") in ("system", "user", "assistant")]
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def verify_specs(specs: list[TaskSpec], workdir: Path) -> tuple[list[dict], list[dict]]:
    """Return (verified SFT records, per-task reports), always in a fresh tree."""
    # A pristine tree per call keeps the first list_dir output deterministic.
    workdir = Path(workdir) / f"run_{time.time_ns()}"
    workdir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    reports: list[dict] = []
    for spec in specs:
        messages, report = replay_spec(spec, workdir / spec.id / "ws")
        passed = report["tool_ok"] and report["checks"]["ok"]
        entry = {"id": spec.id, "passed": passed, **report}
        if passed:
            records.append({"messages": messages, "meta": {
                "source": "synthesis", "id": spec.id, "key": transcript_key(messages)}})
        else:
            entry["reason"] = ("tool call failed" if not report["tool_ok"]
                              else "checks did not pass")
        reports.append(entry)
    return records, reports


# --------------------------------------------------------------------------
# 3. SFT pool accumulation (deterministic dedup)
# --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def record_key(record: dict) -> str:
    if record.get("messages"):
        return transcript_key(record["messages"])
    return hashlib.sha256(str(record.get("text", "")).encode("utf-8")).hexdigest()


def append_verified(path: Path, records: list[dict]) -> int:
    """Append non-duplicate verified records; return the number newly written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {record_key(r) for r in read_jsonl(path)}
    fresh = [r for r in records if record_key(r) not in existing]
    if fresh:
        with path.open("a", encoding="utf-8") as sink:
            for record in fresh:
                sink.write(json.dumps({"messages": record["messages"]}, ensure_ascii=False) + "\n")
    return len(fresh)


def build_dataset(seed_path: Path, auto_path: Path, out_path: Path) -> dict:
    """Merge seed SFT + auto SFT into one deduplicated jsonl for this cycle."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    kept: list[dict] = []
    duplicates = 0
    for source in (Path(seed_path), Path(auto_path)):
        for record in read_jsonl(source):
            key = record_key(record)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            kept.append({"messages": record["messages"]} if record.get("messages")
                        else {"text": record.get("text", "")})
    with out_path.open("w", encoding="utf-8") as sink:
        for record in kept:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"examples": len(kept), "duplicates": duplicates, "out": str(out_path)}


# --------------------------------------------------------------------------
# 4. promotion gate and persistent state
# --------------------------------------------------------------------------

def normalise_metrics(raw: dict | None) -> dict:
    raw = raw or {}
    total = max(1, int(raw.get("total", 1)))
    passed = int(raw.get("passed", 0))
    completed = int(raw.get("completed", raw.get("passed", 0)))
    return {"passed": passed, "completed": completed, "total": total,
            "pass_rate": passed / total, "completion_rate": completed / total,
            "best_eval_loss": raw.get("best_eval_loss")}


def quality(metrics: dict | None) -> tuple[float, float, float | None]:
    m = normalise_metrics(metrics)
    loss = m["best_eval_loss"]
    # None means "not measured": it must not win or lose a loss tiebreak.
    loss_score = -float(loss) if isinstance(loss, (int, float)) else None
    return (m["pass_rate"], m["completion_rate"], loss_score)


def should_promote(best: dict | None, candidate: dict, min_delta: float = 0.0) -> tuple[bool, str]:
    """Promote only on a strict improvement, with eval-loss as the final tiebreak.

    Without a measured baseline, a candidate that passed zero held-out tasks is
    never promoted: "completed the loop" alone is not evidence of improvement.
    """
    if best is None and candidate.get("passed", 0) == 0:
        return False, ("no baseline measurement and zero verified passes; "
                       "keeping the previous model (use --eval-baseline to measure it)")
    b, c = quality(best), quality(candidate)
    if c[0] > b[0] + min_delta + 1e-12:
        return True, f"pass rate {b[0]:.3f} -> {c[0]:.3f}"
    if abs(c[0] - b[0]) < 1e-12 and c[1] > b[1] + 1e-12:
        return True, f"same pass rate, completion {b[1]:.3f} -> {c[1]:.3f}"
    if (c[:2] == b[:2] and c[2] is not None and b[2] is not None
            and c[2] > b[2] + 1e-12):
        return True, f"same task score, eval loss improved ({-b[2]:.4f} -> {-c[2]:.4f})"
    return False, f"no improvement over best (pass {b[0]:.3f}, completion {b[1]:.3f})"


def default_state(best_model: str) -> dict:
    return {"version": 1, "cycles": 0, "best": None, "best_model": best_model,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def load_state(path: Path, best_model: str) -> dict:
    path = Path(path)
    if not path.is_file():
        return default_state(best_model)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_state(best_model)
    state.setdefault("best_model", best_model)
    state.setdefault("best", None)
    state.setdefault("cycles", 0)
    return state


def save_state(path: Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_history(path: Path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# 5. the full cycle
# --------------------------------------------------------------------------

@dataclass
class EvolutionConfig:
    root: Path = ROOT
    cycles: int = 1
    dry_run: bool = False
    per_cycle: int = 6
    seed: int = 42
    base_model: str = "models/DeepSeek-R1-Distill-Qwen-1.5B"
    seed_sft: str = "data/sft.jsonl"
    auto_sft: str = "data/auto_sft.jsonl"
    state_dir: str = "evolution"
    best_model: str = "checkpoints/sojourner-lora-merged"
    epochs: float = 2.0
    max_steps: int = -1
    lr: float = 1.5e-4
    max_len: int = 1024          # 6 GB Pascal cards OOM above ~1024 tokens
    grad_accum: int = 2
    eval_limit: int = 4
    eval_max_steps: int = 8
    eval_pool: str | None = None  # evaluate against a persistent task pool instead of seed_tasks
    samples: int = 1
    device: str = "cuda"
    self_play: bool = False
    self_play_attempts: int = 1
    self_play_synthesize: bool = True  # reuse the 9-family synthesizer instead of the fixed task file
    self_play_count: int = 8           # tasks to synthesize when self_play_synthesize is on
    grpo: bool = False          # RL-refine the SFT candidate with GRPO before promotion
    grpo_steps: int = 4         # GRPO policy update steps per refinement
    eval_baseline: bool = False
    min_delta: float = 0.0
    endless: bool = False       # keep evolving until STOP / stall limit
    stall_limit: int = 3        # stop after N consecutive cycles without promotion (0 = never)
    quiet: bool = False
    log: list[str] = field(default_factory=list)

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p


def _log(config: EvolutionConfig, message: str) -> None:
    config.log.append(message)
    if not config.quiet:
        print(f"[evolve] {message}", flush=True)


def _run(config: EvolutionConfig, cmd: list[str], log_path: Path) -> subprocess.CompletedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _log(config, "$ " + " ".join(str(part) for part in cmd))
    proc = subprocess.run([str(part) for part in cmd], cwd=str(config.root),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0 and not config.quiet:
        tail = "\n".join((proc.stdout or "").splitlines()[-12:])
        print(tail, flush=True)
    return proc


def _collect_self_play(config: EvolutionConfig, cycle_dir: Path, model: str, cycle: int) -> None:
    """Append verified real rollouts from the current best model to the auto SFT pool.

    By default the rollouts run on freshly synthesised tasks (the same 9 families
    that feed ``generate_specs``), so self-play explores a parameterised task
    distribution rather than replaying a fixed hand-written list.
    """
    cmd = [sys.executable, "train/self_play.py", "--local-model", str(config.path(model)),
           "--attempts", str(config.self_play_attempts), "--samples", str(config.samples),
           "--out", str(config.path(config.auto_sft)), "--append",
           "--workdir", str(cycle_dir / "selfplay_runs")]
    if config.self_play_synthesize:
        cmd += ["--synthesize", "--count", str(config.self_play_count),
                "--seed", str(config.seed + cycle * 1009)]
    _run(config, cmd, cycle_dir / "self_play.log")


def _train_candidate(config: EvolutionConfig, cycle_dir: Path, data_path: Path) -> tuple[Path | None, dict]:
    output = cycle_dir / "lora"
    cmd = [sys.executable, "train/train_lora.py",
           "--base", config.base_model, "--data", str(data_path), "--output", str(output),
           "--epochs", str(config.epochs), "--max-steps", str(config.max_steps),
           "--lr", str(config.lr), "--max-len", str(config.max_len),
           "--grad-accum", str(config.grad_accum),
           "--val-ratio", "0.15", "--assistant-only", "--merge",
           "--early-stop-patience", "2", "--seed", str(config.seed)]
    proc = _run(config, cmd, cycle_dir / "train.log")
    summary_path = output / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    merged = output.with_name(output.name + "-merged")
    if proc.returncode != 0 or not (merged / "config.json").is_file():
        _log(config, f"training failed (exit {proc.returncode}); see {cycle_dir / 'train.log'}")
        return None, summary
    return merged, summary


def _evaluate_candidate(config: EvolutionConfig, cycle_dir: Path, model: Path) -> dict | None:
    workdir = cycle_dir / "eval_runs"
    cmd = [sys.executable, "train/eval_agent.py", "--local-model", str(model),
           "--limit", str(config.eval_limit), "--max-steps", str(config.eval_max_steps),
           "--samples", str(config.samples), "--device", config.device,
           "--workdir", str(workdir)]
    if config.eval_pool:
        cmd += ["--pool", str(config.path(config.eval_pool))]
    _run(config, cmd, cycle_dir / "eval.log")
    reports = sorted(workdir.glob("*/report.json"))
    if not reports:
        _log(config, "evaluation produced no report.json")
        return None
    raw = json.loads(reports[-1].read_text(encoding="utf-8"))
    metrics = normalise_metrics(raw)
    metrics["model"] = raw.get("model")
    metrics["report"] = str(reports[-1])
    return metrics


def _rl_refine_candidate(config: EvolutionConfig, cycle_dir: Path, model: Path) -> Path | None:
    """RL-refine a freshly SFT'd candidate with GRPO; return the refined adapter dir.

    Runs ``train/train_grpo.py`` on ``model`` (the merged SFT checkpoint) against
    the persistent task pool, then merges nothing further — GRPO writes its own
    adapter. Returns the output directory on success, or ``None`` (in which case
    the caller falls back to the SFT candidate). This is the "SFT cold-start →
    RL" second stage of the loop, and is opt-in via ``--grpo``.
    """
    out = cycle_dir / "grpo"
    cmd = [sys.executable, "train/train_grpo.py", "--base", str(model),
           "--pool", str(config.path(config.eval_pool or "data/task_pool.jsonl")),
           "--steps", str(config.grpo_steps), "--out", str(out),
           "--workdir", str(cycle_dir / "grpo_runs"), "--seed", str(config.seed)]
    if config.device == "cpu":
        cmd += ["--temperature", "0.0"]
    proc = _run(config, cmd, cycle_dir / "grpo.log")
    if proc.returncode != 0 or not (out / "adapter_config.json").is_file():
        _log(config, f"GRPO refinement failed (exit {proc.returncode}); keeping SFT candidate")
        return None
    return out


def run_cycle(config: EvolutionConfig, cycle: int, state: dict,
              weights: dict | None = None,
              difficulty_weights: dict | None = None) -> dict:
    """Run one evolution cycle and return its history entry."""
    state_dir = config.path(config.state_dir)
    cycle_dir = state_dir / f"cycle_{cycle:03d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    tag_seed = config.seed + cycle * 997
    entry: dict = {"cycle": cycle, "mode": "verify-only" if config.dry_run else "full",
                   "seed": tag_seed, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "dir": str(cycle_dir)}

    specs = generate_specs(tag_seed, config.per_cycle, tag_prefix=f"c{cycle}_",
                           weights=weights, difficulty_weights=difficulty_weights)
    records, reports = verify_specs(specs, cycle_dir / "synthesis")
    new = append_verified(config.path(config.auto_sft), records)
    per_builder: dict[str, dict] = {}
    per_difficulty: dict[str, dict] = {}
    for spec, report in zip(specs, reports):
        cell = per_builder.setdefault(spec.builder, {"generated": 0, "verified": 0})
        cell["generated"] += 1
        if report.get("passed"):
            cell["verified"] += 1
        dcell = per_difficulty.setdefault(spec.difficulty, {"generated": 0, "verified": 0})
        dcell["generated"] += 1
        if report.get("passed"):
            dcell["verified"] += 1
    entry["synthesis"] = {"generated": len(specs), "verified": len(records),
                          "new_examples": new, "reports": reports,
                          "per_builder": per_builder, "per_difficulty": per_difficulty,
                          "difficulty_weights": difficulty_weights}
    (cycle_dir / "synthesis.json").write_text(
        json.dumps(entry["synthesis"], ensure_ascii=False, indent=2), encoding="utf-8")
    _log(config, f"cycle {cycle}: verified {len(records)}/{len(specs)} synthesised tasks, "
                 f"{new} new SFT examples")

    dataset = build_dataset(config.path(config.seed_sft), config.path(config.auto_sft),
                            cycle_dir / "sft.jsonl")
    entry["dataset"] = dataset
    _log(config, f"dataset: {dataset['examples']} examples ({dataset['duplicates']} duplicates dropped)")

    if config.dry_run:
        entry["decision"] = {"promoted": False, "reason": "dry-run: no training or evaluation"}
        entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        append_history(state_dir / "history.jsonl", entry)
        return entry

    if config.self_play:
        _collect_self_play(config, cycle_dir, state["best_model"], cycle)
        dataset = build_dataset(config.path(config.seed_sft), config.path(config.auto_sft),
                                cycle_dir / "sft.jsonl")
        entry["dataset"] = dataset

    merged, summary = _train_candidate(config, cycle_dir, Path(dataset["out"]))
    entry["training"] = summary
    if merged is None:
        entry["decision"] = {"promoted": False, "reason": "training failed"}
        entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        append_history(state_dir / "history.jsonl", entry)
        return entry

    metrics = _evaluate_candidate(config, cycle_dir, merged)
    entry["evaluation"] = metrics
    if metrics is None:
        entry["decision"] = {"promoted": False, "reason": "evaluation failed"}
        entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        append_history(state_dir / "history.jsonl", entry)
        return entry
    if summary.get("best_eval_loss") is not None:
        metrics["best_eval_loss"] = summary["best_eval_loss"]

    # Optional second stage: RL-refine the SFT candidate with GRPO, then re-eval.
    if config.grpo:
        refined = _rl_refine_candidate(config, cycle_dir, merged)
        entry["grpo"] = {"refined": refined is not None,
                         "steps": config.grpo_steps}
        if refined is not None:
            rl_metrics = _evaluate_candidate(config, cycle_dir, refined)
            entry["grpo_evaluation"] = rl_metrics
            if rl_metrics is not None and rl_metrics.get("pass_rate", 0) >= metrics.get("pass_rate", 0):
                _log(config, "GRPO refinement matched or beat SFT; promoting the RL model")
                metrics = rl_metrics
                merged = refined
            else:
                _log(config, "GRPO refinement did not improve; promoting the SFT candidate")

    promoted, reason = should_promote(state.get("best"), metrics, config.min_delta)
    entry["decision"] = {"promoted": promoted, "reason": reason,
                         "previous_best": state.get("best")}
    if promoted:
        state["best"] = {k: metrics[k] for k in ("passed", "completed", "total",
                                                    "pass_rate", "completion_rate", "best_eval_loss")}
        try:
            state["best_model"] = merged.relative_to(config.root).as_posix()
        except ValueError:
            state["best_model"] = merged.as_posix()
        state["best_cycle"] = cycle
    state["cycles"] = cycle
    save_state(state_dir / "state.json", state)
    _log(config, f"eval passed {metrics['passed']}/{metrics['total']} "
                 f"(completed {metrics['completed']}); promote={promoted}: {reason}")
    entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    append_history(state_dir / "history.jsonl", entry)
    return entry


def _measure_baseline(config: EvolutionConfig, state_dir: Path, state: dict) -> None:
    """Evaluate the current best model once so promotion compares like with like."""
    if state.get("best") is not None:
        return
    model = config.path(state["best_model"])
    if not (model / "config.json").is_file():
        _log(config, f"baseline model missing, skipping baseline eval: {model}")
        return
    _log(config, f"measuring baseline on the same held-out subset: {model}")
    metrics = _evaluate_candidate(config, state_dir / "baseline", model)
    if metrics is None:
        return
    state["best"] = {k: metrics[k] for k in ("passed", "completed", "total",
                                              "pass_rate", "completion_rate", "best_eval_loss")}
    state["baseline_model"] = state["best_model"]
    save_state(state_dir / "state.json", state)
    append_history(state_dir / "history.jsonl", {
        "type": "baseline", "model": state["best_model"], "metrics": state["best"],
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    _log(config, f"baseline: passed {metrics['passed']}/{metrics['total']}, "
                 f"completed {metrics['completed']}/{metrics['total']}")


def evolve(config: EvolutionConfig) -> list[dict]:
    state_dir = config.path(config.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(state_dir / "state.json", config.best_model)
    # best_model is stored relative to the project root so the state file stays portable.
    if config.eval_baseline and not config.dry_run:
        _measure_baseline(config, state_dir, state)
    start = state.get("cycles", 0)
    entries: list[dict] = []
    stop_path = state_dir / "STOP"
    stalled = 0
    cycle = start
    while True:
        if not config.endless and len(entries) >= config.cycles:
            break
        if stop_path.is_file():
            stop_path.unlink(missing_ok=True)
            _log(config, "STOP file detected; endless evolution paused — "
                         "start another run (or delete the file) to continue")
            break
        weights = curriculum(state_dir) if config.endless else None
        difficulty_weights = difficulty_mix(state) if config.endless else None
        if config.endless and weights:
            _log(config, "curriculum weights from recent pass rates: " +
                 ", ".join(f"{k}={v}" for k, v in sorted(weights.items())))
        if config.endless and difficulty_weights:
            _log(config, "difficulty mix from current best: " +
                 ", ".join(f"{k}={v}" for k, v in sorted(difficulty_weights.items())))
        cycle += 1
        entry = run_cycle(config, cycle, state, weights=weights,
                          difficulty_weights=difficulty_weights)
        entries.append(entry)
        if not config.endless:
            continue
        if (entry.get("decision") or {}).get("promoted"):
            stalled = 0
        else:
            stalled += 1
            if config.stall_limit > 0 and stalled >= config.stall_limit:
                _log(config, f"no promotion in {stalled} consecutive cycles; "
                             f"stopping endless evolution (stall_limit={config.stall_limit})")
                break
    if config.dry_run:
        save_state(state_dir / "state.json", state)
    _log(config, f"done: {len(entries)} cycle(s), state -> {state_dir / 'state.json'}, "
                 f"best model -> {state['best_model']}")
    return entries
