"""Job runner for Sojourner's environment-verified self-evolution loop.

Reuses the exact CLI entrypoint (``python -m sojourner.cli evolve``) so the web UI
and the terminal share one implementation, one promotion gate and one state file.
No external model or API token is ever involved.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from ..evolution import append_verified

ROOT = Path(__file__).resolve().parents[2]
MAX_LOG_LINES = 200
MODES = frozenset(("dry-run", "baseline", "full", "endless"))
STOP_FILE = "STOP"
MAX_IMPORT_RECORDS = 500
_ROLES = frozenset(("system", "user", "assistant", "tool"))


def _validate_transcript(record: object) -> str | None:
    """Return an error message for an invalid SFT transcript, or None if valid."""
    if not isinstance(record, dict):
        return "记录必须是 JSON 对象"
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return "缺少非空 messages 数组"
    has_assistant = False
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in _ROLES:
            return "每条消息必须是含合法 role（system/user/assistant/tool）的对象"
        if message.get("role") == "assistant":
            has_assistant = True
            calls = message.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                return "assistant.tool_calls 必须是数组"
            if not message.get("content") and not calls:
                return "assistant 消息不能为空（内容或 tool_calls 至少一项）"
    if not has_assistant:
        return "至少需要一条 assistant 消息"
    return None


def _jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class EvolutionManager:
    """Single-flight background runner with a bounded log buffer and live SSE reads."""

    def __init__(self, root: Path | None = None, enabled: bool | None = None,
                 public_host: bool = False):
        self.root = Path(root) if root else ROOT
        if enabled is None:
            # Enabled by default only for loopback deployments; public hosts must opt in.
            env = os.environ.get("SOJOURNER_EVOLUTION")
            enabled = _bool_env("SOJOURNER_EVOLUTION", False) if env else not public_host
        self.enabled = bool(enabled)
        self._lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self._proc: subprocess.Popen | None = None

    def state_dir(self) -> Path:
        return self.root / "evolution"

    def state(self) -> dict:
        try:
            data = json.loads((self.state_dir() / "state.json").read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def history(self, limit: int = 20) -> list[dict]:
        entries = _jsonl(self.state_dir() / "history.jsonl")
        return entries[-limit:][::-1]

    def counts(self) -> dict:
        def lines(name: str) -> int:
            try:
                return sum(1 for line in (self.root / name).read_text(encoding="utf-8").splitlines()
                           if line.strip())
            except OSError:
                return 0
        return {
            "seed_sft": lines("data/sft.jsonl"),
            "auto_sft": lines("data/auto_sft.jsonl"),
            "total_sft": lines("data/sft.jsonl") + lines("data/auto_sft.jsonl"),
        }

    def stats(self) -> dict:
        """Aggregate per-builder synthesis quality and promotion counts from history.

        Mirrors ``sojourner.evolution.curriculum`` (weight = 0.4 + pass rate) so the
        web UI can show exactly how the next endless run will steer task generation.
        """
        state = self.state()
        agg: dict[str, list[int]] = {}
        promotions = 0
        full_cycles = 0
        for entry in _jsonl(self.state_dir() / "history.jsonl"):
            if not isinstance(entry, dict):
                continue
            if (entry.get("decision") or {}).get("promoted"):
                promotions += 1
            per_builder = (entry.get("synthesis") or {}).get("per_builder") or {}
            if per_builder:
                full_cycles += 1
            for name, cell in per_builder.items():
                bucket = agg.setdefault(str(name), [0, 0])
                bucket[0] += int(cell.get("verified") or 0)
                bucket[1] += int(cell.get("generated") or 0)
        builders: dict[str, dict] = {}
        weights: dict[str, float] = {}
        for name, (verified, generated) in sorted(agg.items()):
            rate = verified / generated if generated else 0.0
            builders[name] = {"generated": generated, "verified": verified,
                              "pass_rate": round(rate, 3)}
            weights[name] = round(0.4 + rate, 3)
        return {"cycles": int(state.get("cycles") or 0), "promotions": promotions,
                "full_cycles": full_cycles, "per_builder": builders,
                "curriculum_weights": weights or None}

    def import_sft(self, records: object) -> dict:
        """Human-in-the-loop bridge: append externally verified transcripts to the pool.

        Every record is shape-checked and deduplicated with the same ``record_key``
        hashing used by the synthesis engine, so imported data can never corrupt
        the auto SFT pool and replays of the same transcript count as duplicates.
        """
        if not self.enabled:
            raise PermissionError("自进化执行未启用：在公开部署时请设置 SOJOURNER_EVOLUTION=1，或在本地回环地址运行")
        if not isinstance(records, list) or not records:
            raise ValueError("records 必须是非空数组")
        if len(records) > MAX_IMPORT_RECORDS:
            raise ValueError(f"单次最多导入 {MAX_IMPORT_RECORDS} 条记录")
        valid: list[dict] = []
        errors: list[dict] = []
        for index, record in enumerate(records):
            message = _validate_transcript(record)
            if message:
                errors.append({"index": index, "error": message})
            else:
                valid.append(record)
        imported = 0
        if valid:
            imported = append_verified(self.root / "data" / "auto_sft.jsonl", valid)
        return {"received": len(records), "accepted": len(valid), "imported": imported,
                "duplicates": len(valid) - imported, "invalid": len(errors),
                "errors": errors[:20]}

    def capabilities(self) -> dict:
        return {
            "merged_model": (self.root / "checkpoints/sojourner-lora-merged/config.json").is_file(),
            "base_model": (self.root / "models/DeepSeek-R1-Distill-Qwen-1.5B/config.json").is_file(),
            "trainer": (self.root / "train/train_lora.py").is_file(),
        }

    def status(self) -> dict:
        with self._lock:
            running = next((j for j in self.jobs.values() if j["status"] in ("queued", "running")), None)
            jobs = list(self.jobs.values())[-8:][::-1]
        return {
            "enabled": self.enabled,
            "running": running["id"] if running else None,
            "modes": sorted(MODES),
            "state": self.state(),
            "stats": self.stats(),
            "history": self.history(),
            "counts": self.counts(),
            "capabilities": self.capabilities(),
            "jobs": jobs,
            "note": "环境验证式自改进：合成任务 → 真实工具执行校验 → SFT 去重合并 → LoRA 训练 → 同一校验评测 → 仅严格改善才晋升。全程本地，不调用外部模型或平台 token。",
        }

    def get_job(self, jid: str) -> dict | None:
        with self._lock:
            return dict(self.jobs.get(jid) or {}) or None

    def _command(self, mode: str, opts: dict) -> list[str]:
        cmd = [sys.executable, "-m", "sojourner.cli", "evolve"]
        per_cycle = max(1, min(24, int(opts.get("per_cycle", 6))))
        seed = int(opts.get("seed", 42))
        cmd += ["--per-cycle", str(per_cycle), "--seed", str(seed)]
        # Pin every relative path to this manager's root: the CLI resolves relative
        # paths against the repo root, which would leak test runs into a real checkout.
        cmd += ["--state-dir", str(self.root / "evolution"),
                "--auto-sft", str(self.root / "data/auto_sft.jsonl"),
                "--seed-sft", str(self.root / "data/sft.jsonl"),
                "--best-model", str(self.root / "checkpoints/sojourner-lora-merged"),
                "--base", str(self.root / "models/DeepSeek-R1-Distill-Qwen-1.5B")]
        if mode == "dry-run":
            cmd += ["--dry-run", "--cycles", str(max(1, min(5, int(opts.get("cycles", 1)))))]
        elif mode == "baseline":
            cmd += ["--cycles", "0", "--eval-baseline",
                    "--eval-limit", str(max(1, min(8, int(opts.get("eval_limit", 2))))),
                    "--eval-max-steps", str(max(1, min(32, int(opts.get("eval_max_steps", 4)))))]
        else:
            full_args = ["--eval-baseline",
                         "--max-steps", str(max(1, min(100, int(opts.get("max_steps", 12))))),
                         "--max-len", "1024", "--grad-accum", "2",
                         "--eval-limit", str(max(1, min(8, int(opts.get("eval_limit", 2))))),
                         "--eval-max-steps", str(max(1, min(32, int(opts.get("eval_max_steps", 4)))))]
            if opts.get("device") == "cpu":
                full_args += ["--device", "cpu"]
            if mode == "endless":
                cmd += ["--endless", "--stall-limit",
                        str(max(1, min(10, int(opts.get("stall_limit", 3)))))] + full_args
            else:
                cmd += ["--cycles", "1"] + full_args
        return cmd

    def start(self, payload: dict) -> dict:
        mode = str(payload.get("mode") or "dry-run")
        if mode not in MODES:
            raise ValueError("mode must be dry-run, baseline, full or endless")
        if not self.enabled:
            raise PermissionError("自进化执行未启用：在公开部署时请设置 SOJOURNER_EVOLUTION=1，或在本地回环地址运行")
        with self._lock:
            if any(j["status"] in ("queued", "running") for j in self.jobs.values()):
                raise RuntimeError("已有自进化任务在运行，请等待完成或先停止")
            jid = uuid.uuid4().hex[:12]
            job = {
                "id": jid, "mode": mode, "status": "queued",
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "finished": None,
                "exit_code": None, "lines": [], "command": None, "result": None,
            }
            self.jobs[jid] = job

        # A stale STOP file (e.g. after a killed endless run) must not abort the new run.
        if mode == "endless":
            try:
                (self.state_dir() / STOP_FILE).unlink(missing_ok=True)
            except OSError:
                pass

        try:
            cmd = self._command(mode, payload)
        except (TypeError, ValueError, OverflowError) as exc:
            with self._lock:
                job.update(status="failed", finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                           lines=[f"参数错误：{exc}"])
            raise ValueError(str(exc)) from exc

        with self._lock:
            job["command"] = " ".join(cmd)
            job["status"] = "running"
        threading.Thread(target=self._execute, args=(jid, cmd), daemon=True).start()
        return dict(job)

    def _append(self, jid: str, text: str) -> None:
        with self._lock:
            job = self.jobs[jid]
            for line in text.splitlines() or [""]:
                job["lines"].append(line[:500])
            if len(job["lines"]) > MAX_LOG_LINES:
                job["lines"] = job["lines"][-MAX_LOG_LINES:]

    def _execute(self, jid: str, cmd: list[str]) -> None:
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(self.root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                     "PYTHONPATH": str(self.root) + os.pathsep + os.environ.get("PYTHONPATH", "")},
            )
            with self._lock:
                self._proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                self._append(jid, line.rstrip("\r\n"))
            code = proc.wait()
        except Exception as exc:
            self._append(jid, f"任务启动失败：{exc}")
            code = -1
        finally:
            with self._lock:
                self._proc = None
                job = self.jobs[jid]
                job["exit_code"] = code
                job["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                if job["status"] == "running":
                    job["status"] = "done" if code == 0 else "failed"
                if job["status"] != "cancelled":
                    hist = self.history(limit=1)
                    job["result"] = hist[0] if hist else None
                final_status = job["status"]
            # Never call a lock-acquiring helper while holding the lock.
            self._append(jid, f"[runner] status={final_status} exit={code}")

    def cancel(self, jid: str) -> dict:
        with self._lock:
            job = self.jobs.get(jid)
            if job is None:
                raise KeyError("job not found")
            if job["status"] not in ("queued", "running"):
                return dict(job)
            job["status"] = "cancelled"
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return dict(job)
        if job["mode"] == "endless":
            # Graceful stop: the endless loop checks a STOP file between cycles so
            # the current cycle finishes cleanly and state stays consistent.
            try:
                self.state_dir().mkdir(parents=True, exist_ok=True)
                (self.state_dir() / STOP_FILE).write_text(
                    time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
                self._append(jid, "[runner] STOP file written; the loop will halt after the current cycle")
            except OSError as exc:
                self._append(jid, f"[runner] could not write STOP file: {exc}")
            try:
                proc.wait(timeout=5)
                return dict(job)
            except subprocess.TimeoutExpired:
                # Still mid-cycle (training/eval can take minutes): let it stop itself.
                self._append(jid, "[runner] graceful stop requested; it will take effect at the next cycle boundary")
                return dict(job)
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
        self._append(jid, "[runner] cancelled by user")
        return dict(job)
