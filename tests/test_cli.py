"""Offline tests for the CLI entry point (no model, no GPU, no network).

The CLI is the project's front door and most of its logic is argument parsing
and command dispatch — all verifiable without loading a model. The heavy
``_cmd_run`` / ``_cmd_serve`` / ``_cmd_evolve`` bodies that need a real model
are exercised through their *dispatch* and *dry-run / error* branches instead.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner import cli  # noqa: E402


class BuildParserTests(unittest.TestCase):
    def test_every_subcommand_dispatch_target(self):
        parser = cli.build_parser()
        cases = {
            "run": ["run", "do a thing"],
            "export": ["export", "trace.jsonl", "-o", "out.jsonl"],
            "serve": ["serve", "--local-model", "m", "--port", "8765"],
            # launch reuses the serve handler with --open pre-set.
            "launch": (["launch", "--port", "8765"], "_cmd_serve"),
            "web": ["web"],
            "evolve": ["evolve", "--dry-run"],
        }
        for command, spec in cases.items():
            argv, expected_func = (spec if isinstance(spec, tuple)
                                   else (spec, f"_cmd_{command}"))
            args = parser.parse_args(argv)
            self.assertEqual(args.command, command)
            self.assertTrue(callable(args.func), f"{command} has a func")
            self.assertEqual(args.func.__name__, expected_func)

    def test_run_defaults(self):
        args = cli.build_parser().parse_args(["run", "task here"])
        self.assertEqual(args.mode, "ask")
        self.assertEqual(args.max_steps, 12)
        self.assertEqual(args.device, "cuda")
        self.assertIsNone(args.local_model)

    def test_evolve_exposes_grpo_and_selfplay_flags(self):
        args = cli.build_parser().parse_args(
            ["evolve", "--grpo", "--grpo-steps", "6", "--self-play",
             "--self-play-count", "12", "--eval-pool", "data/task_pool.jsonl"])
        self.assertTrue(args.grpo)
        self.assertEqual(args.grpo_steps, 6)
        self.assertTrue(args.self_play)
        self.assertEqual(args.self_play_count, 12)
        self.assertEqual(args.eval_pool, "data/task_pool.jsonl")

    def test_unknown_command_is_rejected(self):
        with self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["nope"])


class EventPrinterTests(unittest.TestCase):
    def test_step_with_tool_calls(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli._event_printer({
                "type": "step", "step": 1,
                "tool_calls": [{"name": "write_file", "arguments": {"path": "x.py"}}],
            })
        out = buf.getvalue()
        self.assertIn("[step 1]", out)
        self.assertIn("write_file", out)

    def test_step_without_tools(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli._event_printer({"type": "step", "step": 2, "tool_calls": []})
        self.assertIn("answer without tools", buf.getvalue())

    def test_tool_result_status(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli._event_printer({"type": "tool_result", "name": "run_shell",
                                "ok": False, "output": "line1\nline2"})
        out = buf.getvalue()
        self.assertIn("run_shell", out)
        self.assertIn("FAILED", out)
        self.assertIn("line1 | line2", out)  # newlines collapsed


class ApprovalTests(unittest.TestCase):
    def test_yes(self):
        with mock.patch("builtins.input", return_value="y"):
            self.assertTrue(cli._interactive_approval("do it?"))

    def test_no(self):
        with mock.patch("builtins.input", return_value="n"):
            self.assertFalse(cli._interactive_approval("do it?"))

    def test_eof_denies(self):
        with mock.patch("builtins.input", side_effect=EOFError):
            self.assertFalse(cli._interactive_approval("do it?"))


class ExportCommandTests(unittest.TestCase):
    def _write_trace(self, path: Path, success: bool, n_msgs: int = 3):
        messages = [{"role": "user", "content": f"m{i}"} for i in range(n_msgs)]
        event = {"type": "transcript", "success": success, "messages": messages}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(__import__("json").dumps(event) + "\n", encoding="utf-8")

    def test_export_success_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_trace(root / "t.jsonl", success=True)
            args = mock.Mock(trace=str(root / "t.jsonl"), out=str(root / "o.jsonl"))
            self.assertEqual(cli._cmd_export(args), 0)
            self.assertTrue((root / "o.jsonl").is_file())

    def test_export_missing_trace(self):
        args = mock.Mock(trace="/does/not/exist", out="/tmp/o.jsonl")
        self.assertEqual(cli._cmd_export(args), 1)


class RunCommandTests(unittest.TestCase):
    def test_run_dispatches_to_agent_and_reflects_success(self):
        with mock.patch("sojourner.cli.OpenAICompatLLM") as LLM, \
             mock.patch("sojourner.cli.Agent") as Agent, \
             mock.patch("sojourner.cli.Policy") as Policy:
            result = mock.Mock(success=True, steps=1, final="ok", trace_path="/t")
            Agent.return_value.run.return_value = result
            args = mock.Mock(workspace=".", local_model=None, base_url=None,
                             api_key=None, model=None, max_new_tokens=512,
                             samples=1, temperature=0.7, device="cuda",
                             mode="ask", max_steps=12, trace_dir=None, quiet=True)
            self.assertEqual(cli._cmd_run(args), 0)

    def test_run_failure_returns_one(self):
        with mock.patch("sojourner.cli.OpenAICompatLLM"), \
             mock.patch("sojourner.cli.Agent") as Agent, \
             mock.patch("sojourner.cli.Policy"):
            Agent.return_value.run.return_value = mock.Mock(
                success=False, steps=1, final="bad", trace_path="/t")
            args = mock.Mock(workspace=".", local_model=None, base_url=None,
                             api_key=None, model=None, max_new_tokens=512,
                             samples=1, temperature=0.7, device="cuda",
                             mode="full", max_steps=12, trace_dir=None, quiet=True)
            self.assertEqual(cli._cmd_run(args), 1)


class EvolveCommandTests(unittest.TestCase):
    def test_dry_run_evolve_returns_zero_when_entries_exist(self):
        # _cmd_evolve does `from .evolution import evolve`, so patch the source.
        with mock.patch("sojourner.evolution.evolve", return_value=[{"ok": True}]):
            args = mock.Mock(cycles=1, dry_run=True, per_cycle=2, seed=42,
                             base="b", seed_sft="s", auto_sft="a", state_dir="st",
                             best_model="bm", epochs=2.0, max_steps=-1, lr=1e-4,
                             max_len=1024, grad_accum=2, eval_limit=4,
                             eval_max_steps=8, eval_pool=None, samples=1,
                             device="cuda", self_play=False, self_play_attempts=1,
                             self_play_synthesize=True, self_play_count=8,
                             grpo=False, grpo_steps=4, eval_baseline=False,
                             min_delta=0.0, quiet=True, endless=False, stall_limit=3)
            self.assertEqual(cli._cmd_evolve(args), 0)

    def test_baseline_only_returns_zero_with_zero_cycles(self):
        with mock.patch("sojourner.evolution.evolve", return_value=[]):
            args = mock.Mock(cycles=0, dry_run=True, per_cycle=2, seed=42,
                             base="b", seed_sft="s", auto_sft="a", state_dir="st",
                             best_model="bm", epochs=2.0, max_steps=-1, lr=1e-4,
                             max_len=1024, grad_accum=2, eval_limit=4,
                             eval_max_steps=8, eval_pool=None, samples=1,
                             device="cuda", self_play=False, self_play_attempts=1,
                             self_play_synthesize=True, self_play_count=8,
                             grpo=False, grpo_steps=4, eval_baseline=True,
                             min_delta=0.0, quiet=True, endless=False, stall_limit=3)
            self.assertEqual(cli._cmd_evolve(args), 0)

    def test_empty_result_without_baseline_returns_one(self):
        with mock.patch("sojourner.evolution.evolve", return_value=[]):
            args = mock.Mock(cycles=1, dry_run=True, per_cycle=2, seed=42,
                             base="b", seed_sft="s", auto_sft="a", state_dir="st",
                             best_model="bm", epochs=2.0, max_steps=-1, lr=1e-4,
                             max_len=1024, grad_accum=2, eval_limit=4,
                             eval_max_steps=8, eval_pool=None, samples=1,
                             device="cuda", self_play=False, self_play_attempts=1,
                             self_play_synthesize=True, self_play_count=8,
                             grpo=False, grpo_steps=4, eval_baseline=False,
                             min_delta=0.0, quiet=True, endless=False, stall_limit=3)
            self.assertEqual(cli._cmd_evolve(args), 1)


class ServeCommandTests(unittest.TestCase):
    def test_missing_local_model_reports_and_returns_one(self):
        # A nonexistent checkpoint must be rejected before touching torch/model.
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no-model"
            args = mock.Mock(local_model=str(missing), max_new_tokens=512,
                             samples=1, temperature=0.7, device="cuda",
                             model_name="m", host="127.0.0.1", port=8765, api_key=None)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli._cmd_serve(args), 1)

    def test_serve_rejects_model_without_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            # directory exists but has no config.json -> still "not found"
            empty = Path(tmp) / "model"
            empty.mkdir()
            args = mock.Mock(local_model=str(empty), max_new_tokens=512,
                             samples=1, temperature=0.7, device="cuda",
                             model_name="m", host="127.0.0.1", port=8765, api_key=None)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli._cmd_serve(args), 1)


class WebCommandTests(unittest.TestCase):
    def test_web_uses_port_env_and_binds(self):
        fake_httpd = mock.Mock()
        fake_httpd.server_address = ("127.0.0.1", 9999)
        with mock.patch.dict("os.environ", {"PORT": "9000"}, clear=False), \
             mock.patch("sojourner.web.server.build_server", return_value=fake_httpd):
            args = mock.Mock(port=None, host=None, open=False)
            # serve_forever raises KeyboardInterrupt -> _cmd_web returns 0 cleanly
            fake_httpd.serve_forever.side_effect = KeyboardInterrupt
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli._cmd_web(args), 0)
            fake_httpd.server_close.assert_called_once()

    def test_web_explicit_port_overrides_env(self):
        fake_httpd = mock.Mock()
        fake_httpd.server_address = ("127.0.0.1", 7000)
        with mock.patch.dict("os.environ", {"PORT": "9000"}, clear=False), \
             mock.patch("sojourner.web.server.build_server", return_value=fake_httpd) as bs:
            args = mock.Mock(port=7000, host=None, open=False)
            fake_httpd.serve_forever.side_effect = KeyboardInterrupt
            with redirect_stdout(io.StringIO()):
                cli._cmd_web(args)
            self.assertEqual(bs.call_args[1]["port"], 7000)


class MainDispatchTests(unittest.TestCase):
    def test_main_dispatches_to_selected_command(self):
        with mock.patch.object(cli, "build_parser") as bp:
            args = mock.Mock(func=mock.Mock(return_value=7))
            bp.return_value.parse_args.return_value = args
            self.assertEqual(cli.main(["export", "x", "-o", "y"]), 7)
            args.func.assert_called_once_with(args)

    def test_interactive_approval_keyboard_interrupt_denies(self):
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt):
            self.assertFalse(cli._interactive_approval("do it?"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
