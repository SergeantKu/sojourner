"""Offline tests for the GRPO core maths (no model, no GPU).

These verify the group-relative advantage normalisation and the clipped
surrogate + KL loss that underpin the RL loop, using plain floats so they run
on any platform. The torch path is exercised separately and skipped when
torch is unavailable.
"""

from __future__ import annotations

import math
import tempfile
import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sojourner.grpo import grpo_advantage, grpo_loss, grpo_loss_torch  # noqa: E402


class AdvantageTests(unittest.TestCase):
    def test_group_relative_normalisation(self):
        adv = grpo_advantage([0.0, 1.0, 2.0, 3.0])
        self.assertEqual(len(adv), 4)
        self.assertAlmostEqual(sum(adv), 0.0, places=9)  # zero-mean
        self.assertGreater(adv[-1], 0.0)                 # best reward -> positive
        self.assertLess(adv[0], 0.0)                     # worst reward -> negative
        # monotonic: higher reward -> higher advantage
        self.assertEqual(adv, sorted(adv))

    def test_degenerate_groups_are_safe(self):
        self.assertEqual(grpo_advantage([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])
        self.assertEqual(grpo_advantage([]), [])
        self.assertEqual(grpo_advantage([1.0]), [0.0])  # single-rollout group


class LossTests(unittest.TestCase):
    def test_positive_advantage_encourages(self):
        # ratio=1 (p==p_old), adv=+1 -> surrogate -1, no KL -> loss -1
        loss = grpo_loss([-1.0], [-1.0], [1.0], kl_coef=0.0)
        self.assertAlmostEqual(loss, -1.0, places=9)

    def test_negative_advantage_penalises(self):
        loss = grpo_loss([-1.0], [-1.0], [-1.0], kl_coef=0.0)
        self.assertAlmostEqual(loss, 1.0, places=9)

    def test_clipping_caps_large_ratios(self):
        # p=0, p_old=-2 -> ratio ~7.39, clipped to 1.2 -> surrogate -1.2
        loss = grpo_loss([0.0], [-2.0], [1.0], clip_eps=0.2, kl_coef=0.0)
        self.assertAlmostEqual(loss, -1.2, places=6)

    def test_kl_term_is_nonnegative_and_grows(self):
        def kl(ref, p):
            # loss = surrogate(-1 when adv=1, ratio=1) + kl_coef * KL
            return grpo_loss([p], [p], [1.0], kl_coef=1.0, ref_logprobs=[ref]) + 1.0
        self.assertAlmostEqual(kl(-1.0, -1.0), 0.0, places=9)  # ref == p -> KL 0
        self.assertGreater(kl(-3.0, -1.0), kl(-1.0, -1.0))     # divergence grows

    def test_empty_input(self):
        self.assertEqual(grpo_loss([], [], []), 0.0)

    def test_length_mismatch_raises(self):
        # logprobs/old_logprobs/advantages are token-aligned per rollout; a
        # mismatch is a real data bug that zip() would silently truncate,
        # yielding a loss averaged over the wrong subset.
        with self.assertRaises(ValueError):
            grpo_loss([-1.0, -0.5], [-1.0], [1.0])
        with self.assertRaises(ValueError):
            grpo_loss([-1.0], [-1.0, -0.5], [1.0, 0.5])

    def test_short_ref_logprobs_degrades_to_no_kl(self):
        # A reference list shorter than the rollout list must not raise
        # IndexError; the missing KL entries simply contribute zero, matching
        # the "reference unavailable for this rollout" semantics used by the
        # training loop when a ref score could not be produced.
        loss = grpo_loss([-1.0, -0.5, 0.0], [-1.0, -1.0, -1.0],
                         [1.0, 0.5, -0.5], kl_coef=1.0, ref_logprobs=[-1.0])
        # Only the first token has a ref (KL 0 since ref == p); others: KL 0.
        expected = grpo_loss([-1.0, -0.5, 0.0], [-1.0, -1.0, -1.0],
                             [1.0, 0.5, -0.5], kl_coef=1.0,
                             ref_logprobs=[-1.0, -0.5, 0.0])
        self.assertAlmostEqual(loss, expected, places=9)

    def test_missing_ref_logprobs_is_zero_kl(self):
        # ref_logprobs=None disables KL entirely and equals an all-zero ref
        # with identical p == p_old (KL is 0 when ref == p).
        no_kl = grpo_loss([-1.0], [-1.0], [1.0], kl_coef=1.0)
        self.assertAlmostEqual(no_kl, -1.0, places=9)

    def test_none_ref_entry_degrades_to_zero_kl(self):
        # A None element inside the reference list (reference unscored for that
        # rollout) must contribute zero KL, not raise TypeError.
        with_none = grpo_loss([-1.0, -0.5], [-1.0, -1.0], [1.0, -1.0],
                              kl_coef=1.0, ref_logprobs=[-1.0, None])
        # Equivalent: ref == p for the None position (KL 0 there), same as a
        # ref value equal to that token's logprob.
        expected = grpo_loss([-1.0, -0.5], [-1.0, -1.0], [1.0, -1.0],
                             kl_coef=1.0, ref_logprobs=[-1.0, -0.5])
        self.assertAlmostEqual(with_none, expected, places=9)


class TorchLossTests(unittest.TestCase):
    def test_matches_scalar_and_backprops(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        p = torch.tensor([-1.0, -0.5, 0.0], requires_grad=True)
        p_old = torch.tensor([-1.0, -1.0, -1.0])
        adv = torch.tensor([1.0, 0.5, -0.5])
        ref = torch.tensor([-1.0, -0.5, 0.1])
        tensor_loss = grpo_loss_torch(p, p_old, adv, ref)
        scalar_loss = grpo_loss([-1.0, -0.5, 0.0], [-1.0, -1.0, -1.0],
                                [1.0, 0.5, -0.5], ref_logprobs=[-1.0, -0.5, 0.1])
        self.assertAlmostEqual(float(tensor_loss), scalar_loss, places=5)
        tensor_loss.backward()
        self.assertIsNotNone(p.grad)
        self.assertEqual(p.grad.shape, p.shape)


class TrainGrpoUpdateTests(unittest.TestCase):
    """Offline tests for the GRPO training-loop update (no model, no GPU).

    ``grpo_update`` lives in ``train/train_grpo.py`` and drives the real policy
    step; here we exercise its two-stage importance-ratio semantics with a
    no-op optimizer so the maths stays verifiable without loading a model.
    """

    class _NoOpOpt:
        def zero_grad(self):
            pass

        def step(self):
            pass

    def _groups(self):
        # Two task groups whose within-group rewards differ, so advantages are
        # non-degenerate; the second group is the "easy" pass and the first the
        # "hard" fail, giving a cross-group gradient once merged.
        g1 = [{"reward": 1.0, "logprob": -1.0}, {"reward": 0.0, "logprob": -1.1}]
        g2 = [{"reward": 1.0, "logprob": -0.8}, {"reward": 0.0, "logprob": -0.9}]
        return [g1, g2]

    def test_full_ratio_is_nonzero(self):
        from train.train_grpo import grpo_update
        # new log-probs differ from old -> ratio != 1 -> non-zero loss.
        new_logprobs = [[-1.3, -0.8], [-1.0, -1.2]]
        loss = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.0, None,
                           new_logprobs=new_logprobs)
        self.assertNotEqual(loss, 0.0)

    def test_degraded_ratio_is_honest(self):
        from train.train_grpo import grpo_update
        # No new log-probs -> ratio == 1; the merged advantage is zero-mean so
        # the surrogate cancels to 0.0. This documents the honest fallback.
        loss = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.0, None)
        self.assertEqual(loss, 0.0)

    def test_kl_raises_loss(self):
        from train.train_grpo import grpo_update
        new_logprobs = [[-1.3, -0.8], [-1.0, -1.2]]
        ref_logprobs = [[-0.95, -1.05], [-0.75, -0.85]]
        no_kl = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.0, None,
                            new_logprobs=new_logprobs)
        with_kl = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.04,
                              ref_logprobs, new_logprobs=new_logprobs)
        self.assertGreater(with_kl, no_kl)

    def test_empty_usable_is_safe(self):
        from train.train_grpo import grpo_update
        loss = grpo_update([[{"reward": 1.0, "logprob": None}]], self._NoOpOpt(),
                           0.2, 0.0, None)
        self.assertEqual(loss, 0.0)

    def test_partial_ref_group_does_not_crash(self):
        # One task group has reference log-probs, the other is None (the
        # reference model failed to score it). The reference list must stay
        # parallel to the rollout list — a skipped entry would misalign the KL
        # term against the wrong rollout and crash the tensor path on a length
        # mismatch. The missing group's KL placeholder makes its KL zero.
        from train.train_grpo import grpo_update
        new_logprobs = [[-1.3, -0.8], [-1.0, -1.2]]
        ref_logprobs = [[-0.95, -1.05], None]
        loss = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.04,
                           ref_logprobs, new_logprobs=new_logprobs)
        self.assertNotEqual(loss, 0.0)  # ran to completion, no exception
        self.assertTrue(isinstance(loss, float))

    def test_partial_ref_group_equals_full_only_on_scored_group(self):
        # The None group contributes zero KL; its placeholder must not change
        # the KL of the *scored* group. Comparing against a fully-scored run
        # where the None group's refs equal its own p_new (KL == 0) confirms
        # the placeholder is exactly "ref == p_new".
        from train.train_grpo import grpo_update
        new_logprobs = [[-1.3, -0.8], [-1.0, -1.2]]
        partial_ref = [[-0.95, -1.05], None]
        # Second group's refs set equal to its p_new -> its KL is zero, matching
        # the placeholder behaviour of the None group.
        full_ref = [[-0.95, -1.05], [-1.0, -1.2]]
        loss_partial = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.04,
                                   partial_ref, new_logprobs=new_logprobs)
        loss_full = grpo_update(self._groups(), self._NoOpOpt(), 0.2, 0.04,
                                full_ref, new_logprobs=new_logprobs)
        self.assertAlmostEqual(loss_partial, loss_full, places=6)

    def test_tensor_new_logprobs_keeps_gradient(self):
        """A real --full-ratio step must not detach the current-policy log-probs.

        When ``new_logprobs`` carries torch tensors (as ``score_sequence(grad=True)``
        returns), grpo_update must ``torch.stack`` them so the importance ratio
        keeps a gradient path back to the policy parameters. Detaching here would
        silently make --full-ratio a no-op (gradient zero, no weight update).
        """
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from train.train_grpo import grpo_update

        # Two groups of two rollouts; new log-probs are leaves with grad enabled,
        # standing in for the current-policy log pi_new scored with gradients.
        new_logprobs = [
            [torch.tensor(-1.3, requires_grad=True), torch.tensor(-0.8, requires_grad=True)],
            [torch.tensor(-1.0, requires_grad=True), torch.tensor(-1.2, requires_grad=True)],
        ]

        class GradOpt:
            def __init__(self):
                self.stepped = False
            def zero_grad(self):
                pass
            def step(self):
                self.stepped = True

        opt = GradOpt()
        loss = grpo_update(self._groups(), opt, 0.2, 0.0, None,
                           new_logprobs=new_logprobs)
        self.assertNotEqual(loss, 0.0)
        self.assertTrue(opt.stepped)
        # At least one new log-prob must have received a non-zero gradient, proof
        # the ratio is wired into the graph rather than detached into constants.
        # (Not *every* one: PPO's clipped surrogate zeroes the gradient on tokens
        # whose ratio lands outside the clip band — that is the point of clipping.)
        grads = [float(t.grad) for row in new_logprobs for t in row]
        self.assertTrue(all(g is not None for g in grads))
        self.assertTrue(any(g != 0.0 for g in grads))

    def test_mixed_tensor_float_new_logprobs_keeps_gradient(self):
        """Mixed tensor/float new_logprobs (scoring failure degrades to a float)
        still stack into a differentiable graph for the tensor entries."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from train.train_grpo import grpo_update

        new_logprobs = [
            [torch.tensor(-1.3, requires_grad=True), -0.8],  # one float (degraded)
            [torch.tensor(-1.0, requires_grad=True), -1.2],
        ]

        class GradOpt:
            def __init__(self):
                self.stepped = False
            def zero_grad(self):
                pass
            def step(self):
                self.stepped = True

        opt = GradOpt()
        loss = grpo_update(self._groups(), opt, 0.2, 0.0, None,
                           new_logprobs=new_logprobs)
        self.assertNotEqual(loss, 0.0)
        self.assertTrue(opt.stepped)
        # The tensor entries still carry a (non-null) gradient; the float entries
        # are constants. At least one tensor entry is non-zero.
        self.assertIsNotNone(new_logprobs[0][0].grad)
        self.assertIsNotNone(new_logprobs[1][0].grad)
        grads = [float(new_logprobs[0][0].grad), float(new_logprobs[1][0].grad)]
        self.assertTrue(any(g != 0.0 for g in grads))

    def test_no_torch_returns_numeric_loss_without_stepping(self):
        """Without torch the step degrades to a numeric loss and no optimizer call.

        ``grpo_update`` imports torch lazily; when it is unavailable (the CI
        ``--no-deps`` environment, or any offline caller), the function must still
        return the *numeric* GRPO loss — so the maths stays verifiable — but must
        not touch the optimizer, since there is no differentiable graph to step.
        """
        import sys
        from unittest import mock
        from train.train_grpo import grpo_update

        class TrackingOpt:
            def __init__(self):
                self.zero_grad_calls = 0
                self.step_calls = 0

            def zero_grad(self):
                self.zero_grad_calls += 1

            def step(self):
                self.step_calls += 1

        opt = TrackingOpt()
        groups = [[{"reward": 1.0, "logprob": -1.0},
                   {"reward": 0.0, "logprob": -1.1}]]
        # Setting sys.modules["torch"] to None makes the lazy `import torch`
        # raise ImportError, hitting the documented no-torch fallback.
        with mock.patch.dict(sys.modules, {"torch": None}):
            loss = grpo_update(groups, opt, 0.2, 0.0, None,
                               new_logprobs=[[-1.3, -0.8]])
        self.assertIsInstance(loss, float)
        self.assertNotEqual(loss, 0.0)          # numeric loss still computed
        self.assertEqual(opt.zero_grad_calls, 0)  # optimizer untouched
        self.assertEqual(opt.step_calls, 0)


class ScoreSequenceValidationTests(unittest.TestCase):
    """The log-prob scorer rejects non-assistant final turns without a model."""

    def test_requires_assistant_final_message(self):
        from sojourner.local_hf import LocalHFLLM
        # We never load a model: the validation fires before any forward pass.
        # Build a bare instance by bypassing __init__ (no torch/model touched).
        instance = object.__new__(LocalHFLLM)
        with self.assertRaises(ValueError):
            instance.score_sequence([])
        with self.assertRaises(ValueError):
            instance.score_sequence([{"role": "user", "content": "hi"}])


class RolloutRewardTests(unittest.TestCase):
    """The GRPO rollout reward contract, exercised offline with a fake model.

    ``rollout_reward`` is the seam between the agent loop and the RL update: it
    turns a trajectory into a sparse ``{reward, logprob}`` signal. Here we fake
    the ``Agent`` (never loading a model) and assert the exact contract:
    reward is 1.0 only when the run both succeeds *and* passes every check,
    and ``logprob`` degrades to ``None`` rather than raising when scoring fails.
    """

    class _FakeLLM:
        """A ChatModel stand-in whose ``score_sequence`` we control per-test."""

        def __init__(self, score: float | None = -1.5, raise_on_score: bool = False):
            self._score = score
            self._raise = raise_on_score
            self.scored_messages = None

        def chat(self, messages, tools=None, temperature=0.2):
            raise AssertionError("chat() must not be called; Agent is mocked")

        def score_sequence(self, messages, grad=False):
            self.scored_messages = messages
            if self._raise:
                raise RuntimeError("scoring failed")
            return self._score

    @staticmethod
    def _run_result(success=True, messages=None, steps=2):
        from sojourner.agent import RunResult
        if messages is None:
            messages = [{"role": "assistant", "content": "done"}]
        return RunResult(final="done", success=success, steps=steps, messages=messages)

    def test_success_and_passing_checks_yields_unit_reward(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM(score=-1.5)
        task = {"id": "t1", "task": "make x", "checks": [{"type": "file_exists", "path": "x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "t1" / "attempt0"
            with mock.patch("train.train_grpo.Agent") as AgentCls, \
                 mock.patch("train.train_grpo.run_checks", return_value=[(True, "file_exists x")]):
                AgentCls.return_value.run.return_value = self._run_result()
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            self.assertEqual(out["reward"], 1.0)
            self.assertAlmostEqual(out["logprob"], -1.5)
            self.assertNotIn("error", out)
            # the scorer received the final assistant turn
            self.assertEqual(llm.scored_messages[-1]["role"], "assistant")

    def test_failed_check_yields_zero_reward(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM(score=-1.5)
        task = {"id": "t1", "task": "make x", "checks": [{"type": "file_exists", "path": "x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch("train.train_grpo.Agent") as AgentCls, \
                 mock.patch("train.train_grpo.run_checks", return_value=[(False, "file_exists x")]):
                AgentCls.return_value.run.return_value = self._run_result(success=True)
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            self.assertEqual(out["reward"], 0.0)

    def test_incomplete_run_yields_zero_reward(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM(score=-1.5)
        task = {"id": "t1", "task": "make x", "checks": []}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch("train.train_grpo.Agent") as AgentCls, \
                 mock.patch("train.train_grpo.run_checks", return_value=[]):
                # success=False, and all_pass([]) is False anyway (no checks).
                AgentCls.return_value.run.return_value = self._run_result(success=False)
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            self.assertEqual(out["reward"], 0.0)

    def test_agent_exception_degrades_to_zero_with_error(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM()
        task = {"id": "t1", "task": "make x"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch("train.train_grpo.Agent") as AgentCls:
                AgentCls.return_value.run.side_effect = RuntimeError("boom")
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            self.assertEqual(out["reward"], 0.0)
            self.assertIsNone(out["logprob"])
            self.assertEqual(out["messages"], [])
            self.assertIn("boom", out["error"])

    def test_scoring_failure_degrades_logprob_to_none(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM(raise_on_score=True)
        task = {"id": "t1", "task": "make x", "checks": [{"type": "file_exists", "path": "x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch("train.train_grpo.Agent") as AgentCls, \
                 mock.patch("train.train_grpo.run_checks", return_value=[(True, "ok")]):
                AgentCls.return_value.run.return_value = self._run_result()
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            # reward still 1.0 (checks passed) but the log-prob is honest None.
            self.assertEqual(out["reward"], 1.0)
            self.assertIsNone(out["logprob"])

    def test_non_assistant_final_turn_skips_scoring(self):
        from train.train_grpo import rollout_reward
        from unittest import mock
        llm = self._FakeLLM(score=-1.5)
        task = {"id": "t1", "task": "make x", "checks": [{"type": "file_exists", "path": "x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            msgs = [{"role": "user", "content": "hi"}]  # no assistant final turn
            with mock.patch("train.train_grpo.Agent") as AgentCls, \
                 mock.patch("train.train_grpo.run_checks", return_value=[(True, "ok")]):
                AgentCls.return_value.run.return_value = self._run_result(messages=msgs)
                out = rollout_reward(llm, task, root / "t1", 0, 42, max_steps=6)
            self.assertEqual(out["reward"], 1.0)
            self.assertIsNone(out["logprob"])  # never called score_sequence
            self.assertIsNone(llm.scored_messages)


class TrainGrpoMainTests(unittest.TestCase):
    """The GRPO training-loop entry point, smoke-tested via --dry-run.

    ``main()`` short-circuits on ``--dry-run`` *before* importing torch or
    loading a model, so the loop's plan/exit code is verifiable offline — this
    is exactly what CI will run. We also pin the argument defaults so the
    documented flags can't silently drift.
    """

    def _run_main(self, argv):
        from unittest import mock
        from train.train_grpo import main
        import sys as _sys
        from io import StringIO
        buf = StringIO()
        with mock.patch.object(_sys, "argv", ["train_grpo.py"] + argv), \
             mock.patch.object(_sys, "stdout", buf):
            code = main()
        return code, buf.getvalue()

    def test_dry_run_exits_zero_without_model(self):
        code, out = self._run_main(["--dry-run", "--base", "m", "--steps", "5"])
        self.assertEqual(code, 0)
        self.assertIn("dry-run", out)
        self.assertIn("steps=5", out)

    def test_dry_run_reports_kl_off_by_default(self):
        code, out = self._run_main(["--dry-run", "--base", "m"])
        self.assertEqual(code, 0)
        self.assertIn("(KL off)", out)  # no --ref -> reference disabled

    def test_parse_args_defaults(self):
        from train.train_grpo import parse_args
        args = parse_args(["--base", "m"])
        self.assertEqual(args.group_size, 4)
        self.assertEqual(args.batch_tasks, 4)
        self.assertEqual(args.steps, 10)
        self.assertAlmostEqual(args.clip_eps, 0.2)
        self.assertAlmostEqual(args.kl_coef, 0.04)
        self.assertFalse(args.dry_run)
        self.assertFalse(args.full_ratio)

    def test_parse_args_full_ratio_and_ref(self):
        from train.train_grpo import parse_args
        args = parse_args(["--base", "m"])
        self.assertIsNone(args.ref)
        self.assertFalse(args.full_ratio)  # honest default: ratio=1 fallback
        args2 = parse_args(["--base", "m", "--full-ratio", "--ref", "r"])
        self.assertTrue(args2.full_ratio)
        self.assertEqual(args2.ref, "r")

    def test_main_requires_torch(self):
        """Without torch, main() must exit 1 with a clear message (no model load)."""
        from unittest import mock
        from train.train_grpo import main
        from io import StringIO
        import sys as _sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            # Point --pool at a temp path so the (now earlier) grow step cannot
            # write into the repo's data/ directory as a side effect.
            pool = Path(tmp) / "pool.jsonl"
            buf = StringIO()
            with mock.patch.object(_sys, "argv",
                                   ["train_grpo.py", "--base", "m", "--steps", "1",
                                    "--pool", str(pool)]), \
                 mock.patch.object(_sys, "stdout", buf), \
                 mock.patch.dict("sys.modules", {"torch": None}):
                code = main()
        self.assertEqual(code, 1)
        self.assertIn("torch is required", buf.getvalue())

    def test_main_grows_empty_pool(self):
        """An empty/missing pool is synthesised *before* the torch gate.

        Growing the pool is pure data generation (no model, no torch), so it
        must happen even when torch is absent. We simulate the no-torch CI
        environment and assert the pool is still grown before main() bails out
        with the "torch required" exit.
        """
        from unittest import mock
        from train.train_grpo import main
        from io import StringIO
        import sys as _sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            pool = Path(tmp) / "pool.jsonl"
            buf = StringIO()
            with mock.patch.object(_sys, "argv",
                                   ["train_grpo.py", "--base", "m", "--pool", str(pool),
                                    "--pool-count", "4", "--steps", "1"]), \
                 mock.patch.object(_sys, "stdout", buf), \
                 mock.patch.dict("sys.modules", {"torch": None}):
                code = main()
            # The pool is grown (data path works without torch) ...
            self.assertTrue(pool.is_file())
            self.assertGreater(len(pool.read_text(encoding="utf-8").splitlines()), 0)
            self.assertIn("pool empty", buf.getvalue())
            # ... but the training loop still refuses to run without torch.
            self.assertEqual(code, 1)
            self.assertIn("torch is required", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
