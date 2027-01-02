"""Offline tests for the GRPO core maths (no model, no GPU).

These verify the group-relative advantage normalisation and the clipped
surrogate + KL loss that underpin the RL loop, using plain floats so they run
on any platform. The torch path is exercised separately and skipped when
torch is unavailable.
"""

from __future__ import annotations

import math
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
