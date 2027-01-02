"""Group Relative Policy Optimization (GRPO) — the math, dependency-light.

Sojourner's RL loop uses GRPO (DeepSeekMath, 2024) rather than PPO-with-a-critic:
the critic is replaced by a *group-relative* baseline — for each task we sample a
group of rollouts, score them with the environment verifier (``sojourner.checks``),
and normalise those scores *within the group*. This removes the value network that
PPO needs, which is exactly what makes GRPO feasible on a small single GPU.

This module holds only the differentiable/statistical core so it can be unit-tested
offline (no model, no GPU). It deliberately does NOT import ``torch`` at module
level: ``grpo_advantage`` and ``grpo_loss`` accept plain Python floats/lists and
return floats, while ``grpo_loss_torch`` is the tensor version used inside a real
training step. Keeping the scalar path torch-free lets CI run the maths on any
platform.

References:
    - DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open LLMs
      (arXiv:2402.03300), Section on GRPO.
    - The clipped surrogate objective follows PPO (Schulman et al., 2017); GRPO
      adds a KL penalty to a reference policy instead of a learned value function.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def grpo_advantage(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Group-relative advantages: ``(r - mean) / std`` within one group.

    This is the heart of GRPO: instead of an absolute reward, each rollout's
    advantage is its z-score inside the group it was sampled with. A group of
    identical rewards yields all-zero advantages (std -> 0), so a degenerate
    group never produces a spurious gradient.

    ``eps`` guards the standard deviation against division by zero.
    """
    rewards = [float(r) for r in rewards]
    if not rewards:
        return []
    if len(rewards) == 1:
        # A single-rollout group has no relative signal; advantage is 0.
        return [0.0]
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var + eps)
    return [(r - mean) / std for r in rewards]


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def grpo_loss(logprobs: Sequence[float], old_logprobs: Sequence[float],
              advantages: Sequence[float], clip_eps: float = 0.2,
              kl_coef: float = 0.04,
              ref_logprobs: Sequence[float] | None = None) -> float:
    """Scalar GRPO surrogate loss (mean over tokens/steps).

    For each token with current log-prob ``p``, old (behaviour) log-prob
    ``p_old`` and advantage ``A``::

        ratio   = exp(p - p_old)
        clipped = clamp(ratio, 1-eps, 1+eps)
        L       = -min(ratio * A, clipped * A) + kl_coef * KL

    ``KL`` uses the k3 estimator ``exp(ref - p) - (ref - p) - 1`` (unbiased and
    non-negative), which is what GRPO implementations use in place of the exact
    forward KL; ``ref_logprobs`` may be omitted to disable the KL term (e.g. when
    no reference policy is loaded).
    """
    logprobs = list(logprobs)
    old_logprobs = list(old_logprobs)
    advantages = list(advantages)
    if not logprobs:
        return 0.0
    # These three are token-aligned per rollout: a length mismatch is a real
    # data bug (a missing token or a mis-sized advantage). zip() would silently
    # truncate to the shortest and return a loss averaged over the wrong subset,
    # so fail loudly instead of training on corrupted alignment.
    if not (len(logprobs) == len(old_logprobs) == len(advantages)):
        raise ValueError(
            f"length mismatch in GRPO inputs: logprobs={len(logprobs)}, "
            f"old_logprobs={len(old_logprobs)}, advantages={len(advantages)}")
    refs = list(ref_logprobs) if ref_logprobs is not None else None
    total = 0.0
    n = 0
    for idx, (p, p_old, adv) in enumerate(zip(logprobs, old_logprobs, advantages, strict=True)):
        ratio = math.exp(p - p_old)
        clipped = _clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        surrogate = -min(ratio * adv, clipped * adv)
        kl = 0.0
        if refs is not None:
            # Index by position, not a separate counter, so a reference list
            # shorter than the rollout list degrades to "no KL" for the
            # missing entries instead of raising an IndexError mid-step.
            # A ``None`` element (the reference could not be scored for that
            # rollout) likewise contributes zero KL, matching the "reference
            # unavailable" semantics of the training loop.
            if idx < len(refs) and refs[idx] is not None:
                ref = refs[idx]
                log_ratio = ref - p
                kl = math.exp(log_ratio) - log_ratio - 1.0
        total += surrogate + kl_coef * kl
        n += 1
    return total / n


def grpo_loss_torch(logprobs, old_logprobs, advantages, ref_logprobs=None,
                    clip_eps: float = 0.2, kl_coef: float = 0.04):
    """Tensor version of :func:`grpo_loss` for a real training step.

    All inputs are 1-D ``torch`` tensors of the same length. Returns a scalar
    ``torch`` tensor with gradients attached to ``logprobs``. ``torch`` is
    imported lazily so this module stays importable without a GPU.
    """
    import torch

    ratio = torch.exp(logprobs - old_logprobs)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = -torch.min(ratio * advantages, clipped * advantages)
    loss = surrogate
    if ref_logprobs is not None:
        log_ratio = ref_logprobs - logprobs
        kl = torch.exp(log_ratio) - log_ratio - 1.0
        loss = loss + kl_coef * kl
    return loss.mean()


__all__ = ["grpo_advantage", "grpo_loss", "grpo_loss_torch"]
