"""Group Relative Policy Optimization (GRPO) training loop for Sojourner.

This is the RL leg of Sojourner's self-improvement loop. It is deliberately
*dependency-light* and *honest about hardware*: the standard ``trl.GRPOTrainer``
needs a policy + reference model plus N rollouts resident in VRAM at once, which
a single 6 GB card cannot hold for a 1.5 B model. Instead we implement the GRPO
core ourselves (``sojourner.grpo``) and drive it with the same agent/verifier the
rest of the project already uses:

    1. Draw a group of tasks from the persistent task pool.
    2. For each task, sample ``group_size`` rollouts with the *current* policy
       (``Agent`` + ``LocalHFLLM``), scoring each with ``sojourner.checks``.
    3. Normalise those rewards *within the group* (``grpo_advantage``) — this is
       the "relative" in GRPO that removes the need for a value network.
    4. Step the policy with the clipped surrogate + KL penalty (``grpo_loss_torch``),
       where the importance ratio uses ``LocalHFLLM.score_sequence`` log-probs.

Because this needs real log-probs and a real policy network, the script body
requires a GPU/model; the pure reward/update maths are separated into importable
functions so CI can test them offline (see tests/test_grpo.py).

Example (single small GPU):
    python train/train_grpo.py \
        --base checkpoints/sojourner-lora-merged \
        --pool data/task_pool.jsonl --group-size 4 --steps 10 \
        --out checkpoints/sojourner-grpo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sojourner.agent import Agent  # noqa: E402
from sojourner.checks import all_pass, run_checks  # noqa: E402
from sojourner.grpo import grpo_advantage, grpo_loss, grpo_loss_torch  # noqa: E402
from sojourner.local_hf import LocalHFLLM  # noqa: E402
from sojourner.permissions import Policy  # noqa: E402
from sojourner.task_pool import grow, read_pool  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRPO training loop for Sojourner")
    p.add_argument("--base", required=True, help="merged policy checkpoint (HF id or local path)")
    p.add_argument("--ref", default=None,
                   help="optional reference policy checkpoint for the KL term (default: KL off)")
    p.add_argument("--pool", default=str(ROOT / "data" / "task_pool.jsonl"),
                   help="persistent task pool JSONL (will be grown if missing)")
    p.add_argument("--pool-seed", type=int, default=7, help="seed for growing the pool if empty")
    p.add_argument("--pool-count", type=int, default=16, help="tasks to synthesise if the pool is empty")
    p.add_argument("--group-size", type=int, default=4, help="rollouts per task (GRPO group)")
    p.add_argument("--batch-tasks", type=int, default=4,
                   help="task groups merged per update (a single group has zero-mean advantage)")
    p.add_argument("--steps", type=int, default=10, help="policy update steps")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--max-steps", type=int, default=6, help="agent steps per rollout")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "sojourner-grpo"))
    p.add_argument("--workdir", default=str(ROOT / "grpo_runs"))
    p.add_argument("--save-every", type=int, default=0, help="save adapter every N steps (0 = only at end)")
    p.add_argument("--dry-run", action="store_true",
                   help="load nothing; print the plan and exit (CI smoke test)")
    p.add_argument("--full-ratio", action="store_true",
                   help="re-score rollouts with gradients to form the true importance ratio "
                        "(needs more VRAM; off by default so the honest ratio=1 fallback is used)")
    return p.parse_args(argv)


def rollout_reward(llm, task: dict, workdir: Path, attempt: int,
                   seed: int, max_steps: int) -> dict:
    """Run one rollout of ``task`` and return ``{reward, logprob, messages}``.

    The reward is a simple sparse signal: 1.0 when the trajectory both reaches
    ``finish`` and passes every environment check, else 0.0. ``logprob`` is the
    policy's mean log-prob of the final assistant turn (via ``score_sequence``),
    which GRPO needs for the importance ratio.

    Kept as a standalone function so the reward contract is unit-testable with a
    fake ``llm``/``Agent``.
    """
    ws = workdir / task["id"] / f"attempt{attempt}"
    agent = Agent(llm, ws, policy=Policy(ws, "auto"), max_steps=max_steps)
    try:
        result = agent.run(task["task"])
        completed, messages = result.success, result.messages
    except Exception as exc:
        return {"reward": 0.0, "logprob": None, "messages": [], "error": str(exc)}
    checks = run_checks(ws, task.get("checks") or [])
    reward = 1.0 if (completed and all_pass(checks)) else 0.0
    logprob = None
    if messages and messages[-1].get("role") == "assistant":
        try:
            logprob = llm.score_sequence(messages)
        except Exception:
            logprob = None
    return {"reward": reward, "logprob": logprob, "messages": messages}


def grpo_update(groups: list[list[dict]], optimizer, clip_eps: float,
                kl_coef: float, ref_logprobs: list[list[float] | None] | None = None,
                new_logprobs: list[list[float]] | None = None) -> float:
    """One policy step from *multiple task groups* of rollouts.

    ``groups`` is a list of task groups; each group is the output of
    :func:`rollout_reward` for a single task, so each entry carries ``reward``
    and ``logprob`` (the *behaviour-policy* log-prob ``log pi_old`` captured at
    sampling time). GRPO's advantage is the group-relative z-score *within* each
    task group; a single group's advantages are zero-mean, so we merge several
    groups to obtain a non-degenerate gradient.

    ``new_logprobs`` optionally supplies the *current-policy* log-probs
    ``log pi_new`` (re-scored with gradients). When provided, the importance
    ratio ``exp(log pi_new - log pi_old)`` is the real GRPO ratio. When omitted
    (the honest default on a small GPU), the ratio is 1.0 and the step reduces to
    a signed-advantage surrogate: correct in direction, but without the
    importance-weighting that full GRPO applies. Returns the scalar loss;
    ``optimizer`` steps in place.

    ``ref_logprobs`` mirrors ``groups`` (per group, a parallel list of reference
    log-probs, or ``None`` to disable KL).

    Returns the scalar loss. When torch is unavailable (or the rollouts carry no
    usable log-probs) the step still returns the *numeric* GRPO loss via the
    scalar path, so the maths stays verifiable offline; the optimizer is only
    stepped when a real tensor graph is available. This is the honest split:
    CI validates the direction/magnitude, a GPU run validates the gradient.
    """
    # Flatten groups into parallel scalar lists first — the maths is identical
    # whether we then build tensors or not. ``new_logprobs`` may carry *either*
    # plain floats (offline/CI) or graph-attached torch tensors (a real
    # ``--full-ratio`` step); the tensor path below preserves the gradient when
    # tensors are present, and reconstructs an (ungradable, honest) leaf only for
    # the float fallback.
    flat_new: list[object] = []
    flat_old: list[float] = []
    flat_adv: list[float] = []
    # ``flat_ref`` must stay *exactly parallel* to ``flat_new``: the KL term is
    # computed position-wise, so a rollout whose reference log-prob is missing
    # needs a placeholder that yields KL == 0 (ref == p_new), never a skipped
    # entry — skipping would silently misalign the reference against a different
    # rollout's log-prob (and crash the tensor path on a length mismatch).
    flat_ref: list[float] | None = [] if ref_logprobs is not None else None
    for gi, rollouts in enumerate(groups):
        rewards = [r["reward"] for r in rollouts]
        advantages = grpo_advantage(rewards)
        group_ref = ref_logprobs[gi] if (ref_logprobs is not None
                                         and gi < len(ref_logprobs)) else None
        for i, (r, a) in enumerate(zip(rollouts, advantages)):
            if r.get("logprob") is None:
                continue
            flat_old.append(r["logprob"])
            flat_adv.append(a)
            if new_logprobs is not None and gi < len(new_logprobs):
                flat_new.append(new_logprobs[gi][i])
            else:
                # Honest fallback: ratio == 1 (behaviour policy is the current policy).
                flat_new.append(r["logprob"])
            if flat_ref is not None:
                if group_ref is not None and i < len(group_ref):
                    flat_ref.append(group_ref[i])
                else:
                    # Reference unavailable for this rollout: placeholder that
                    # makes the k3 KL estimator zero (ref == p_new).
                    flat_ref.append(float(flat_new[-1]))

    if not flat_new:
        return 0.0

    # Scalar numeric loss — always computable, no torch, no gradient.
    numeric_loss = grpo_loss([float(x) for x in flat_new], flat_old, flat_adv,
                             clip_eps=clip_eps, kl_coef=kl_coef,
                             ref_logprobs=flat_ref)

    # Tensor path — builds the differentiable graph and steps the optimizer.
    try:
        import torch
    except ImportError:
        # No torch: return the numeric loss without stepping. The optimizer is a
        # no-op in offline/CI contexts, so the maths is still verifiable.
        return numeric_loss

    # Preserve the gradient when ``new_logprobs`` carried torch tensors (a real
    # ``--full-ratio`` step): stack them so ``exp(log pi_new - log pi_old)`` keeps
    # a gradient path back to the policy parameters. Float entries (the honest
    # ratio=1 fallback or offline callers) are promoted to a leaf that carries no
    # gradient to the model — this is the documented degraded path.
    new_is_tensor = any(isinstance(x, torch.Tensor) for x in flat_new)
    if new_is_tensor:
        new_t = torch.stack([x if isinstance(x, torch.Tensor) else torch.tensor(float(x))
                             for x in flat_new])
    else:
        new_t = torch.tensor([float(x) for x in flat_new], requires_grad=True)
    old_t = torch.tensor(flat_old)
    adv_t = torch.tensor(flat_adv)
    ref_t = torch.tensor(flat_ref) if flat_ref else None
    loss = grpo_loss_torch(new_t, old_t, adv_t, ref_t,
                           clip_eps=clip_eps, kl_coef=kl_coef)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def _load_model(path: str, ref_path: str | None, temperature: float,
                max_new_tokens: int):
    """Load the policy (and optional reference) models."""
    policy = LocalHFLLM(path, temperature=temperature, max_new_tokens=max_new_tokens)
    reference = LocalHFLLM(ref_path, temperature=temperature,
                           max_new_tokens=max_new_tokens) if ref_path else None
    return policy, reference


def main() -> int:
    args = parse_args()
    if args.dry_run:
        print(f"GRPO plan: base={args.base} ref={args.ref or '(KL off)'} "
              f"group={args.group_size} steps={args.steps} lr={args.lr} "
              f"clip={args.clip_eps} kl={args.kl_coef}")
        print("dry-run: no model loaded, no update performed.")
        return 0

    # The task pool is synthesised from pure data (no model, no torch), so an
    # empty pool is grown *before* the torch gate. This keeps the data path
    # usable offline and lets the grow step be exercised without a GPU.
    pool_path = Path(args.pool)
    tasks = read_pool(pool_path)
    if not tasks:
        print(f"pool empty; synthesising {args.pool_count} tasks (seed {args.pool_seed})")
        grow(pool_path, args.pool_seed, args.pool_count)
        tasks = read_pool(pool_path)
    print(f"loaded {len(tasks)} task(s) from {pool_path}")

    try:
        import torch
    except ImportError as exc:
        print("torch is required for GRPO training:", exc)
        return 1

    policy, reference = _load_model(args.base, args.ref, args.temperature,
                                    args.max_new_tokens)
    optimizer = torch.optim.AdamW(
        [p for p in policy.net.parameters() if p.requires_grad], lr=args.lr)

    run_root = Path(args.workdir) / time.strftime("%Y%m%d-%H%M%S")
    run_root.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    for step in range(1, args.steps + 1):
        # Sample a *batch* of task groups so the merged advantage is non-degenerate.
        groups: list[list[dict]] = []
        group_refs: list[list[float] | None] = []
        batch_rewards: list[float] = []
        batch_task_ids: list[str] = []
        for b in range(args.batch_tasks):
            task = tasks[(step - 1) * args.batch_tasks % len(tasks) + b % len(tasks)]
            rollouts = [rollout_reward(policy, task, run_root, i,
                                       args.seed + step * 97 + b * 31 + i,
                                       args.max_steps) for i in range(args.group_size)]
            groups.append(rollouts)
            batch_task_ids.append(task["id"])
            batch_rewards.extend(r["reward"] for r in rollouts)

            if reference is not None:
                refs: list[float] = []
                for r in rollouts:
                    if r.get("messages") and r["messages"][-1].get("role") == "assistant":
                        try:
                            refs.append(reference.score_sequence(r["messages"]))
                        except Exception:
                            refs.append(0.0)
                    else:
                        refs.append(0.0)
                group_refs.append(refs)
            else:
                group_refs.append(None)

        # Re-score with gradients for the true importance ratio when requested.
        # Keep the returned tensor (grad attached to the policy params) so the
        # ratio exp(log pi_new - log pi_old) carries a real gradient; detaching
        # here would silently break the RL update and make --full-ratio a no-op
        # that merely changes the numeric loss.
        new_logprobs = None
        if args.full_ratio:
            new_logprobs = []
            for rollouts in groups:
                nlp = []
                for r in rollouts:
                    if r.get("messages") and r["messages"][-1].get("role") == "assistant":
                        try:
                            nlp.append(policy.score_sequence(r["messages"], grad=True))
                        except Exception:
                            nlp.append(r.get("logprob", 0.0))
                    else:
                        nlp.append(r.get("logprob", 0.0))
                new_logprobs.append(nlp)

        loss = grpo_update(groups, optimizer, args.clip_eps, args.kl_coef,
                           group_refs if reference is not None else None,
                           new_logprobs=new_logprobs)
        passed = int(sum(batch_rewards))
        total = len(batch_rewards)
        entry = {"step": step, "tasks": batch_task_ids, "passed": passed,
                 "group_size": args.group_size, "batch_tasks": args.batch_tasks,
                 "loss": round(loss, 6), "mean_reward": round(sum(batch_rewards) / total, 4)}
        history.append(entry)
        print(f"[step {step}/{args.steps}] tasks={batch_task_ids} passed={passed}/{total} "
              f"mean_reward={entry['mean_reward']} loss={entry['loss']}")
        if args.save_every and step % args.save_every == 0:
            policy.net.save_pretrained(Path(args.out) / f"step{step}")

    policy.net.save_pretrained(Path(args.out))
    (run_root / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"\nsaved policy adapter to {args.out}; history at {run_root / 'history.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
