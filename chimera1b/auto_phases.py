"""Automatic training phases (Auto-Detect-Optimal pipeline).

Stage 2 -- Long-Context Annealing (final 10% of steps): LR cosine
cooldown 1e-5 -> 1e-6, long streams 8,192-32,768 tokens processed as
512-token TBPTT chunks (hidden states detached between chunks, live
recurrent/ring state carried forward), so peak VRAM stays that of a
512-token step.  Trains landmark surprise selection + decay calibration
over long streams.  Truncated credit assignment is by design.

Stage 3 -- Verification-Grounded RL (GRPO/RLOO, no critic): G=2..4
rollouts per prompt, deterministic verifier rewards, group-relative
advantages, std==0 groups skipped (no backward), reference = frozen
SuLoRA snapshot / no_grad logprobs (no second 1B model in VRAM).

VRAM/speed figures from the design thread are estimates, not measured.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AnnealingPlan:
    total_steps: int
    start_step: int          # 90% of total
    lr_start: float = 1e-5
    lr_end: float = 1e-6
    stream_min: int = 8192
    stream_max: int = 32768
    tbptt_chunk: int = 512

    @property
    def annealing_steps(self) -> int:
        return self.total_steps - self.start_step

    def active(self, step: int) -> bool:
        return step >= self.start_step

    def lr_at(self, step: int) -> float:
        if step < self.start_step:
            return self.lr_start
        frac = (step - self.start_step) / max(1, self.annealing_steps)
        frac = min(1.0, frac)
        cosine = 0.5 * (1 + math.cos(math.pi * frac))
        return self.lr_end + (self.lr_start - self.lr_end) * cosine

    def stream_length_at(self, step: int) -> int:
        """Grow stream length geometrically across the phase."""
        if step < self.start_step:
            return self.tbptt_chunk
        frac = min(1.0, (step - self.start_step)
                   / max(1, self.annealing_steps))
        log_len = math.log(self.stream_min) + frac * (
            math.log(self.stream_max) - math.log(self.stream_min))
        return int(round(math.exp(log_len)))

    def chunks(self, stream_len: int) -> list[tuple[int, int]]:
        """TBPTT windows: (start, end) detached between chunks."""
        return [(s, min(stream_len, s + self.tbptt_chunk))
                for s in range(0, stream_len, self.tbptt_chunk)]


def annealing_plan(total_steps: int) -> AnnealingPlan:
    return AnnealingPlan(total_steps=total_steps,
                         start_step=int(math.floor(0.9 * total_steps)))


# ---------------------------------------------------------------------------
# Verification-grounded rewards (deterministic, no reward model)
# ---------------------------------------------------------------------------

@dataclass
class RewardBreakdown:
    total: float
    components: dict = field(default_factory=dict)


def verifier_reward(text: str, *, expected_answer: str | None = None,
                    recall_spans: list[str] | None = None,
                    ponder_passes: int = 8,
                    trivial: bool = False) -> RewardBreakdown:
    """+1 compile/syntax/bracket, +1 exact calc/solve match,
    +0.5 grounded citation, -0.2 excessive ponder / ungrounded number."""
    comp: dict[str, float] = {}
    # bracket/syntax balance (grammar organ's deterministic check)
    stack, ok = [], True
    pairs = {")": "(", "]": "[", "}": "{"}
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                ok = False
                break
    if ok and not stack:
        comp["verify_syntax"] = 1.0
    if expected_answer is not None and expected_answer.strip() in text:
        comp["calc_exact"] = 1.0
    if recall_spans and any(span and span in text for span in recall_spans):
        comp["cite_grounded"] = 0.5
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    if numbers and expected_answer is None and not recall_spans:
        comp["ungrounded_number"] = -0.2
    if trivial and ponder_passes > 12:
        comp["excessive_ponder"] = -0.2
    return RewardBreakdown(total=sum(comp.values()), components=comp)


# ---------------------------------------------------------------------------
# GRPO / RLOO group advantages (critic-free)
# ---------------------------------------------------------------------------

@dataclass
class GroupResult:
    advantages: np.ndarray
    skip_backward: bool
    mean_reward: float
    std_reward: float


def grpo_advantages(rewards, eps: float = 1e-4) -> GroupResult:
    """Group-relative advantage; std==0 -> skip backward entirely."""
    r = np.asarray(rewards, dtype=np.float64)
    std = float(r.std())
    if std == 0.0 or len(r) < 2:
        return GroupResult(np.zeros_like(r), True, float(r.mean()), std)
    return GroupResult((r - r.mean()) / (std + eps), False,
                       float(r.mean()), std)


def rloo_advantages(rewards) -> GroupResult:
    """Leave-one-out baseline advantage (RLOO)."""
    r = np.asarray(rewards, dtype=np.float64)
    if len(r) < 2 or float(r.std()) == 0.0:
        return GroupResult(np.zeros_like(r), True, float(r.mean()),
                           float(r.std()))
    baseline = (r.sum() - r) / (len(r) - 1)
    return GroupResult(r - baseline, False, float(r.mean()),
                       float(r.std()))


@dataclass
class RLPlan:
    group_size: int = 4          # G = 2..4 rollouts per prompt
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    temperature: float = 0.8
    reference: str = "sulora_snapshot"  # or "no_grad_logprobs"

    def __post_init__(self):
        assert 2 <= self.group_size <= 4, "G must be 2..4 on 8GB VRAM"
        assert self.reference in ("sulora_snapshot", "no_grad_logprobs")


def grpo_loss(logprobs, ref_logprobs, advantages, plan: RLPlan):
    """Clipped surrogate + KL to reference.  NumPy reference
    implementation (torch path mirrors this in trainer)."""
    lp = np.asarray(logprobs, dtype=np.float64)
    ref = np.asarray(ref_logprobs, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    ratio = np.exp(lp - ref)
    clipped = np.clip(ratio, 1 - plan.clip_eps, 1 + plan.clip_eps)
    surrogate = -np.minimum(ratio * adv, clipped * adv)
    kl = np.exp(ref - lp) - (ref - lp) - 1  # k3 estimator, >= 0
    return float(np.mean(surrogate + plan.kl_coef * kl))


__all__ = ["AnnealingPlan", "annealing_plan", "verifier_reward",
           "RewardBreakdown", "grpo_advantages", "rloo_advantages",
           "GroupResult", "RLPlan", "grpo_loss"]
