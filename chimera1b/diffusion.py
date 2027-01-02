"""Block Diffusion + AR Planner/Diffusion Refiner + Dual-Mode Shared
Weights.  Additive execution modes on the same backbone: AR causal
path remains default and 100% intact, nothing removed.

- Dual-mode: mode="causal" | "block_bidirectional" (B<=64 window;
  causal branches condition on committed prefix state, bidirectional
  branches attend within block).
- Block diffusion: prefix committed causally, next B tokens start as
  [MASK], existing 8-32 loop passes denoise/unmask high-confidence
  tokens, one clean causal pass commits block + tool-tag check.
- AR planner + diffusion refiner: AR draft, verifier checks, failed
  span masked + ground-truth hint, 2-4 bidirectional passes inpaint.
GGUF export stays locked to causal mode.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GENERATION_MODES = ("autoregressive", "block_diffusion",
                    "ar_diffusion_repair")
MAX_BLOCK = 64


@dataclass
class DiffusionConfig:
    block_size: int = 32
    denoise_passes: int = 8
    repair_passes: int = 4
    confidence_threshold: float = 0.9
    masked_loss_weight: float = 0.1

    def __post_init__(self):
        assert 1 <= self.block_size <= MAX_BLOCK
        assert 2 <= self.repair_passes <= 4


def masked_diffusion_loss(logits, targets, mask, weight: float = 0.1):
    """Weighted masked-span CE alongside causal objective (NumPy)."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    picked = np.take_along_axis(
        logp, targets[..., None], axis=-1)[..., 0]
    return float(-weight * picked[mask].mean())


def random_mask_span(length: int, block_size: int, rng=None):
    rng = rng or np.random.default_rng()
    mask = np.zeros(length, dtype=bool)
    if length == 0:
        return mask
    start = int(rng.integers(0, max(1, length - block_size + 1)))
    mask[start:start + block_size] = True
    return mask


class BlockDiffusionDecoder:
    """model_fn(ids, mode) -> (logits (T,V), confidences optional).
    Works with torch model wrapper or test doubles; shared weights,
    no extra layers."""

    def __init__(self, model_fn, mask_id: int,
                 config: DiffusionConfig | None = None):
        self.model_fn = model_fn
        self.mask_id = mask_id
        self.config = config or DiffusionConfig()

    def generate_block(self, prefix_ids: list[int]) -> list[int]:
        cfg = self.config
        block = [self.mask_id] * cfg.block_size
        remaining = set(range(cfg.block_size))
        for _ in range(cfg.denoise_passes):
            if not remaining:
                break
            logits = np.asarray(
                self.model_fn(prefix_ids + block,
                              mode="block_bidirectional"),
                dtype=np.float64)
            block_logits = logits[-cfg.block_size:]
            probs = np.exp(block_logits - block_logits.max(-1, keepdims=True))
            probs /= probs.sum(-1, keepdims=True)
            conf = probs.max(-1)
            # unmask highest-confidence tokens each pass
            order = sorted(remaining, key=lambda i: -conf[i])
            reveal = [i for i in order
                      if conf[i] >= cfg.confidence_threshold] or order[:1]
            for i in reveal:
                block[i] = int(np.argmax(probs[i]))
                remaining.discard(i)
        for i in remaining:  # final settle
            logits = np.asarray(
                self.model_fn(prefix_ids + block,
                              mode="block_bidirectional"), dtype=np.float64)
            block[i] = int(np.argmax(logits[-cfg.block_size + i]))
        # clean causal commit pass (locks recurrent state, tool tags)
        self.model_fn(prefix_ids + block, mode="causal")
        return block

    def repair_span(self, ids: list[int], span: tuple[int, int],
                    hint_ids: list[int] | None = None) -> list[int]:
        """AR planner + diffusion refiner: mask invalid span only,
        inject hint, 2-4 bidirectional inpainting passes."""
        start, end = span
        repaired = list(ids)
        for i in range(start, end):
            repaired[i] = self.mask_id
        context = repaired + list(hint_ids or [])
        for _ in range(self.config.repair_passes):
            logits = np.asarray(
                self.model_fn(context, mode="block_bidirectional"),
                dtype=np.float64)
            for i in range(start, end):
                repaired[i] = int(np.argmax(logits[i]))
            context = repaired + list(hint_ids or [])
        self.model_fn(repaired, mode="causal")
        return repaired


__all__ = ["GENERATION_MODES", "MAX_BLOCK", "DiffusionConfig",
           "masked_diffusion_loss", "random_mask_span",
           "BlockDiffusionDecoder"]
