"""Chimera-LossSlice: decouple context access from token updates.

Sparse supervision is the norm in tool traces, .obrain RAG prompts,
long-context annealing and GRPO rollouts: most tokens are context,
only the target span carries loss.  LossSlice gathers only supervised
positions (+ optional bounded replay window B before each supervised
span) for the heavy ROW-WISE parts of the model -- the 1+8 SwiGLU MoE
channel mixer on state-isolated inner loops (passes 2..N) and the
sparse-attention Q/O projections -- then scatters states back.

Hard rule: Pass-1 Chimera time-mixing is NEVER sliced.  The 9 branches
carry causal sequential state; skipping ingestion would stop the state
absorbing prompt/tool context before supervised tokens arrive.

Auto-gating: enable when supervision density < 0.50, bypass on dense
packed pretraining where gather/scatter overhead would slow training.

Test-time variant: live plasticity (FF-SuLoRA, 3-factor Hebbian, MeZO)
updates only the verified span (+replay) after full-context Pass-1
ingestion, adapters/fast-state only, base frozen.

Speedup figures in the design thread (1.3-2.0x) are estimates, not
measurements; nothing here claims them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DENSITY_THRESHOLD = 0.50
DEFAULT_REPLAY = 128


def supervision_density(labels) -> float:
    """labels: array with -100 (or negative) = unsupervised."""
    arr = np.asarray(labels)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr >= 0))


def should_enable(density: float,
                  threshold: float = DENSITY_THRESHOLD) -> bool:
    return density < threshold


def slice_indices(labels, replay: int = DEFAULT_REPLAY) -> np.ndarray:
    """Positions to compute row-wise updates for: supervised positions
    plus up to ``replay`` tokens immediately before each supervised
    span (bounded replay bridges the Pass-1 MoE skip)."""
    arr = np.asarray(labels)
    if arr.ndim == 2:  # (batch, time): union over batch rows per column
        supervised = np.any(arr >= 0, axis=0)
    else:
        supervised = arr >= 0
    keep = supervised.copy()
    if replay > 0:
        starts = np.where(supervised & ~np.concatenate(
            ([False], supervised[:-1])))[0]
        for start in starts:
            keep[max(0, start - replay):start] = True
    return np.where(keep)[0]


def gather_rows(x, indices):
    """x: (..., T, D) numpy or torch; gather time positions."""
    if hasattr(x, "index_select"):  # torch
        import torch
        idx = torch.as_tensor(indices, device=x.device, dtype=torch.long)
        return x.index_select(-2, idx)
    return np.take(x, indices, axis=-2)


def scatter_rows(base, updates, indices):
    """Write sliced updates back into base at time positions.
    Returns a new array/tensor; unsupervised positions unchanged."""
    if hasattr(base, "index_copy"):  # torch
        import torch
        out = base.clone()
        idx = torch.as_tensor(indices, device=base.device,
                              dtype=torch.long)
        out.index_copy_(-2, idx, updates)
        return out
    out = np.array(base, copy=True)
    out[..., indices, :] = updates
    return out


@dataclass
class LossSliceDecision:
    enabled: bool
    density: float
    indices: np.ndarray
    replay: int
    reason: str

    @property
    def kept_fraction(self) -> float:
        return len(self.indices) / max(1, self._total) \
            if hasattr(self, "_total") else 0.0


def decide(labels, replay: int = DEFAULT_REPLAY,
           threshold: float = DENSITY_THRESHOLD,
           force: bool | None = None) -> LossSliceDecision:
    """Automatic training-algorithm gate."""
    arr = np.asarray(labels)
    total = arr.shape[-1] if arr.ndim else 0
    density = supervision_density(labels)
    enabled = should_enable(density, threshold) if force is None else force
    indices = slice_indices(labels, replay=replay) if enabled \
        else np.arange(total)
    reason = (f"density {density:.3f} < {threshold}: slice row-wise "
              f"MoE/QO to {len(indices)}/{total} positions"
              if enabled else
              f"density {density:.3f} >= {threshold}: dense supervision, "
              "bypass slicing (gather/scatter overhead)")
    decision = LossSliceDecision(enabled, density, indices, replay, reason)
    decision._total = total
    return decision


def verified_span_indices(context_len: int, span_start: int,
                          span_end: int,
                          replay: int = DEFAULT_REPLAY) -> np.ndarray:
    """Test-time slicing: verified target span + bounded replay.
    Full context is ingested on Pass 1; only these positions drive
    plasticity/MeZO updates."""
    start = max(0, span_start - replay)
    end = min(context_len, span_end)
    return np.arange(start, max(start, end))


__all__ = ["supervision_density", "should_enable", "slice_indices",
           "gather_rows", "scatter_rows", "decide", "LossSliceDecision",
           "verified_span_indices", "DENSITY_THRESHOLD", "DEFAULT_REPLAY"]
