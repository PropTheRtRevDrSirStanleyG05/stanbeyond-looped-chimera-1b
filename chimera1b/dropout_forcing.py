"""Dropout Forcing (arXiv:2612.49296): unbiased historical value
dropout — keys intact, inverted dropout on historical values only,
mask resampled each denoising step.  Inference may drop history."""
from __future__ import annotations
import numpy as np


def historical_value_dropout(values, history_len: int, p: float = 0.3,
                             rng=None, training: bool = True):
    """values (..., N, D); first history_len are historical."""
    v = np.asarray(values, dtype=np.float64).copy()
    if not training or p <= 0 or history_len <= 0:
        return v
    rng = rng or np.random.default_rng()
    mask = (rng.random(v.shape[:-1]) >= p).astype(np.float64)
    mask[..., history_len:] = 1.0
    scale = np.ones_like(mask)
    scale[..., :history_len] = mask[..., :history_len] / (1.0 - p)
    return v * scale[..., None]


def drop_history_kv(keys, values, keep_ratio: float = 0.7, rng=None):
    """Inference: drop historical KV tokens (robust after training)."""
    rng = rng or np.random.default_rng()
    n = len(keys)
    keep = max(1, int(n * keep_ratio))
    idx = np.sort(rng.choice(n, keep, replace=False))
    return np.asarray(keys)[idx], np.asarray(values)[idx], idx


__all__ = ["historical_value_dropout", "drop_history_kv"]
