"""Additive TTT/recursion/optimizer upgrades, all compatible:
TNT hierarchical chunk schedule (2511.07343), LaCT large-chunk
TTT (2505.23884), In-Place TTT (2604.06169, on top of existing
TTT, nothing removed), ReZero recursive gating (2612.32628),
Mixture-of-Recursions router (2507.10524), GaLore-2 randomized
SVD subspace (2504.20437), APOLLO-Mini (2412.05270)."""
from __future__ import annotations
import numpy as np


class TNTSchedule:
    """Stage1 large chunks + local resets; stage2 small-chunk FT."""
    def __init__(self, total_steps, global_chunk=2048, local_chunk=64):
        self.total, self.global_chunk = total_steps, global_chunk
        self.local_chunk = local_chunk

    def chunk_at(self, step):
        return self.global_chunk if step < self.total * 0.9 \
            else self.local_chunk

    def reset_local(self, step):
        return step % 8 == 0 and step < self.total * 0.9


def lact_chunk_size(seq_len, base=2048):
    """Large-chunk TTT: 2K..1M adaptive."""
    return min(max(base, seq_len), 1_000_000)


def inplace_ttt_update(fast_weight, keys, values, lr=0.01):
    """In-Place TTT: MLP down-projection as fast weights, NTP-aligned objective, on top of existing TTT (nothing removed)."""
    w = np.asarray(fast_weight, dtype=np.float64).copy()
    k, v = np.asarray(keys, float), np.asarray(values, float)
    pred = k @ w
    grad = k.T @ (pred - v) / max(1, len(k))
    return w - lr * grad


class ReZeroGate:
    """Per-layer/per-pass zero-init gates; first pass ungated."""
    def __init__(self, layers=6, max_passes=32):
        self.alpha = np.zeros((layers, max_passes))

    def apply(self, residual, update, layer=0, pass_idx=1):
        if pass_idx == 0:
            return np.asarray(residual) + np.asarray(update)
        return np.asarray(residual) + \
            self.alpha[layer, pass_idx] * np.asarray(update)


def mor_route(token_scores, max_depth=32, min_depth=8):
    """Mixture-of-Recursions: per-token recursion depth."""
    scores = np.asarray(token_scores, dtype=np.float64)
    norm = (scores - scores.min()) / (np.ptp(scores) + 1e-8)
    return np.round(min_depth + norm * (max_depth - min_depth)).astype(int)


def galore2_subspace(grad, rank=128, rng=None):
    """Randomized SVD subspace (GaLore-2, cheaper than full SVD)."""
    g = np.asarray(grad, dtype=np.float64)
    rng = rng or np.random.default_rng(0)
    omega = rng.normal(size=(g.shape[1], rank + 10))
    y = g @ omega
    q, _ = np.linalg.qr(y)
    b = q.T @ g
    u_hat, s, vt = np.linalg.svd(b, full_matrices=False)
    return (q @ u_hat)[:, :rank], s[:rank], vt[:rank]


def apollo_mini_update(param, grad, m, v, lr=1e-3, rank=1,
                       beta1=0.9, beta2=0.999, step=1):
    """APOLLO-Mini: rank-1 scaling, minimal optimizer state."""
    g = np.asarray(grad, dtype=np.float64)
    scale = np.linalg.norm(g) / (np.sqrt(g.size) + 1e-8)
    m = beta1 * m + (1 - beta1) * scale
    v = beta2 * v + (1 - beta2) * scale ** 2
    denom = np.sqrt(v / (1 - beta2 ** step)) + 1e-8
    update = lr * (m / (1 - beta1 ** step)) / denom
    return np.asarray(param) - update * np.sign(g), m, v


__all__ = ["TNTSchedule", "lact_chunk_size", "inplace_ttt_update",
           "ReZeroGate", "mor_route", "galore2_subspace",
           "apollo_mini_update"]
