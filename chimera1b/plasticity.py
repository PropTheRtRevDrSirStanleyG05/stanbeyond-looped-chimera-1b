"""Live inference-time plasticity: Forward-Forward + three-factor Hebbian.

Stanley's design round (2026-12-31): Three-Factor Hebbian Plasticity with
the Forward-Forward Algorithm for live inference-time adaptation, alongside
Rock Memory Ankers, TITANs, and the TTT-E2E hidden state in the Chimera
recurrence layers.

Hard rule: **the base model is frozen.**  Plasticity only ever touches
adapter / readout matrices handed to this module (SuLoRA-style low-rank
adapters, RMA/ESN readout matrices).  ``PlasticityController`` hash-checks
registered base weights so any accidental base mutation is detected, and
its drift guard rolls adapters back to a snapshot once cumulative update
norm exceeds a budget.

NumPy core, no autograd graph anywhere: every update is a closed-form
local rule computed from forward activations only.  Torch tensors are
accepted duck-typed (``detach().cpu().numpy()``) and plain NumPy arrays
are returned; writing results back into torch parameters is the caller's
job (``param.data.copy_(torch.from_numpy(new))``), which keeps this
module usable on machines without torch.

Forward-Forward (Hinton, 2022): a layer's *goodness* is the mean squared
activation norm.  Positive (real / verified) data should push goodness
above a threshold, negative (corrupted / rejected) data below it.  The
local objective per layer is

    L = -log sigmoid(g_pos - theta) - log sigmoid(theta - g_neg)

whose gradient w.r.t. the layer weights is a closed form in the forward
activations -- one forward pass, no backward pass through the network.
Here the SuLoRA adapter is two linear maps, A: (rank, d_in) and
B: (d_out, rank) in ``nn.Linear`` weight layout, and each gets its own
goodness term (hidden activations r = x A^T for A, outputs y = r B^T
for B).

Three-factor Hebbian: deltaW = lr * modulator * outer(post, pre), where
the third factor (modulator in [-1, 1]) is a global surprise /
verification-reward signal -- positive reward strengthens the co-active
synapses, negative reward weakens them.  Weight decay and update-norm
clipping keep the readout bounded.

Predictive-coding residual -> AdaLN gain: channels whose prediction
residual is large get their AdaLN gain damped (bounded), so a surprised
loop iteration modulates less aggressively until the residual settles.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "to_numpy",
    "goodness",
    "ff_update",
    "clamp_modulator",
    "modulator_from_reward",
    "hebbian_update",
    "hash_weights",
    "adaln_gain_from_residual",
    "PlasticityController",
]


def to_numpy(x) -> np.ndarray:
    """NumPy array from array-like or a duck-typed torch tensor.

    Torch tensors are detached and moved to CPU; no autograd graph is
    ever built or kept.  Computation dtype is float64 for stability of
    the closed-form updates; callers cast back as needed.
    """
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        x = x.detach().cpu()
        if hasattr(x, "numpy"):
            x = x.numpy()
    return np.asarray(x, dtype=np.float64)


def _as_batch(x, name: str) -> np.ndarray:
    arr = to_numpy(x)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    return arr


def goodness(activations) -> float:
    """Forward-Forward goodness: mean squared activation norm.

    Mean over samples of ``||h||^2`` (sum over features), matching
    Hinton's definition.  Accepts (features,) or (batch, features).
    """
    h = _as_batch(activations, "activations")
    return float(np.mean(np.sum(h * h, axis=1)))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _ff_layer_delta(weights: np.ndarray, inputs: np.ndarray,
                    pos_out: np.ndarray, neg_out: np.ndarray,
                    pos_in: np.ndarray, neg_in: np.ndarray,
                    theta: float) -> np.ndarray:
    """Gradient-ascent direction for one linear layer's FF objective.

    d/dW [log sigmoid(g_pos - theta) + log sigmoid(theta - g_neg)]
    with g = mean_i ||out_i||^2, out = in @ W^T, so
    dg/dW = (2/n) out^T in.
    """
    g_pos = float(np.mean(np.sum(pos_out * pos_out, axis=1)))
    g_neg = float(np.mean(np.sum(neg_out * neg_out, axis=1)))
    coef_pos = _sigmoid(theta - g_pos)          # d log sigmoid(g-theta)/dg
    coef_neg = -_sigmoid(g_neg - theta)         # d log sigmoid(theta-g)/dg
    grad = (coef_pos * (2.0 / pos_out.shape[0]) * (pos_out.T @ pos_in)
            + coef_neg * (2.0 / neg_out.shape[0]) * (neg_out.T @ neg_in))
    return grad


def ff_update(adapter_A, adapter_B, positive_activations,
              negative_activations, lr: float, *,
              theta: float = 2.0, max_update_norm: float | None = None):
    """One Forward-Forward local update of a SuLoRA-style adapter.

    ``adapter_A``: (rank, d_in), ``adapter_B``: (d_out, rank), both in
    ``nn.Linear`` weight layout.  ``positive_activations`` /
    ``negative_activations``: (batch, d_in) inputs to the adapter --
    verified/real contexts vs corrupted/rejected ones.  A single forward
    pass computes hidden r = x A^T and output y = r B^T for both sets;
    A is updated on hidden goodness, B on output goodness.  No autograd.

    Returns ``(A_new, B_new, stats)``; inputs are never mutated.  Stats
    carry goodness before/after (recomputed with the new weights) so
    callers can verify the direction of travel.
    """
    if lr < 0:
        raise ValueError("lr must be >= 0")
    A = to_numpy(adapter_A)
    B = to_numpy(adapter_B)
    if A.ndim != 2 or B.ndim != 2 or B.shape[1] != A.shape[0]:
        raise ValueError(
            f"adapter shapes must be A=(rank, d_in), B=(d_out, rank); "
            f"got A{A.shape}, B{B.shape}")
    pos = _as_batch(positive_activations, "positive_activations")
    neg = _as_batch(negative_activations, "negative_activations")
    for name, arr in (("positive_activations", pos),
                      ("negative_activations", neg)):
        if arr.shape[1] != A.shape[1]:
            raise ValueError(
                f"{name} feature dim {arr.shape[1]} != d_in {A.shape[1]}")

    pos_r, neg_r = pos @ A.T, neg @ A.T
    pos_y, neg_y = pos_r @ B.T, neg_r @ B.T
    stats = {
        "goodness_pos_before": goodness(pos_r) + goodness(pos_y),
        "goodness_neg_before": goodness(neg_r) + goodness(neg_y),
        "theta": float(theta),
    }
    if lr == 0.0:
        stats.update(goodness_pos_after=stats["goodness_pos_before"],
                     goodness_neg_after=stats["goodness_neg_before"],
                     update_norm=0.0)
        return A.copy(), B.copy(), stats

    delta_A = lr * _ff_layer_delta(A, pos, pos_r, neg_r, pos, neg, theta)
    delta_B = lr * _ff_layer_delta(B, pos_r, pos_y, neg_y, pos_r, neg_r,
                                   theta)
    update_norm = float(math.hypot(np.linalg.norm(delta_A),
                                   np.linalg.norm(delta_B)))
    if max_update_norm is not None and update_norm > max_update_norm > 0:
        scale = max_update_norm / update_norm
        delta_A, delta_B = delta_A * scale, delta_B * scale
        update_norm = float(max_update_norm)

    A_new, B_new = A + delta_A, B + delta_B
    stats.update(
        goodness_pos_after=goodness(pos @ A_new.T)
        + goodness((pos @ A_new.T) @ B_new.T),
        goodness_neg_after=goodness(neg @ A_new.T)
        + goodness((neg @ A_new.T) @ B_new.T),
        update_norm=update_norm,
    )
    return A_new, B_new, stats


def clamp_modulator(modulator: float) -> float:
    """Clamp a three-factor modulator to [-1, 1]."""
    return float(min(1.0, max(-1.0, float(modulator))))


def modulator_from_reward(reward: float, *, surprise: float = 0.0,
                          surprise_weight: float = 0.5) -> float:
    """Modulator from a verification reward and optional surprise.

    Reward in [-1, 1] (verified-good .. verified-bad) is the primary
    factor; surprise >= 0 amplifies magnitude (a surprising verified
    success teaches more) without flipping the sign.  Result is clamped
    to [-1, 1].
    """
    reward = clamp_modulator(reward)
    gain = 1.0 + surprise_weight * max(0.0, float(surprise))
    return clamp_modulator(reward * gain)


def hebbian_update(weights, pre, post, modulator: float, lr: float, *,
                   decay: float = 0.0,
                   max_update_norm: float | None = None):
    """Three-factor Hebbian update of a readout matrix.

    ``weights``: (d_post, d_pre) RMA/ESN readout.  ``pre`` / ``post``:
    (batch, d_pre) / (batch, d_post) co-activations (single vectors
    accepted).  deltaW = lr * modulator * mean_i outer(post_i, pre_i),
    then ``W <- W * (1 - decay) + deltaW`` with the update norm clipped
    to ``max_update_norm`` when given.  Modulator is clamped to [-1, 1]:
    positive (verified reward) strengthens, negative weakens, zero is a
    decay-only step.

    Returns ``(W_new, stats)``; the input is never mutated.
    """
    if lr < 0:
        raise ValueError("lr must be >= 0")
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0, 1)")
    W = to_numpy(weights)
    if W.ndim != 2:
        raise ValueError(f"weights must be 2D, got shape {W.shape}")
    pre_b = _as_batch(pre, "pre")
    post_b = _as_batch(post, "post")
    if pre_b.shape[0] != post_b.shape[0]:
        raise ValueError("pre and post must have the same batch size")
    if pre_b.shape[1] != W.shape[1] or post_b.shape[1] != W.shape[0]:
        raise ValueError(
            f"pre/post dims {pre_b.shape[1]}/{post_b.shape[1]} do not "
            f"match weights {W.shape}")
    mod = clamp_modulator(modulator)
    delta = lr * mod * (post_b.T @ pre_b) / pre_b.shape[0]
    update_norm = float(np.linalg.norm(delta))
    if max_update_norm is not None and update_norm > max_update_norm > 0:
        delta = delta * (max_update_norm / update_norm)
        update_norm = float(max_update_norm)
    W_new = W * (1.0 - decay) + delta
    return W_new, {"modulator": mod, "update_norm": update_norm,
                   "weight_norm": float(np.linalg.norm(W_new))}


def hash_weights(weights) -> str:
    """Stable SHA-256 over shape, dtype and bytes of a weight array.

    Accepts a single array/tensor or a mapping of name -> array/tensor
    (hashed in sorted-name order).  Used to prove base weights are
    bit-identical before/after plasticity steps.
    """
    h = hashlib.sha256()
    if isinstance(weights, dict):
        items = [(name, weights[name]) for name in sorted(weights)]
    else:
        items = [("", weights)]
    for name, value in items:
        arr = to_numpy(value)
        h.update(name.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.dtype.str.encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def adaln_gain_from_residual(residual, base_gain=1.0, *,
                             alpha: float = 0.1,
                             min_gain: float = 0.25,
                             max_gain: float = 4.0) -> np.ndarray:
    """AdaLN gain damped by predictive-coding residual magnitude.

    ``residual``: per-channel (or batch x channel, averaged) prediction
    residual.  Gain per channel is ``base_gain / (1 + alpha*|residual|)``
    clipped to ``[min_gain, max_gain]`` relative bounds -- settled
    channels keep their gain, surprised channels modulate less until
    the residual shrinks.  Zero residual returns the base gain exactly.
    """
    r = to_numpy(residual)
    if r.ndim == 2:
        r = np.mean(np.abs(r), axis=0)
    elif r.ndim == 1:
        r = np.abs(r)
    else:
        raise ValueError(f"residual must be 1D or 2D, got shape {r.shape}")
    base = to_numpy(base_gain)
    gain = base / (1.0 + alpha * r)
    lo = min_gain * np.abs(base) if np.ndim(base) else min_gain * abs(float(base))
    hi = max_gain * np.abs(base) if np.ndim(base) else max_gain * abs(float(base))
    return np.clip(gain, lo, hi)


@dataclass
class PlasticityController:
    """Gatekeeper for live plasticity: toggle, frozen-base proof, drift.

    - ``enabled=False`` makes every step a no-op (returns unchanged
      copies), so adaptation can be switched off without touching call
      sites.
    - ``register_base`` records hashes of frozen base weights;
      ``verify_base_unchanged`` re-hashes and compares.
    - Drift guard: each tracked adapter/readout gets a snapshot and a
      cumulative update-norm budget (``max_cumulative_norm``).  A step
      that would exceed the budget is refused and the adapter rolls
      back to its snapshot, resetting the budget -- live adaptation can
      never wander arbitrarily far from the trained model.
    """

    enabled: bool = True
    max_cumulative_norm: float = 1.0
    _base_hashes: dict = field(default_factory=dict)
    _snapshots: dict = field(default_factory=dict)
    _cumulative: dict = field(default_factory=dict)
    rollbacks: int = 0

    # -- frozen base ----------------------------------------------------
    def register_base(self, name: str, weights) -> str:
        digest = hash_weights(weights)
        self._base_hashes[name] = digest
        return digest

    def verify_base_unchanged(self, name: str, weights) -> bool:
        if name not in self._base_hashes:
            raise KeyError(f"base weights {name!r} were never registered")
        return hash_weights(weights) == self._base_hashes[name]

    def assert_base_unchanged(self, name: str, weights) -> None:
        if not self.verify_base_unchanged(name, weights):
            raise RuntimeError(
                f"frozen base weights {name!r} changed during plasticity")

    # -- drift guard ----------------------------------------------------
    def snapshot(self, name: str, weights) -> None:
        """Record the rollback point for an adapter/readout."""
        self._snapshots[name] = to_numpy(weights).copy()
        self._cumulative[name] = 0.0

    def cumulative_norm(self, name: str) -> float:
        return float(self._cumulative.get(name, 0.0))

    def rollback(self, name: str) -> np.ndarray:
        if name not in self._snapshots:
            raise KeyError(f"no snapshot recorded for {name!r}")
        self._cumulative[name] = 0.0
        self.rollbacks += 1
        return self._snapshots[name].copy()

    def _guard(self, name: str, current: np.ndarray,
               proposed: np.ndarray):
        """Return (array_to_use, applied).  Rolls back past the budget."""
        if name not in self._snapshots:
            self.snapshot(name, current)
        step = float(np.linalg.norm(proposed - current))
        if self._cumulative[name] + step > self.max_cumulative_norm:
            return self.rollback(name), False
        self._cumulative[name] += step
        return proposed, True

    # -- gated steps ----------------------------------------------------
    def ff_step(self, name: str, adapter_A, adapter_B,
                positive_activations, negative_activations, lr: float,
                **kwargs):
        """Forward-Forward step under toggle + drift guard.

        The pair (A, B) is guarded as one unit under ``name`` (snapshot
        of the concatenated flattened pair).  Returns
        ``(A_new, B_new, stats)`` with ``stats['applied']`` False when
        disabled or rolled back.
        """
        A, B = to_numpy(adapter_A), to_numpy(adapter_B)
        if not self.enabled:
            return A.copy(), B.copy(), {"applied": False,
                                        "reason": "disabled"}
        A_new, B_new, stats = ff_update(A, B, positive_activations,
                                        negative_activations, lr, **kwargs)
        flat_now = np.concatenate([A.ravel(), B.ravel()])
        flat_new = np.concatenate([A_new.ravel(), B_new.ravel()])
        used, applied = self._guard(name, flat_now, flat_new)
        stats["applied"] = applied
        if not applied:
            stats["reason"] = "drift_rollback"
            split = A.size
            A_new = used[:split].reshape(A.shape)
            B_new = used[split:].reshape(B.shape)
        return A_new, B_new, stats

    def hebbian_step(self, name: str, weights, pre, post,
                     modulator: float, lr: float, **kwargs):
        """Three-factor Hebbian step under toggle + drift guard."""
        W = to_numpy(weights)
        if not self.enabled:
            return W.copy(), {"applied": False, "reason": "disabled"}
        W_new, stats = hebbian_update(W, pre, post, modulator, lr, **kwargs)
        used, applied = self._guard(name, W, W_new)
        stats["applied"] = applied
        if not applied:
            stats["reason"] = "drift_rollback"
        return used, stats
