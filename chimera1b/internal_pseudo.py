"""Internal Pseudo-AI organs: physical parts of the model, not tools.

Stanley's ruling (2026-12-31 design round): the Pseudo-AI parts must be
actual physical, active, internal parts of the model -- not tools or
plugins the model can call.  This module is that mechanism: a set of
small ``nn.Module`` organs that sit inside the recurrent loop and operate
directly on the hidden state ``h`` every pass.  Nothing here is invoked
by name, emits tool tags, or waits for an external result; each organ
reads ``h``, computes its symbolic/numeric quantity differentiably, and
writes a gated residual delta back into ``h``.  Training shapes the
organs end-to-end through the ordinary language-modeling loss (plus any
aux losses the trainer chooses to add), exactly like any other layer.

Organs
------
- ``ArithmeticOrgan`` -- operand heads read operand pairs out of ``h``,
  an op gate mixes {+, -, *, /, min, max} NALU-style (differentiable
  soft selection over exact op semantics), and the result is projected
  back as a gated residual.  Division uses the smooth safe form
  ``a*b / (b*b + eps)`` (~a/b for |b| >> sqrt(eps), -> 0 as b -> 0, no
  singularity, finite gradients everywhere).
- ``IntervalOrgan`` -- lo/hi heads (hi >= lo by construction via
  softplus width); interval width is an uncertainty signal.
- ``ProbabilisticOrgan`` -- mean/logvar heads, a sampled latent rolled
  forward a few steps in latent space; per-token uncertainty scalar
  intended as an ACT halting bias (uncertain tokens ponder longer).
- ``GrammarOrgan`` -- bracket-state features + ``h`` produce a logit
  bias over the vocab (e.g. suppressing a closing bracket that does not
  match the open stack) plus a residual delta.
- ``SymbolicPriorityOrgan`` -- learned softmax gate over the other
  organs' deltas, conditioned on ``h``: which organ gets to write, and
  how much, is itself learned per token.

``InternalPseudoOrgans`` composes them: ``forward(h) -> (h_out, aux)``
with ``h_out`` the same shape as ``h`` and ``aux`` carrying uncertainty,
organ gates, interval bounds, arithmetic results, and the grammar logit
bias for the trainer / ACT halting / diagnostics.

Parameter budget: every organ works through a rank-128 bottleneck, so
the whole composite is ~1.9M parameters at d_model=1536 (asserted
< 6M in tests, analytically and, when torch is present, exactly).

Torch is imported lazily/guarded, mirroring ``chimera1b.model``:
importing this module without torch succeeds (the NumPy reference
semantics below stay usable), constructing an organ raises a clear
error.  The NumPy functions define the exact op semantics the torch
organs implement, so tests can verify arithmetic without torch.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

#: Arithmetic ops, in gate order.  The op gate is a softmax over these.
OPS = ("add", "sub", "mul", "div", "min", "max")
N_OPS = len(OPS)

#: Default bottleneck rank for every organ.
DEFAULT_RANK = 128
#: Operand pairs / interval channels per token.
DEFAULT_CHANNELS = 16
#: Bracket-state feature width consumed by GrammarOrgan.
DEFAULT_BRACKET_FEATURES = 16
#: Byte/hex/special vocab of the model (see config); logit-bias width.
DEFAULT_VOCAB_SIZE = 640

_DIV_EPS = 1e-6


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "chimera1b.internal_pseudo organs require PyTorch. Install "
            "it (see requirements.txt); the NumPy reference semantics "
            "in this module work without it.")


# ---------------------------------------------------------------------------
# NumPy reference semantics (exact definitions the torch organs mirror)
# ---------------------------------------------------------------------------

def arithmetic_results_numpy(a, b):
    """Exact per-op results for operand arrays ``a`` and ``b``.

    Returns an array with a new last axis of length ``N_OPS`` in
    ``OPS`` order: [a+b, a-b, a*b, a*b/(b*b+eps), min(a,b), max(a,b)].
    The division entry is the smooth safe form used by the torch organ.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.stack([
        a + b,
        a - b,
        a * b,
        a * b / (b * b + _DIV_EPS),
        np.minimum(a, b),
        np.maximum(a, b),
    ], axis=-1)


def apply_arithmetic_numpy(a, b, op_weights):
    """Soft op selection: ``sum_i w_i * op_i(a, b)``.

    ``op_weights`` broadcasts against ``a``/``b`` with a trailing axis
    of length ``N_OPS`` (softmax outputs in the torch organ; one-hot
    weights recover the exact single op).
    """
    results = arithmetic_results_numpy(a, b)
    w = np.asarray(op_weights, dtype=np.float64)
    return np.sum(results * w, axis=-1)


def interval_numpy(center, raw_width):
    """(lo, hi, width) with hi >= lo by construction.

    ``width = softplus(raw_width)``; lo/hi are center -/+ width/2.
    """
    center = np.asarray(center, dtype=np.float64)
    raw = np.asarray(raw_width, dtype=np.float64)
    width = np.logaddexp(0.0, raw)  # softplus, overflow-safe
    return center - 0.5 * width, center + 0.5 * width, width


def uncertainty_numpy(logvar):
    """Per-token uncertainty scalar: RMS latent std, always >= 0."""
    logvar = np.asarray(logvar, dtype=np.float64)
    return np.sqrt(np.mean(np.exp(logvar), axis=-1))


def internal_pseudo_param_count(d_model: int = 1536,
                                rank: int = DEFAULT_RANK,
                                channels: int = DEFAULT_CHANNELS,
                                bracket_features: int = DEFAULT_BRACKET_FEATURES,
                                vocab_size: int = DEFAULT_VOCAB_SIZE) -> int:
    """Analytic parameter count of ``InternalPseudoOrgans``.

    Mirrors the torch modules term by term (Linear weight + bias; the
    bottleneck down/up projections are bias-free, as in model.py's
    ``_lin`` default).  Tests assert this equals the constructed
    torch count when torch is available.
    """
    d, r, k = d_model, rank, channels
    down = d * r
    up = r * d
    scalar_gate = r + 1

    arithmetic = (down + up + scalar_gate
                  + (r * 2 * k + 2 * k)      # operand head
                  + (r * N_OPS + N_OPS)      # op gate
                  + (k * r + r))             # result encoder
    interval = (down + up + scalar_gate
                + (r * k + k)                # center head
                + (r * k + k)                # raw-width head
                + (3 * k * r + r))           # [lo, hi, width] encoder
    probabilistic = (down + up + scalar_gate
                     + (r * r + r)           # mean head
                     + (r * r + r)           # logvar head
                     + (r * r + r))          # latent rollout transition
    grammar = (down + up + scalar_gate
               + (bracket_features * r + r)  # bracket feature proj
               + (r * vocab_size + vocab_size))  # logit-bias head
    priority = down + (r * 4 + 4)            # gate over 4 organ deltas
    return arithmetic + interval + probabilistic + grammar + priority


# ---------------------------------------------------------------------------
# Torch organs
# ---------------------------------------------------------------------------

if _HAS_TORCH:

    def _lin(d_in: int, d_out: int, bias: bool = False) -> nn.Linear:
        layer = nn.Linear(d_in, d_out, bias=bias)
        nn.init.normal_(layer.weight, std=0.02)
        if bias:
            nn.init.zeros_(layer.bias)
        return layer

    class _OrganBase(nn.Module):
        """Shared rank-``rank`` bottleneck + scalar write gate.

        Every organ reads ``h`` through ``down``, computes in the
        bottleneck, and writes back through ``up`` scaled by a learned
        per-token gate in (0, 1) -- an organ that has nothing to say
        on a token can close its gate instead of corrupting ``h``.
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK):
            super().__init__()
            self.d_model = d_model
            self.rank = rank
            self.down = _lin(d_model, rank)
            self.up = _lin(rank, d_model)
            self.gate_head = _lin(rank, 1, bias=True)
            # Start mostly-closed: organs earn their write access.
            nn.init.constant_(self.gate_head.bias, -2.0)

        def _write(self, z, features):
            """features: (..., rank) -> (delta (..., d_model), gate (...,))."""
            gate = torch.sigmoid(self.gate_head(z)).squeeze(-1)
            delta = self.up(features) * gate.unsqueeze(-1)
            return delta, gate

    class ArithmeticOrgan(_OrganBase):
        """Differentiable arithmetic inside the hidden state.

        Operand heads read ``channels`` operand pairs (a, b) out of
        ``h``; the op gate softmax-mixes the six exact op results
        (NALU-style soft selection, so gradients reach both operands
        and the gate); the mixed result is encoded back to the
        bottleneck and written as a gated residual delta.
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK,
                     channels: int = DEFAULT_CHANNELS):
            super().__init__(d_model, rank)
            self.channels = channels
            self.operand_head = _lin(rank, 2 * channels, bias=True)
            self.op_gate_head = _lin(rank, N_OPS, bias=True)
            self.result_encoder = _lin(channels, rank, bias=True)

        @staticmethod
        def op_results(a, b):
            """(..., k) operands -> (..., k, N_OPS) exact op results."""
            return torch.stack([
                a + b,
                a - b,
                a * b,
                a * b / (b * b + _DIV_EPS),
                torch.minimum(a, b),
                torch.maximum(a, b),
            ], dim=-1)

        def forward(self, h):
            z = self.down(h)
            operands = self.operand_head(z)
            a, b = operands.chunk(2, dim=-1)
            op_weights = torch.softmax(self.op_gate_head(z), dim=-1)
            # (..., k, N_OPS) x (..., 1, N_OPS) -> (..., k)
            result = (self.op_results(a, b)
                      * op_weights.unsqueeze(-2)).sum(-1)
            delta, gate = self._write(z, self.result_encoder(result))
            aux = {"gate": gate, "op_weights": op_weights,
                   "operands_a": a, "operands_b": b, "result": result}
            return delta, aux

    class IntervalOrgan(_OrganBase):
        """Interval arithmetic head: lo/hi per channel, width = doubt.

        hi >= lo by construction (width is softplus).  Mean width is
        exposed as an uncertainty signal alongside the residual delta.
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK,
                     channels: int = DEFAULT_CHANNELS):
            super().__init__(d_model, rank)
            self.channels = channels
            self.center_head = _lin(rank, channels, bias=True)
            self.raw_width_head = _lin(rank, channels, bias=True)
            self.interval_encoder = _lin(3 * channels, rank, bias=True)

        def forward(self, h):
            z = self.down(h)
            center = self.center_head(z)
            width = F.softplus(self.raw_width_head(z))
            lo = center - 0.5 * width
            hi = center + 0.5 * width
            features = self.interval_encoder(
                torch.cat([lo, hi, width], dim=-1))
            delta, gate = self._write(z, features)
            aux = {"gate": gate, "lo": lo, "hi": hi, "width": width,
                   "uncertainty": width.mean(-1)}
            return delta, aux

    class ProbabilisticOrgan(_OrganBase):
        """Probabilistic latent organ with a short latent rollout.

        Mean/logvar heads parameterize a Gaussian over the bottleneck;
        a reparameterized sample (training only) is rolled forward
        ``rollout_steps`` through a learned latent transition, so the
        organ literally simulates a few steps of its own latent future
        inside the pass.  Per-token uncertainty (RMS latent std, >= 0)
        is exposed for ACT halting: ``halt_bias = -log1p(uncertainty)``
        makes uncertain tokens ponder longer.
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK,
                     rollout_steps: int = 3):
            super().__init__(d_model, rank)
            self.rollout_steps = rollout_steps
            self.mean_head = _lin(rank, rank, bias=True)
            self.logvar_head = _lin(rank, rank, bias=True)
            self.transition = _lin(rank, rank, bias=True)

        def forward(self, h, sample: Optional[bool] = None):
            z = self.down(h)
            mean = self.mean_head(z)
            logvar = self.logvar_head(z).clamp(-10.0, 10.0)
            if sample is None:
                sample = self.training
            if sample:
                latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
            else:
                latent = mean
            rolled = latent
            for _ in range(self.rollout_steps):
                rolled = torch.tanh(self.transition(rolled) + mean)
            delta, gate = self._write(z, rolled)
            uncertainty = torch.sqrt(torch.exp(logvar).mean(-1))
            aux = {"gate": gate, "mean": mean, "logvar": logvar,
                   "uncertainty": uncertainty,
                   "halt_bias": -torch.log1p(uncertainty)}
            return delta, aux

    class GrammarOrgan(_OrganBase):
        """Grammar/bracket organ: logit bias + residual delta.

        Consumes ``h`` plus explicit bracket-state features (open-stack
        depth/type encodings supplied by the runtime; zeros when not
        provided) and emits a per-token logit bias over the vocab --
        the internal, differentiable version of grammar-constrained
        decoding -- alongside its gated residual delta.
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK,
                     bracket_features: int = DEFAULT_BRACKET_FEATURES,
                     vocab_size: int = DEFAULT_VOCAB_SIZE):
            super().__init__(d_model, rank)
            self.bracket_features = bracket_features
            self.vocab_size = vocab_size
            self.bracket_proj = _lin(bracket_features, rank, bias=True)
            self.logit_bias_head = _lin(rank, vocab_size, bias=True)
            # Start at no bias: grammar pressure is learned, not imposed.
            nn.init.zeros_(self.logit_bias_head.weight)
            nn.init.zeros_(self.logit_bias_head.bias)

        def forward(self, h, bracket_features=None):
            z = self.down(h)
            if bracket_features is None:
                bracket_features = h.new_zeros(
                    h.shape[:-1] + (self.bracket_features,))
            features = z + self.bracket_proj(bracket_features)
            logit_bias = self.logit_bias_head(features)
            delta, gate = self._write(z, features)
            aux = {"gate": gate, "logit_bias": logit_bias}
            return delta, aux

    class SymbolicPriorityOrgan(nn.Module):
        """Learned per-token priority gate over organ deltas.

        Softmax gate conditioned on ``h`` decides how the arithmetic,
        interval, probabilistic, and grammar deltas are mixed before
        they are added back into ``h`` -- symbolic-vs-probabilistic
        priority is a learned, token-local decision, not a fixed
        schedule or an external router.
        """

        N_ORGANS = 4

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK):
            super().__init__()
            self.d_model = d_model
            self.rank = rank
            self.down = _lin(d_model, rank)
            self.gate_head = _lin(rank, self.N_ORGANS, bias=True)

        def forward(self, h, organ_deltas):
            """organ_deltas: (..., N_ORGANS, d_model) -> (mixed, gates)."""
            gates = torch.softmax(self.gate_head(self.down(h)), dim=-1)
            mixed = (organ_deltas * gates.unsqueeze(-1)).sum(-2)
            return mixed, gates

    #: Organ names in priority-gate order.
    ORGAN_NAMES = ("arithmetic", "interval", "probabilistic", "grammar")

    class InternalPseudoOrgans(nn.Module):
        """Composite: all Pseudo-AI organs as one internal layer.

        ``forward(h, bracket_features=None) -> (h_out, aux)`` where
        ``h_out = h + priority_mix(organ deltas)`` has ``h``'s shape,
        and ``aux`` carries per-token ``uncertainty`` (>= 0, interval
        width + probabilistic std), ``halt_bias`` for ACT, the
        ``organ_gates`` (..., 4) priority mix, each organ's own write
        gate, arithmetic result/op weights, interval lo/hi/width, and
        the grammar ``logit_bias`` (..., vocab_size).
        """

        def __init__(self, d_model: int, rank: int = DEFAULT_RANK,
                     channels: int = DEFAULT_CHANNELS,
                     bracket_features: int = DEFAULT_BRACKET_FEATURES,
                     vocab_size: int = DEFAULT_VOCAB_SIZE,
                     rollout_steps: int = 3):
            super().__init__()
            self.d_model = d_model
            self.rank = rank
            self.arithmetic = ArithmeticOrgan(d_model, rank, channels)
            self.interval = IntervalOrgan(d_model, rank, channels)
            self.probabilistic = ProbabilisticOrgan(
                d_model, rank, rollout_steps)
            self.grammar = GrammarOrgan(
                d_model, rank, bracket_features, vocab_size)
            self.priority = SymbolicPriorityOrgan(d_model, rank)

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def forward(self, h, bracket_features=None):
            d_arith, aux_arith = self.arithmetic(h)
            d_interval, aux_interval = self.interval(h)
            d_prob, aux_prob = self.probabilistic(h)
            d_grammar, aux_grammar = self.grammar(h, bracket_features)
            deltas = torch.stack(
                [d_arith, d_interval, d_prob, d_grammar], dim=-2)
            mixed, organ_gates = self.priority(h, deltas)
            uncertainty = (aux_prob["uncertainty"]
                           + aux_interval["uncertainty"])
            aux = {
                "uncertainty": uncertainty,
                "halt_bias": -torch.log1p(uncertainty),
                "organ_gates": organ_gates,
                "write_gates": {
                    "arithmetic": aux_arith["gate"],
                    "interval": aux_interval["gate"],
                    "probabilistic": aux_prob["gate"],
                    "grammar": aux_grammar["gate"],
                },
                "arithmetic_result": aux_arith["result"],
                "op_weights": aux_arith["op_weights"],
                "interval_lo": aux_interval["lo"],
                "interval_hi": aux_interval["hi"],
                "interval_width": aux_interval["width"],
                "logit_bias": aux_grammar["logit_bias"],
            }
            return h + mixed, aux

else:  # pragma: no cover - exercised only without torch

    def _missing(name):
        class _Missing:
            def __init__(self, *args, **kwargs):
                _require_torch()
        _Missing.__name__ = name
        return _Missing

    ArithmeticOrgan = _missing("ArithmeticOrgan")
    IntervalOrgan = _missing("IntervalOrgan")
    ProbabilisticOrgan = _missing("ProbabilisticOrgan")
    GrammarOrgan = _missing("GrammarOrgan")
    SymbolicPriorityOrgan = _missing("SymbolicPriorityOrgan")
    InternalPseudoOrgans = _missing("InternalPseudoOrgans")
    ORGAN_NAMES = ("arithmetic", "interval", "probabilistic", "grammar")
