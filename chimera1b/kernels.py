"""Chunkwise parallel kernels for the Chimera recurrent branches.

Pure-PyTorch chunkwise forms (matmul / triangular-solve based) plus a
NumPy reference implementation of exactly the same formulas.  The NumPy
path exists so mathematical equivalence against the sequential scans can
be *proven* on machines without torch (CI then proves the torch path,
including gradients).  No GPU/Triton kernels are claimed here; a Triton
implementation of these same chunkwise formulas is future work.

Which branches use what
-----------------------
Chunkwise (this module, mathematically equivalent to the sequential scan):

* Gated DeltaNet -- delta rule via the WY representation: within a chunk
  the write vectors solve a unit lower-triangular system
  ``(I + L) U = RHS`` (intra-chunk), and the associative state is carried
  between chunks (inter-chunk).  Per-token decay is folded in through
  cumulative-decay ratios, which are <= 1 for decay in (0, 1], so the
  formulation is numerically stable.
* TTT-E2E -- the fast-weight update ``W += eta * (v - W k) k^T`` is the
  same delta rule with decay 1 on the transposed state ``S = W^T``, so it
  reuses the identical kernel.
* LIV -- the depthwise short convolution was already parallel; the liquid
  recurrence ``s_t = alpha * s_{t-1} + (1 - alpha) * conv_t`` is a
  diagonal linear recurrence, evaluated chunkwise in semiseparable
  (decay-masked matmul) form.
* RMA -- Hebbian accumulation ``S = gamma * S + k v^T`` with readout
  ``S^T q`` is linear attention; chunkwise form is a decay-masked
  ``(q k^T) v`` intra-chunk term plus a decayed inter-chunk state carry.

Already parallel, no kernel needed: SuLoRA (per-token MLP), JEPA
(per-token predictor + aux loss).

Sequential by necessity (exact semantics preserved, not approximated):

* State Matrix -- ``h_t = decay*h + tanh(u_t + B(A h_{t-1}))``.  The tanh
  low-rank feedback makes the transition a nonlinear function of the
  previous state; compositions of such transitions have no finite
  semiseparable/WY form, so an exact chunkwise form does not exist
  without changing the mechanism.  (A diagonal *linear* state-space
  recurrence does chunk -- that is the LIV kernel above.)
* TITANS -- the write strength depends on the surprise norm
  ``||hidden - M^T k||``, a nonlinear function of the current memory
  state, coupling every write to all previous writes in a way no
  triangular system captures exactly.
* ROSA -- exact longest-suffix symbolic matching over token history;
  inherently sequential and data-dependent (and cheap relative to the
  matrix branches).

State contract: chunkwise functions take and return exactly the same
state shapes/dtypes as the sequential scans, so truncated-BPTT state
carry and single-token ``step()`` generation are unchanged.  Single-token
inputs (T == 1) should use the sequential path in ``model.py``; the
kernels also handle T == 1 correctly.

Precision: torch kernels accumulate internally in float32 (float64 if the
inputs are float64) and cast outputs/final state back to the input dtype.
Equivalence is asserted in float32/float64; in bf16 training the chunkwise
path will differ from a bf16 sequential scan by rounding (arguably for the
better, since accumulation is fp32), which is not a semantic change.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


def _check_chunk_size(chunk_size: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")


def _chunk_ranges(seq_len: int, chunk_size: int):
    _check_chunk_size(chunk_size)
    return [(s, min(s + chunk_size, seq_len))
            for s in range(0, seq_len, chunk_size)]


# ======================================================================
# NumPy reference implementations (sequential oracle + chunkwise proof)
# ======================================================================

def sequential_diagonal_recurrence_np(u, decay, h0):
    """h_t = decay_t * h_{t-1} + u_t.  u: (B,T,D); decay: scalar, (D,),
    (B,T,1) or (B,T,D); h0: (B,D).  Returns (h (B,T,D), h_final (B,D))."""
    u = np.asarray(u, dtype=np.float64)
    h = np.array(h0, dtype=np.float64, copy=True)
    decay = np.asarray(decay, dtype=np.float64)
    outs = []
    for t in range(u.shape[1]):
        a = decay if decay.ndim <= 1 else decay[:, t]
        h = a * h + u[:, t]
        outs.append(h.copy())
    out = np.stack(outs, 1) if outs else np.zeros_like(u)
    return out, h


def chunkwise_diagonal_recurrence_np(u, decay, h0, chunk_size: int = 64):
    """Semiseparable chunkwise form of the diagonal linear recurrence.

    Intra-chunk: decay-masked matmul ``h_t += sum_{s<=t} (prod_{r=s+1..t}
    a_r) u_s``.  Inter-chunk: ``h_t += (prod_{r<=t} a_r) h_start``.
    Per-token decay must be positive (log-domain ratios); constant
    per-channel decay may be any real (power form)."""
    _check_chunk_size(chunk_size)
    u = np.asarray(u, dtype=np.float64)
    h = np.array(h0, dtype=np.float64, copy=True)
    decay = np.asarray(decay, dtype=np.float64)
    B, T, D = u.shape
    if T == 0:
        return np.zeros_like(u), h
    outs = []
    for start, end in _chunk_ranges(T, chunk_size):
        uc = u[:, start:end]
        C = end - start
        idx = np.arange(C)
        diff = idx[:, None] - idx[None, :]          # t - s
        causal = diff >= 0
        if decay.ndim <= 1:
            alpha = np.broadcast_to(decay, (D,))
            # mask[t,s,d] = alpha_d ** (t-s) for s <= t else 0
            mask = np.where(causal[:, :, None],
                            alpha[None, None, :] ** np.maximum(diff, 0)[:, :, None],
                            0.0)
            carry = alpha[None, :] ** (idx[:, None] + 1)     # (C,D)
            hc = np.einsum("tsd,bsd->btd", mask, uc) \
                + carry[None, :, :] * h[:, None, :]
        else:
            a = np.broadcast_to(decay[:, start:end], (B, C, D))
            if np.any(a <= 0):
                raise ValueError(
                    "chunkwise per-token decay must be positive; "
                    "use the sequential scan for non-positive decay")
            log_cum = np.cumsum(np.log(a), axis=1)           # (B,C,D)
            # mask[b,t,s,d] = exp(log_cum[t] - log_cum[s]) = prod_{s+1..t} a
            mask = np.exp(log_cum[:, :, None, :] - log_cum[:, None, :, :]) \
                * causal[None, :, :, None]
            hc = np.einsum("btsd,bsd->btd", mask, uc) \
                + np.exp(log_cum) * h[:, None, :]
        outs.append(hc)
        h = hc[:, -1].copy()
    return np.concatenate(outs, 1), h


def sequential_delta_rule_np(q, k, v, beta, decay, state):
    """Gated delta rule, sequential oracle.

    q,k,v: (B,T,H,D); beta,decay: (B,T,H); state S: (B,H,D,D) with
    readout ``S^T q`` and write ``S += k * delta^T`` where
    ``delta = beta * (v - S_prev^T k)`` after decaying S by ``decay``.
    Returns (out (B,T,H,D), S_final)."""
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    beta = np.asarray(beta, dtype=np.float64)
    decay = np.asarray(decay, dtype=np.float64)
    S = np.array(state, dtype=np.float64, copy=True)
    B, T, H, D = q.shape
    outs = []
    for t in range(T):
        retrieved = np.einsum("bhij,bhi->bhj", S, k[:, t])
        delta = beta[:, t][:, :, None] * (v[:, t] - retrieved)
        S = decay[:, t][:, :, None, None] * S \
            + np.einsum("bhi,bhj->bhij", k[:, t], delta)
        outs.append(np.einsum("bhij,bhi->bhj", S, q[:, t]))
    out = np.stack(outs, 1) if outs else np.zeros_like(q)
    return out, S


def chunkwise_delta_rule_np(q, k, v, beta, decay, state,
                            chunk_size: int = 64):
    """WY-representation chunkwise delta rule (see module docstring).

    Within a chunk, write vectors U solve ``(I + L) U = RHS`` with
    ``L[t,s] = beta_t * (D_{t-1}/D_s) * (k_t . k_s)`` for s < t, where
    ``D_t = prod_{r<=t} decay_r`` (chunk-local, D_{-1} = 1), and
    ``RHS[t] = beta_t * (v_t - D_{t-1} * S_start^T k_t)``.  Outputs and
    the carried state use decay ratios D_t/D_s <= 1 for decay in (0,1],
    so no quantity blows up when decay is small.  Decay must be > 0."""
    _check_chunk_size(chunk_size)
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    beta = np.asarray(beta, dtype=np.float64)
    decay = np.asarray(decay, dtype=np.float64)
    if np.any(decay <= 0):
        raise ValueError("chunkwise delta rule requires decay > 0")
    S = np.array(state, dtype=np.float64, copy=True)
    B, T, H, D = q.shape
    if T == 0:
        return np.zeros_like(q), S
    outs = []
    for start, end in _chunk_ranges(T, chunk_size):
        C = end - start
        qc = q[:, start:end].transpose(0, 2, 1, 3)   # (B,H,C,D)
        kc = k[:, start:end].transpose(0, 2, 1, 3)
        vc = v[:, start:end].transpose(0, 2, 1, 3)
        bc = beta[:, start:end].transpose(0, 2, 1)   # (B,H,C)
        dc = decay[:, start:end].transpose(0, 2, 1)
        log_d = np.cumsum(np.log(dc), axis=2)        # log D_t
        log_d_prev = np.concatenate(
            [np.zeros_like(log_d[:, :, :1]), log_d[:, :, :-1]], axis=2)
        idx = np.arange(C)
        strict = idx[:, None] > idx[None, :]         # s < t
        causal = idx[:, None] >= idx[None, :]
        # ratio_prev[t,s] = D_{t-1} / D_s ; ratio_out[t,s] = D_t / D_s
        ratio_prev = np.exp(log_d_prev[:, :, :, None]
                            - log_d[:, :, None, :]) * strict
        ratio_out = np.exp(log_d[:, :, :, None]
                           - log_d[:, :, None, :]) * causal
        gram_kk = kc @ kc.transpose(0, 1, 3, 2)      # (B,H,C,C) k_t.k_s
        gram_qk = qc @ kc.transpose(0, 1, 3, 2)
        L = bc[:, :, :, None] * ratio_prev * gram_kk
        retrieved_start = np.einsum("bhij,bhci->bhcj", S, kc)
        rhs = bc[:, :, :, None] * (
            vc - np.exp(log_d_prev)[:, :, :, None] * retrieved_start)
        # Forward substitution for (I + L) U = rhs (unit lower-triangular).
        U = np.zeros_like(rhs)
        for t in range(C):
            U[:, :, t] = rhs[:, :, t] - np.einsum(
                "bhs,bhsd->bhd", L[:, :, t, :t], U[:, :, :t]) \
                if t else rhs[:, :, t]
        out_c = np.exp(log_d)[:, :, :, None] * np.einsum(
            "bhij,bhci->bhcj", S, qc) + (ratio_out * gram_qk) @ U
        outs.append(out_c.transpose(0, 2, 1, 3))
        # Inter-chunk carry: S = D_last * S + sum_s (D_last/D_s) k_s U_s^T
        w = np.exp(log_d[:, :, -1:] - log_d)         # (B,H,C)
        S = np.exp(log_d[:, :, -1])[:, :, None, None] * S + np.einsum(
            "bhc,bhci,bhcj->bhij", w, kc, U)
    return np.concatenate(outs, 1), S


def sequential_linear_attention_np(q, k, v, gamma, state):
    """RMA oracle: S = gamma*S + k v^T, out = S^T q (after the write)."""
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    S = np.array(state, dtype=np.float64, copy=True)
    outs = []
    for t in range(q.shape[1]):
        S = gamma * S + np.einsum("bhi,bhj->bhij", k[:, t], v[:, t])
        outs.append(np.einsum("bhij,bhi->bhj", S, q[:, t]))
    out = np.stack(outs, 1) if outs else np.zeros_like(q)
    return out, S


def chunkwise_linear_attention_np(q, k, v, gamma, state,
                                  chunk_size: int = 64):
    """Chunkwise RMA: decay-masked (q k^T) v intra-chunk term plus
    gamma-decayed inter-chunk state carry."""
    _check_chunk_size(chunk_size)
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    S = np.array(state, dtype=np.float64, copy=True)
    B, T, H, D = q.shape
    if T == 0:
        return np.zeros_like(q), S
    outs = []
    for start, end in _chunk_ranges(T, chunk_size):
        C = end - start
        qc = q[:, start:end].transpose(0, 2, 1, 3)
        kc = k[:, start:end].transpose(0, 2, 1, 3)
        vc = v[:, start:end].transpose(0, 2, 1, 3)
        idx = np.arange(C)
        diff = idx[:, None] - idx[None, :]
        mask = np.where(diff >= 0, float(gamma) ** np.maximum(diff, 0), 0.0)
        gram_qk = qc @ kc.transpose(0, 1, 3, 2)
        carry = float(gamma) ** (idx + 1)            # (C,)
        out_c = carry[None, None, :, None] * np.einsum(
            "bhij,bhci->bhcj", S, qc) + (mask * gram_qk) @ vc
        outs.append(out_c.transpose(0, 2, 1, 3))
        w = float(gamma) ** (C - 1 - idx)            # (C,)
        S = float(gamma) ** C * S + np.einsum(
            "c,bhci,bhcj->bhij", w, kc, vc)
    return np.concatenate(outs, 1), S


# ======================================================================
# PyTorch chunkwise kernels (mirror the NumPy formulas exactly)
# ======================================================================

if _HAS_TORCH:

    def _compute_dtype(*tensors):
        for t in tensors:
            if isinstance(t, torch.Tensor) and t.dtype == torch.float64:
                return torch.float64
        return torch.float32

    def chunkwise_diagonal_recurrence(u, decay, h0, chunk_size: int = 64):
        """Torch semiseparable diagonal recurrence.  u: (B,T,D);
        decay: scalar tensor/float, (D,), (B,T,1) or (B,T,D) (per-token
        decay must be > 0); h0: (B,D) or None.  Returns (h, h_final)
        in u's dtype.  Differentiable wrt u, decay, and h0."""
        _check_chunk_size(chunk_size)
        B, T, D = u.shape
        if h0 is None:
            h0 = u.new_zeros(B, D)
        if T == 0:
            return u, h0
        dtype = _compute_dtype(u, h0, decay if isinstance(decay, torch.Tensor)
                               else None)
        uc = u.to(dtype)
        h = h0.to(dtype)
        decay_t = decay.to(dtype) if isinstance(decay, torch.Tensor) \
            else torch.as_tensor(float(decay), dtype=dtype, device=u.device)
        outs = []
        for start, end in _chunk_ranges(T, chunk_size):
            chunk = uc[:, start:end]
            C = end - start
            idx = torch.arange(C, device=u.device)
            diff = idx[:, None] - idx[None, :]
            causal = diff >= 0
            if decay_t.ndim <= 1:
                alpha = decay_t.expand(D)
                mask = torch.where(
                    causal[:, :, None],
                    alpha[None, None, :] ** diff.clamp(min=0).to(dtype)[:, :, None],
                    torch.zeros((), dtype=dtype, device=u.device))
                carry = alpha[None, :] ** (idx.to(dtype)[:, None] + 1)
                hc = torch.einsum("tsd,bsd->btd", mask, chunk) \
                    + carry[None] * h[:, None, :]
            else:
                a = decay_t[:, start:end].expand(B, C, D)
                log_cum = torch.cumsum(torch.log(a.clamp(min=1e-20)), dim=1)
                mask = torch.exp(log_cum[:, :, None, :]
                                 - log_cum[:, None, :, :]) \
                    * causal[None, :, :, None].to(dtype)
                hc = torch.einsum("btsd,bsd->btd", mask, chunk) \
                    + torch.exp(log_cum) * h[:, None, :]
            outs.append(hc)
            h = hc[:, -1]
        return torch.cat(outs, 1).to(u.dtype), h.to(h0.dtype)

    def chunkwise_delta_rule(q, k, v, beta, decay, state,
                             chunk_size: int = 64):
        """Torch WY chunkwise gated delta rule.

        q,k,v: (B,T,H,D); beta,decay: (B,T,H) with decay > 0;
        state: (B,H,D,D) or None.  Returns (out (B,T,H,D), state_final)
        in q's / state's dtype.  Differentiable wrt all inputs; the
        intra-chunk triangular solve uses
        ``torch.linalg.solve_triangular`` (unit lower-triangular)."""
        _check_chunk_size(chunk_size)
        B, T, H, D = q.shape
        if state is None:
            state = q.new_zeros(B, H, D, D)
        if T == 0:
            return q, state
        dtype = _compute_dtype(q, k, v, beta, decay, state)
        qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
        bf, df = beta.to(dtype), decay.to(dtype)
        S = state.to(dtype)
        outs = []
        for start, end in _chunk_ranges(T, chunk_size):
            C = end - start
            qc = qf[:, start:end].transpose(1, 2)    # (B,H,C,D)
            kc = kf[:, start:end].transpose(1, 2)
            vc = vf[:, start:end].transpose(1, 2)
            bc = bf[:, start:end].transpose(1, 2)    # (B,H,C)
            dc = df[:, start:end].transpose(1, 2)
            log_d = torch.cumsum(torch.log(dc.clamp(min=1e-20)), dim=2)
            log_d_prev = torch.cat(
                [torch.zeros_like(log_d[:, :, :1]), log_d[:, :, :-1]], dim=2)
            idx = torch.arange(C, device=q.device)
            strict = (idx[:, None] > idx[None, :]).to(dtype)
            causal = (idx[:, None] >= idx[None, :]).to(dtype)
            ratio_prev = torch.exp(log_d_prev[:, :, :, None]
                                   - log_d[:, :, None, :]) * strict
            ratio_out = torch.exp(log_d[:, :, :, None]
                                  - log_d[:, :, None, :]) * causal
            gram_kk = kc @ kc.transpose(-1, -2)
            gram_qk = qc @ kc.transpose(-1, -2)
            L = bc[:, :, :, None] * ratio_prev * gram_kk
            retrieved_start = torch.einsum("bhij,bhci->bhcj", S, kc)
            rhs = bc[:, :, :, None] * (
                vc - torch.exp(log_d_prev)[:, :, :, None] * retrieved_start)
            # (I + L) U = rhs, unit lower-triangular WY solve.
            U = torch.linalg.solve_triangular(
                torch.eye(C, dtype=dtype, device=q.device) + L, rhs,
                upper=False, unitriangular=True)
            out_c = torch.exp(log_d)[:, :, :, None] * torch.einsum(
                "bhij,bhci->bhcj", S, qc) + (ratio_out * gram_qk) @ U
            outs.append(out_c.transpose(1, 2))
            w = torch.exp(log_d[:, :, -1:] - log_d)  # (B,H,C)
            S = torch.exp(log_d[:, :, -1])[:, :, None, None] * S \
                + torch.einsum("bhc,bhci,bhcj->bhij", w, kc, U)
        return torch.cat(outs, 1).to(q.dtype), S.to(state.dtype)

    def chunkwise_linear_attention(q, k, v, gamma, state,
                                   chunk_size: int = 64):
        """Torch chunkwise RMA / linear attention.  q,k,v: (B,T,H,D);
        gamma: float decay; state: (B,H,D,D) or None."""
        _check_chunk_size(chunk_size)
        B, T, H, D = q.shape
        if state is None:
            state = q.new_zeros(B, H, D, D)
        if T == 0:
            return q, state
        dtype = _compute_dtype(q, k, v, state)
        qf, kf, vf = q.to(dtype), k.to(dtype), v.to(dtype)
        S = state.to(dtype)
        g = float(gamma)
        outs = []
        for start, end in _chunk_ranges(T, chunk_size):
            C = end - start
            qc = qf[:, start:end].transpose(1, 2)
            kc = kf[:, start:end].transpose(1, 2)
            vc = vf[:, start:end].transpose(1, 2)
            idx = torch.arange(C, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = torch.where(
                diff >= 0,
                torch.full_like(diff, g, dtype=dtype) ** diff.clamp(min=0).to(dtype),
                torch.zeros((), dtype=dtype, device=q.device))
            gram_qk = qc @ kc.transpose(-1, -2)
            carry = g ** (idx.to(dtype) + 1)
            out_c = carry[None, None, :, None] * torch.einsum(
                "bhij,bhci->bhcj", S, qc) + (mask * gram_qk) @ vc
            outs.append(out_c.transpose(1, 2))
            w = g ** (C - 1 - idx).to(dtype)
            S = g ** C * S + torch.einsum("c,bhci,bhcj->bhij", w, kc, vc)
        return torch.cat(outs, 1).to(q.dtype), S.to(state.dtype)

    # Sequential torch references: fallback for T == 1 / debugging and
    # the gradient-equivalence oracle in tests.  model.py keeps its own
    # branch-level sequential scans (identical semantics).

    def sequential_delta_rule(q, k, v, beta, decay, state):
        B, T, H, D = q.shape
        S = q.new_zeros(B, H, D, D) if state is None else state
        outs = []
        for t in range(T):
            retrieved = torch.einsum("bhij,bhi->bhj", S, k[:, t])
            delta = beta[:, t].unsqueeze(-1) * (v[:, t] - retrieved)
            S = decay[:, t][:, :, None, None] * S \
                + torch.einsum("bhi,bhj->bhij", k[:, t], delta)
            outs.append(torch.einsum("bhij,bhi->bhj", S, q[:, t]))
        out = torch.stack(outs, 1) if outs else q
        return out, S

    def sequential_diagonal_recurrence(u, decay, h0):
        B, T, D = u.shape
        h = u.new_zeros(B, D) if h0 is None else h0
        outs = []
        for t in range(T):
            a = decay if not isinstance(decay, torch.Tensor) \
                or decay.ndim <= 1 else decay[:, t]
            h = a * h + u[:, t]
            outs.append(h)
        out = torch.stack(outs, 1) if outs else u
        return out, h

    def sequential_linear_attention(q, k, v, gamma, state):
        B, T, H, D = q.shape
        S = q.new_zeros(B, H, D, D) if state is None else state
        outs = []
        for t in range(T):
            S = gamma * S + torch.einsum("bhi,bhj->bhij", k[:, t], v[:, t])
            outs.append(torch.einsum("bhij,bhi->bhj", S, q[:, t]))
        out = torch.stack(outs, 1) if outs else q
        return out, S

else:  # pragma: no cover
    def _no_torch(*args, **kwargs):
        raise ImportError(
            "chimera1b.kernels torch kernels require PyTorch; the NumPy "
            "reference functions (*_np) work without it.")

    chunkwise_diagonal_recurrence = _no_torch
    chunkwise_delta_rule = _no_torch
    chunkwise_linear_attention = _no_torch
    sequential_delta_rule = _no_torch
    sequential_diagonal_recurrence = _no_torch
    sequential_linear_attention = _no_torch


__all__ = [
    "sequential_diagonal_recurrence_np",
    "chunkwise_diagonal_recurrence_np",
    "sequential_delta_rule_np",
    "chunkwise_delta_rule_np",
    "sequential_linear_attention_np",
    "chunkwise_linear_attention_np",
    "chunkwise_diagonal_recurrence",
    "chunkwise_delta_rule",
    "chunkwise_linear_attention",
    "sequential_delta_rule",
    "sequential_diagonal_recurrence",
    "sequential_linear_attention",
]
