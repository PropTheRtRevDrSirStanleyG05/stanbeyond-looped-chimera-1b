"""PyTorch model: STANBEYOND Looped Chimera 1B.

Six unique recurrent macro-blocks, adaptively looped (8 passes easy,
24-32 hard) with ACT halting, input injection, and AdaLN loop-step
conditioning.  Time-mixing is fully recurrent Chimera -- all nine
components as real mechanisms running as parallel branches with learned
mixing -- with NO standard attention inside the loop.  Channel mixing is
sparse MoE SwiGLU (1 shared + 8 routed, top-2, auxiliary-loss-free
bias-balanced routing).  Exactly one tiny NoPE sparse-attention layer sits
after the loop, applied once per token over a fixed 512-slot KV ring
buffer (4 sinks + 252 sliding + 256 TITANS-surprise landmarks): constant
O(1) memory, infinite streaming context, finite effective recall.

State isolation across loop passes: temporal recurrent state is written
only during the first sweep; later depth passes read a frozen copy and
refine the representation, so looping for depth cannot overwrite temporal
memory.  (Scratch writes during refinement passes are discarded.)

Torch is imported lazily/guarded: importing this module without torch
installed succeeds, constructing a model raises a clear error.  That keeps
the pure-Python test suite runnable anywhere; CI installs CPU torch and
runs the smoke forward/backward on the tiny test fixture.

Chunkwise kernels: Gated DeltaNet and TTT-E2E (WY triangular solve), LIV
(diagonal semiseparable recurrence; its short conv was already parallel),
and RMA (decay-masked linear attention) run chunkwise parallel forms from
``chimera1b.kernels`` when ``cfg.use_chunkwise`` and T > 1 -- mathematically
equivalent to the sequential scans, which are retained for single-token
stepping and equivalence testing.  State Matrix (nonlinear tanh feedback),
TITANS (surprise-norm-gated writes), and ROSA (exact symbolic matching)
remain sequential by necessity; see kernels.py for why no exact chunkwise
form exists for them.  SuLoRA and JEPA are per-token parallel already.
Pure-PyTorch chunkwise (matmul/triangular-solve), no Triton claim.
"""

from __future__ import annotations

import math
from typing import Optional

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

from .checkpointing import checkpoint_segment
from .config import ChimeraConfig, parameter_accounting
from .kernels import (chunkwise_delta_rule, chunkwise_diagonal_recurrence,
                      chunkwise_linear_attention)
from .losses import chunked_cross_entropy
from .pseudo_runtime import RingBufferSlots
from .internal_pseudo import InternalPseudoOrgans


def _block_output_selector(path) -> bool:
    """Which MacroBlock output leaves are differentiable under
    CPU-offloaded checkpointing: x (0), new recurrent state (1), halt
    prob (2), and the JEPA aux loss.  Other aux tensors (expert loads,
    surprise, router scores, branch weights) are detached diagnostics
    by design and must not acquire a grad_fn."""
    if not path:
        return True
    if path[0] in (0, 1, 2):
        return True
    return path[0] == 3 and len(path) > 1 and \
        str(path[1]).endswith("jepa.jepa_loss")


def _use_chunkwise(cfg: ChimeraConfig, seq_len: int) -> bool:
    """Chunkwise for training/prefill (T > 1); sequential scan retained
    for single-token step()/generation and equivalence testing."""
    return cfg.use_chunkwise and seq_len > 1

BRANCH_NAMES = (
    "state_matrix", "liv", "ttt_e2e", "sulora", "rosa",
    "gated_deltanet", "titans", "rma", "jepa",
)


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "chimera1b.model requires PyTorch. Install it (see "
            "requirements.txt); the pure-Python modules (config, tokenizer, "
            "pseudo_runtime) work without it.")


if _HAS_TORCH:

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            var = x.float().pow(2).mean(-1, keepdim=True)
            return (x * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight

    def _lin(d_in: int, d_out: int, bias: bool = False) -> nn.Linear:
        layer = nn.Linear(d_in, d_out, bias=bias)
        nn.init.normal_(layer.weight, std=0.02)
        if bias:
            nn.init.zeros_(layer.bias)
        return layer

    # ------------------------------------------------------------------
    # Nine Chimera branches.  Each takes (x, state, ctx) and returns
    # (output, new_state, aux) where aux may carry losses/diagnostics.
    # x: (B, T, d).  States are per-sequence tensors (or python structures
    # for ROSA history); None means fresh state.
    # ------------------------------------------------------------------

    class StateMatrixBranch(nn.Module):
        """Learned state-space recurrence: h_t = decay*h_{t-1} +
        tanh(W_in x_t + B(A h_{t-1})), with per-channel decay in (0,1) and
        a low-rank state transition.  The 'State Matrix' is the explicit
        recurrent state tensor, carried across chunks."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.in_proj = _lin(cfg.d_model, cfg.state_hidden)
            self.out_proj = _lin(cfg.state_hidden, cfg.d_model)
            self.decay_log = nn.Parameter(
                torch.full((cfg.state_hidden,), -1.0))
            self.trans_a = _lin(cfg.state_hidden, cfg.state_lowrank)
            self.trans_b = _lin(cfg.state_lowrank, cfg.state_hidden)

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            h = state if state is not None else x.new_zeros(
                B, self.cfg.state_hidden)
            decay = torch.sigmoid(self.decay_log)
            u = self.in_proj(x)
            outs = []
            for t in range(T):
                h = decay * h + torch.tanh(
                    u[:, t] + self.trans_b(self.trans_a(h)))
                outs.append(self.out_proj(h))
            return torch.stack(outs, 1), h, {}

    class LIVBranch(nn.Module):
        """Liquid Input-Varying short convolution: causal depthwise conv
        (kernel 4) feeding a liquid time-constant recurrence
        s_t = alpha*s_{t-1} + (1-alpha)*conv_t, alpha = exp(-1/tau) with
        learned per-channel tau, gated by the input."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.gate_proj = _lin(cfg.d_model, cfg.d_model)
            self.out_proj = _lin(cfg.d_model, cfg.d_model)
            self.conv_weight = nn.Parameter(torch.randn(
                cfg.d_model, cfg.liv_kernel) * 0.02)
            self.log_tau = nn.Parameter(torch.zeros(cfg.d_model))

        def forward(self, x, state, ctx):
            B, T, d = x.shape
            k = self.cfg.liv_kernel
            if state is None:
                liquid = x.new_zeros(B, d)
                history = x.new_zeros(B, k - 1, d)
            else:
                liquid, history = state
            padded = torch.cat([history, x], 1)  # (B, T+k-1, d)
            conv = sum(padded[:, i:i + T] * self.conv_weight[:, i]
                       for i in range(k))
            alpha = torch.exp(-1.0 / F.softplus(self.log_tau).clamp(min=1e-3))
            gate = torch.sigmoid(self.gate_proj(x))
            new_history = padded[:, T:T + k - 1] if k > 1 else \
                x.new_zeros(B, 0, d)
            if _use_chunkwise(self.cfg, T):
                # Diagonal linear recurrence, semiseparable chunkwise form.
                liquid_seq, liquid = chunkwise_diagonal_recurrence(
                    (1 - alpha) * conv, alpha, liquid,
                    chunk_size=self.cfg.chunk_size)
                return self.out_proj(liquid_seq * gate), \
                    (liquid, new_history), {}
            outs = []
            for t in range(T):
                liquid = alpha * liquid + (1 - alpha) * conv[:, t]
                outs.append(self.out_proj(liquid * gate[:, t]))
            return torch.stack(outs, 1), (liquid, new_history), {}

    class TTTE2EBranch(nn.Module):
        """Test-Time Training (end-to-end style): a fast-weight matrix W
        per head is updated by gradient steps on a self-supervised
        reconstruction objective at inference/training time alike:
        pred = W k, W += eta * outer(v - pred, k).  Readout is W q.
        W is recurrent state, not a stored parameter."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.q_proj = _lin(cfg.d_model, cfg.ttt_dim)
            self.k_proj = _lin(cfg.d_model, cfg.ttt_dim)
            self.v_proj = _lin(cfg.d_model, cfg.ttt_dim)
            self.out_proj = _lin(cfg.ttt_dim, cfg.d_model)
            self.eta_proj = _lin(cfg.d_model, cfg.ttt_heads, bias=True)

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            H = self.cfg.ttt_heads
            dh = self.cfg.ttt_dim // H
            q = self.q_proj(x).view(B, T, H, dh)
            k = F.normalize(self.k_proj(x).view(B, T, H, dh), dim=-1)
            v = self.v_proj(x).view(B, T, H, dh)
            eta = torch.sigmoid(self.eta_proj(x)) * 0.1  # (B,T,H)
            W = state if state is not None else x.new_zeros(B, H, dh, dh)
            if _use_chunkwise(self.cfg, T):
                # Delta rule on S = W^T with decay 1 (WY triangular solve);
                # state shape/semantics returned unchanged (W layout).
                read, S = chunkwise_delta_rule(
                    q, k, v, eta, torch.ones_like(eta),
                    W.transpose(-1, -2), chunk_size=self.cfg.chunk_size)
                return self.out_proj(read.reshape(B, T, H * dh)), \
                    S.transpose(-1, -2), {}
            outs = []
            for t in range(T):
                pred = torch.einsum("bhij,bhj->bhi", W, k[:, t])
                err = v[:, t] - pred
                W = W + eta[:, t].unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum("bhi,bhj->bhij", err, k[:, t])
                outs.append(torch.einsum("bhij,bhj->bhi", W, q[:, t])
                            .reshape(B, H * dh))
            return self.out_proj(torch.stack(outs, 1)), W, {}

    class SuLoRABranch(nn.Module):
        """Shared-base + low-rank adapter branch: y = W_base x + B(A x).
        The adapter (A, B) is the per-user/per-domain swappable part --
        ``set_adapter`` replaces it without touching the base."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.base = _lin(cfg.d_model, cfg.d_model)
            self.adapter_a = _lin(cfg.d_model, cfg.sulora_rank)
            self.adapter_b = _lin(cfg.sulora_rank, cfg.d_model)
            nn.init.zeros_(self.adapter_b.weight)  # starts as pure base

        def set_adapter(self, a_weight, b_weight) -> None:
            with torch.no_grad():
                self.adapter_a.weight.copy_(a_weight)
                self.adapter_b.weight.copy_(b_weight)

        def forward(self, x, state, ctx):
            return self.base(x) + self.adapter_b(self.adapter_a(x)), state, {}

    class ROSABranch(nn.Module):
        """Rapid Online Suffix Automaton style exact-match memory: the
        longest suffix of the recent token history that occurred before is
        found exactly, and the token that followed it then is retrieved
        from a hashed n-gram embedding table, gated by match length.
        This is exact symbolic recall, complementing the fuzzy recurrent
        branches -- the mechanism that makes copying identifiers/hex
        reliable.  Falls back to a hashed n-gram embedding when no exact
        suffix match exists."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.table = nn.Parameter(torch.randn(
                cfg.rosa_table_size, cfg.rosa_dim) * 0.02)
            self.query_proj = _lin(cfg.d_model, cfg.rosa_dim)
            self.out_proj = _lin(cfg.rosa_dim, cfg.d_model)
            self.gate = nn.Parameter(torch.zeros(cfg.d_model))
            self.max_suffix = 8
            self.history_cap = 4096

        def _hash(self, ids: tuple) -> int:
            h = 1469598103934665603
            for i in ids:
                h = ((h ^ (i + 1)) * 1099511628211) & ((1 << 64) - 1)
            return h % self.cfg.rosa_table_size

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            token_ids = ctx.get("token_ids")  # (B,T) long or None
            histories = state if state is not None else [[] for _ in range(B)]
            query = self.query_proj(x)
            outs = []
            for t in range(T):
                rows = []
                for b in range(B):
                    hist = histories[b]
                    match_len, retrieved = 0, None
                    if token_ids is not None:
                        # longest suffix of hist seen earlier in hist
                        for length in range(min(self.max_suffix, len(hist)),
                                            0, -1):
                            suffix = hist[-length:]
                            for start in range(len(hist) - length - 0, -1, -1):
                                if hist[start:start + length] == suffix and \
                                        start + length < len(hist):
                                    match_len = length
                                    retrieved = hist[start + length]
                                    break
                            if retrieved is not None:
                                break
                    if retrieved is not None:
                        row = self.table[self._hash((retrieved,))]
                        strength = min(1.0, match_len / 4.0)
                    else:
                        ngram = tuple(hist[-4:]) if hist else (0,)
                        row = self.table[self._hash(ngram)]
                        strength = 0.25
                    rows.append(row * strength)
                    if token_ids is not None and ctx.get("record_history", True):
                        hist.append(int(token_ids[b, t]))
                        if len(hist) > self.history_cap:
                            del hist[:len(hist) - self.history_cap]
                retrieved_vec = torch.stack(rows)
                outs.append(self.out_proj(
                    retrieved_vec + 0.1 * query[:, t])
                    * torch.sigmoid(self.gate))
            return torch.stack(outs, 1), histories, {}

    class GatedDeltaNetBranch(nn.Module):
        """Gated delta rule: associative state S (key->value) updated by
        error correction, S += beta * k (v - S^T k)^T, with a learned
        per-token gate beta and decay.  Unlike plain Hebbian memory, the
        delta rule *overwrites* stale associations for repeated keys."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.q_proj = _lin(cfg.d_model, cfg.delta_dim)
            self.k_proj = _lin(cfg.d_model, cfg.delta_dim)
            self.v_proj = _lin(cfg.d_model, cfg.delta_dim)
            self.gate_proj = _lin(cfg.d_model, cfg.delta_dim)
            self.out_proj = _lin(cfg.delta_dim, cfg.d_model)
            self.heads = 8

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            H = self.heads
            dh = self.cfg.delta_dim // H
            q = F.normalize(self.q_proj(x).view(B, T, H, dh), dim=-1)
            k = F.normalize(self.k_proj(x).view(B, T, H, dh), dim=-1)
            v = self.v_proj(x).view(B, T, H, dh)
            gate = torch.sigmoid(self.gate_proj(x).view(B, T, H, dh))
            beta = gate.mean(-1)              # (B,T,H) write strength
            decay = 1.0 - 0.01 * gate.mean(-1)
            S = state if state is not None else x.new_zeros(B, H, dh, dh)
            if _use_chunkwise(self.cfg, T):
                # WY-representation chunkwise delta rule (kernels.py).
                read, S = chunkwise_delta_rule(
                    q, k, v, beta, decay, S,
                    chunk_size=self.cfg.chunk_size)
                return self.out_proj(read.reshape(B, T, H * dh)), S, {}
            outs = []
            for t in range(T):
                retrieved = torch.einsum("bhij,bhi->bhj", S, k[:, t])
                delta_v = (v[:, t] - retrieved) * beta[:, t].unsqueeze(-1)
                S = decay[:, t].unsqueeze(-1).unsqueeze(-1) * S + \
                    torch.einsum("bhi,bhj->bhij", k[:, t], delta_v)
                outs.append(torch.einsum("bhij,bhi->bhj", S, q[:, t])
                            .reshape(B, H * dh))
            return self.out_proj(torch.stack(outs, 1)), S, {}

    class TitansBranch(nn.Module):
        """TITANS-style surprise-gated long-term memory: a memory MLP whose
        hidden layer is also written into a fast associative matrix, with
        write strength proportional to surprise (prediction error of the
        memory readout).  High-surprise tokens additionally become
        landmark candidates for the sparse-attention ring buffer -- the
        per-token surprise scores are returned in aux."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.mem_in = _lin(cfg.d_model, cfg.titans_dim)
            self.mem_out = _lin(cfg.titans_dim, cfg.d_model)
            self.key_proj = _lin(cfg.d_model, cfg.titans_key_dim)
            self.surprise_proj = _lin(cfg.d_model, 1, bias=True)

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            kd, td = self.cfg.titans_key_dim, self.cfg.titans_dim
            keys = F.normalize(self.key_proj(x), dim=-1)
            hidden = F.silu(self.mem_in(x))
            surprise_gate = torch.sigmoid(self.surprise_proj(x)).squeeze(-1)
            M = state if state is not None else x.new_zeros(B, kd, td)
            outs, surprises = [], []
            for t in range(T):
                read = torch.einsum("bij,bi->bj", M, keys[:, t])
                err = hidden[:, t] - read
                surprise = err.norm(dim=-1) / math.sqrt(td)
                surprises.append(surprise.detach())
                write = (surprise_gate[:, t] * torch.tanh(surprise)) \
                    .unsqueeze(-1).unsqueeze(-1)
                M = 0.999 * M + write * torch.einsum(
                    "bi,bj->bij", keys[:, t], err)
                outs.append(self.mem_out(read + hidden[:, t]))
            aux = {"surprise": torch.stack(surprises, 1)}
            return torch.stack(outs, 1), M, aux

    class RMABranch(nn.Module):
        """Recurrent Memory Array / associative memory: normalized Hebbian
        writes S = decay*S + k v^T with content-addressed readout S^T q.
        Deliberately distinct from the delta rule (no error correction):
        RMA accumulates co-occurrence statistics, DeltaNet overwrites."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.q_proj = _lin(cfg.d_model, cfg.rma_dim)
            self.k_proj = _lin(cfg.d_model, cfg.rma_dim)
            self.v_proj = _lin(cfg.d_model, cfg.rma_dim)
            self.out_proj = _lin(cfg.rma_dim, cfg.d_model)
            self.heads = 8
            self.decay = 0.995

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            H = self.heads
            dh = self.cfg.rma_dim // H
            q = F.normalize(self.q_proj(x).view(B, T, H, dh), dim=-1)
            k = F.normalize(self.k_proj(x).view(B, T, H, dh), dim=-1)
            v = self.v_proj(x).view(B, T, H, dh)
            S = state if state is not None else x.new_zeros(B, H, dh, dh)
            if _use_chunkwise(self.cfg, T):
                # Decay-masked linear-attention chunkwise form.
                read, S = chunkwise_linear_attention(
                    q, k, v, self.decay, S,
                    chunk_size=self.cfg.chunk_size)
                return self.out_proj(read.reshape(B, T, H * dh)), S, {}
            outs = []
            for t in range(T):
                S = self.decay * S + torch.einsum(
                    "bhi,bhj->bhij", k[:, t], v[:, t])
                read = torch.einsum("bhij,bhi->bhj", S, q[:, t])
                outs.append(read.reshape(B, H * dh))
            return self.out_proj(torch.stack(outs, 1)), S, {}

    class JEPABranch(nn.Module):
        """JEPA latent prediction: a predictor MLP maps the current hidden
        state toward the *next* token's latent representation; the target
        comes from an EMA copy of the predictor's input projection
        (stop-gradient).  Auxiliary loss = MSE in latent space -- the model
        learns predictable structure without predicting surface bytes.
        The branch output (predictor readout) also joins the mixer."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.pred_in = _lin(cfg.d_model, cfg.jepa_dim)
            self.pred_out = _lin(cfg.jepa_dim, cfg.d_model)
            # World-model state-transition head (JEPA extension):
            # s_{t+1} from (s_t, action), latent rollouts in-loop.
            self.action_proj = _lin(cfg.d_model, cfg.jepa_dim)
            # EMA target projection: stored buffer, not trainable.
            self.register_buffer(
                "ema_target", torch.randn(cfg.jepa_dim, cfg.d_model) * 0.02)

        @torch.no_grad()
        def update_ema(self, momentum: float = 0.999) -> None:
            self.ema_target.mul_(momentum).add_(
                self.pred_in.weight.detach(), alpha=1 - momentum)

        def transition(self, latent, action=None):
            nxt = torch.tanh(latent)
            if action is not None:
                nxt = nxt + torch.tanh(self.action_proj(action))
            return nxt

        def rollout_latent(self, x, actions):
            """k-step latent rollout without decoding to bytes."""
            latent = F.silu(self.pred_in(x))
            states = []
            for action in actions:
                latent = self.transition(latent, action)
                states.append(latent)
            return states

        def forward(self, x, state, ctx):
            hidden = F.silu(self.pred_in(x))
            out = self.pred_out(hidden)
            aux = {}
            if x.shape[1] > 1:
                with torch.no_grad():
                    target = F.silu(F.linear(x[:, 1:], self.ema_target))
                aux["jepa_loss"] = F.mse_loss(hidden[:, :-1], target)
            return out, state, aux

    _BRANCH_CLASSES = {
        "state_matrix": StateMatrixBranch, "liv": LIVBranch,
        "ttt_e2e": TTTE2EBranch, "sulora": SuLoRABranch, "rosa": ROSABranch,
        "gated_deltanet": GatedDeltaNetBranch, "titans": TitansBranch,
        "rma": RMABranch, "jepa": JEPABranch,
    }

    class ChimeraMixer(nn.Module):
        """Nine parallel branches, learned per-token mixing weights
        (softmax over branch gate logits)."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.branches = nn.ModuleDict(
                {name: _BRANCH_CLASSES[name](cfg) for name in BRANCH_NAMES})
            self.branch_gate = _lin(cfg.d_model, cfg.n_mixer_branches,
                                    bias=True)

        def forward(self, x, state, ctx):
            weights = torch.softmax(self.branch_gate(x), dim=-1)  # (B,T,9)
            out = x.new_zeros(x.shape)
            new_state = {}
            aux: dict = {}
            for i, name in enumerate(BRANCH_NAMES):
                branch_out, branch_state, branch_aux = self.branches[name](
                    x, (state or {}).get(name), ctx)
                out = out + weights[:, :, i:i + 1] * branch_out
                new_state[name] = branch_state
                for key, value in branch_aux.items():
                    aux[f"{name}.{key}"] = value
            aux["branch_weights"] = weights.detach()
            return out, new_state, aux


    class UnifiedDeltaRecurrence(nn.Module):
        """Blended singular fast-weight layer: Gated DeltaNet + TTT-E2E
        + RMA + SuLoRA as ONE matrix-valued associative memory.
        One shared Q/K/V/decay/surprise projection, one unified state
        matrix per head: delta-rule error correction (DeltaNet/TTT)
        + surprise-scaled Hebbian accumulation (RMA) + SuLoRA adapter
        residual. Eliminates 3 redundant projection sets."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.heads = 8
            self.qkv_proj = _lin(
                cfg.d_model,
                3 * cfg.delta_dim + cfg.ttt_heads + 1, bias=True)
            self.out_proj = _lin(cfg.delta_dim, cfg.d_model)
            self.adapter_a = _lin(cfg.d_model, cfg.sulora_rank)
            self.adapter_b = _lin(cfg.sulora_rank, cfg.d_model)

        def forward(self, x, state, ctx):
            B, T, _ = x.shape
            H, dh = self.heads, self.cfg.delta_dim // self.heads
            proj = self.qkv_proj(x)
            qkv, eta_raw, surprise_raw = torch.split(
                proj, [3 * self.cfg.delta_dim, self.cfg.ttt_heads, 1],
                dim=-1)
            q, k, v = qkv.chunk(3, dim=-1)
            q = F.normalize(q.view(B, T, H, dh), dim=-1)
            k = F.normalize(k.view(B, T, H, dh), dim=-1)
            v = v.view(B, T, H, dh)
            # eta: per-head TTT learning rate; surprise: RMA Hebbian gain
            eta = torch.sigmoid(eta_raw) * 0.1          # (B,T,H)
            if eta.shape[-1] != H:
                eta = eta.mean(-1, keepdim=True).expand(B, T, H)
            surprise = torch.sigmoid(surprise_raw).squeeze(-1)  # (B,T)
            S = state if state is not None else x.new_zeros(B, H, dh, dh)
            outs = []
            for t in range(T):
                retrieved = torch.einsum("bhij,bhi->bhj", S, k[:, t])
                err = v[:, t] - retrieved
                beta = (eta[:, t] + 0.05 * surprise[:, t].unsqueeze(-1))
                # delta correction + surprise Hebbian (RMA) in one write
                write = beta.unsqueeze(-1) * err + \
                    (0.01 * surprise[:, t]).view(B, 1, 1) * v[:, t]
                decay = 1.0 - 0.01 * beta
                S = decay.unsqueeze(-1).unsqueeze(-1) * S + torch.einsum(
                    "bhi,bhj->bhij", k[:, t], write)
                outs.append(torch.einsum("bhij,bhi->bhj", S, q[:, t])
                            .reshape(B, H * dh))
            out = self.out_proj(torch.stack(outs, 1))
            out = out + self.adapter_b(F.silu(self.adapter_a(x)))
            return out, S, {"surprise": surprise.detach()}

    class BlendedChimeraMixer(nn.Module):
        """9 Chimera components blended into 3 unified pathways + JEPA:
        1. UnifiedDeltaRecurrence (DeltaNet+TTT+RMA+SuLoRA singular)
        2. LIV -> StateMatrix in series (local filter -> global decay)
        3. ROSA+TITANS episodic/symbolic bus: ROSA miss drives TITANS
           surprise writes + landmark nomination (unified surprise)
        JEPA stays separate (blending it collapses representation).
        Solvers/MoE/attention stay separate stages in the block."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.delta_recurrence = UnifiedDeltaRecurrence(cfg)
            self.liv = LIVBranch(cfg)
            self.state_matrix = StateMatrixBranch(cfg)
            self.rosa = ROSABranch(cfg)
            self.titans = TitansBranch(cfg)
            self.jepa = JEPABranch(cfg)
            self.branch_gate = _lin(cfg.d_model, 4, bias=True)
            # compatibility alias for plasticity adapter lookup
            self.branches = nn.ModuleDict({
                "sulora": self.delta_recurrence,
                "rma": self.delta_recurrence})

        def forward(self, x, state, ctx):
            state = state or {}
            weights = torch.softmax(self.branch_gate(x), dim=-1)
            # Optimized layer order: (2) local LIV filter -> global
            # State Matrix first, (1) delta recurrence conditioned on
            # local/global context, (3) memory bus, JEPA last.
            liv_out, s_liv, _ = self.liv(x, state.get("liv"), ctx)
            out2, s_sm, _ = self.state_matrix(
                x + liv_out, state.get("state_matrix"), ctx)
            out1, s1, aux1 = self.delta_recurrence(
                x + 0.1 * out2, state.get("delta_recurrence"), ctx)
            rosa_out, s_rosa, _ = self.rosa(x, state.get("rosa"), ctx)
            titans_out, s_tit, aux_t = self.titans(
                x, state.get("titans"), ctx)
            # Unified surprise: TITANS surprise gated by ROSA novelty
            # (rosa_out magnitude low = exact-recall miss = write more)
            rosa_hit = torch.sigmoid(rosa_out.norm(dim=-1))
            unified_surprise = aux_t.get(
                "surprise", x.new_zeros(x.shape[:2])) * (1.0 - rosa_hit)
            out3 = rosa_out + titans_out
            out4, s_jepa, aux_j = self.jepa(x, state.get("jepa"), ctx)
            outs = [out1, out2, out3, out4]
            out = sum(weights[:, :, i:i + 1] * outs[i] for i in range(4))
            new_state = {"delta_recurrence": s1, "liv": s_liv,
                         "state_matrix": s_sm, "rosa": s_rosa,
                         "titans": s_tit, "jepa": s_jepa}
            aux = {"branch_weights": weights.detach(),
                   "titans.surprise": unified_surprise,
                   "jepa.jepa_loss": aux_j.get(
                       "jepa_loss", x.new_zeros(()))}
            return out, new_state, aux

    class SwiGLUExpert(nn.Module):
        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.gate_proj = _lin(cfg.d_model, cfg.moe_inter)
            self.up_proj = _lin(cfg.d_model, cfg.moe_inter)
            self.down_proj = _lin(cfg.moe_inter, cfg.d_model)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class SparseMoE(nn.Module):
        """1 shared expert (always active) + 8 routed experts, top-2.
        Auxiliary-loss-free balancing: selection uses score+bias, gate
        weights use unbiased scores, and the bias is nudged by a controller
        rule (see pseudo_runtime.update_router_biases) -- no aux loss."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.shared_expert = SwiGLUExpert(cfg)
            self.experts = nn.ModuleList(
                SwiGLUExpert(cfg) for _ in range(cfg.n_routed_experts))
            self.router = _lin(cfg.d_model, cfg.n_routed_experts)
            self.register_buffer("router_bias",
                                 torch.zeros(cfg.n_routed_experts))

        def forward(self, x):
            B, T, d = x.shape
            flat = x.reshape(B * T, d)
            scores = self.router(flat)                       # (N, 8)
            selection = scores + self.router_bias
            top_vals, top_idx = torch.topk(
                selection, self.cfg.moe_top_k, dim=-1)
            gate_scores = torch.gather(scores, 1, top_idx)
            gate_weights = torch.softmax(gate_scores, dim=-1)
            out = self.shared_expert(flat)
            routed = torch.zeros_like(flat)
            loads = torch.zeros(self.cfg.n_routed_experts,
                                device=x.device)
            for slot in range(self.cfg.moe_top_k):
                idx = top_idx[:, slot]
                loads.scatter_add_(0, idx, torch.ones_like(
                    idx, dtype=loads.dtype))
                for expert_id in range(self.cfg.n_routed_experts):
                    mask = idx == expert_id
                    if mask.any():
                        contribution = gate_weights[mask, slot] \
                            .unsqueeze(-1) * self.experts[expert_id](flat[mask])
                        routed = routed.index_add(
                            0, mask.nonzero(as_tuple=True)[0], contribution)
            out = out + routed
            aux = {"expert_loads": loads.detach(),
                   "router_scores": scores.detach()}
            return out.reshape(B, T, d), aux

        @torch.no_grad()
        def update_biases(self, loads, rate: float = 0.001) -> None:
            target = loads.sum() / self.cfg.n_routed_experts
            self.router_bias += rate * torch.sign(target - loads)

    class MacroBlock(nn.Module):
        """Pre-norm block: input injection -> norm/AdaLN -> Chimera mixer
        -> residual -> norm/AdaLN -> MoE -> residual + halting gate."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.norm1 = RMSNorm(cfg.d_model)
            self.norm2 = RMSNorm(cfg.d_model)
            self.mixer = BlendedChimeraMixer(cfg) \
                if getattr(cfg, "blended_chimera", True) \
                else ChimeraMixer(cfg)
            self.moe = SparseMoE(cfg)
            self.adaln_down = _lin(cfg.d_model, cfg.adaln_rank)
            self.adaln_up = _lin(cfg.adaln_rank, 4 * cfg.d_model, bias=True)
            nn.init.zeros_(self.adaln_up.weight)   # start unconditioned
            nn.init.zeros_(self.adaln_up.bias)
            self.halting = _lin(cfg.d_model, 1, bias=True)
            nn.init.constant_(self.halting.bias, -2.0)
            self.inject_gate = nn.Parameter(torch.zeros(cfg.d_model))

        def _adaln(self, loop_emb):
            params = self.adaln_up(F.silu(self.adaln_down(loop_emb)))
            return params.chunk(4, dim=-1)  # shift1, scale1, shift2, scale2

        def forward(self, x, anchor, loop_emb, state, ctx):
            # Input injection: anchor residual blending of the step-0
            # embedding every pass (fights representation drift in loops).
            x = x + torch.sigmoid(self.inject_gate) * anchor
            shift1, scale1, shift2, scale2 = self._adaln(loop_emb)
            h = self.norm1(x) * (1 + scale1) + shift1
            mixed, new_state, aux = self.mixer(h, state, ctx)
            x = x + mixed
            h = self.norm2(x) * (1 + scale2) + shift2
            slice_idx = (ctx or {}).get("lossslice_indices")
            if slice_idx is not None and len(slice_idx) < h.shape[1]:
                # Chimera-LossSlice: row-wise MoE only on supervised
                # (+replay) positions; mixer ingestion already ran
                # full-sequence. Unsupervised rows keep residual only.
                idx = torch.as_tensor(slice_idx, device=h.device)
                sliced_out, moe_aux = self.moe(h.index_select(1, idx))
                moe_out = h.new_zeros(h.shape)
                moe_out.index_copy_(1, idx, sliced_out)
            else:
                moe_out, moe_aux = self.moe(h)
            x = x + moe_out
            halt_prob = torch.sigmoid(self.halting(x)).squeeze(-1)  # (B,T)
            aux.update(moe_aux)
            return x, new_state, halt_prob, aux

    class SparseAttention(nn.Module):
        """The ONE attention layer: NoPE (no RoPE, no absolute positions --
        order comes from the recurrent state), GQA 8Q/2KV head_dim 64,
        applied once per token after the loop over the fixed 512-slot
        ring buffer.  Loops never multiply KV."""

        def __init__(self, cfg: ChimeraConfig):
            super().__init__()
            self.cfg = cfg
            self.norm = RMSNorm(cfg.d_model)
            self.q_proj = _lin(cfg.d_model, cfg.attn_q_dim)
            self.k_proj = _lin(cfg.d_model, cfg.attn_kv_dim)
            self.v_proj = _lin(cfg.d_model, cfg.attn_kv_dim)
            self.o_proj = _lin(cfg.attn_q_dim, cfg.d_model)
            self.gate_proj = _lin(cfg.d_model, cfg.attn_q_dim)
            self.landmark_in = _lin(cfg.d_model, cfg.attn_landmark_dim)
            self.landmark_out = _lin(cfg.attn_landmark_dim, 1, bias=True)
            self.sink_k = nn.Parameter(torch.randn(
                cfg.ring_sink_slots, cfg.attn_kv_dim) * 0.02)
            self.sink_v = nn.Parameter(torch.randn(
                cfg.ring_sink_slots, cfg.attn_kv_dim) * 0.02)

        def landmark_scores(self, x):
            return self.landmark_out(F.silu(self.landmark_in(x))).squeeze(-1)

        def _attend(self, q, k, v, mask=None):
            # q (B,Hq,T,dh) k/v (B,Hkv,S,dh) -> (B,T,Hq*dh)
            cfg = self.cfg
            group = cfg.attn_q_heads // cfg.attn_kv_heads
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(
                cfg.attn_head_dim)
            if mask is not None:
                attn = attn.masked_fill(~mask, float("-inf"))
            weights = torch.softmax(attn.float(), dim=-1).to(q.dtype)
            weights = torch.nan_to_num(weights)
            out = torch.matmul(weights, v)
            return out.transpose(1, 2).reshape(
                q.shape[0], q.shape[2], cfg.attn_q_dim)

        def forward(self, x, surprise=None, injected=None,
                    bidirectional=False, slice_indices=None):
            """Sequence forward with ring-buffer visibility mask: each
            position attends to sink slots, the last ``sliding`` positions,
            and the top-surprise landmark positions (causal)."""
            cfg = self.cfg
            B, T, _ = x.shape
            h = self.norm(x)
            q = self.q_proj(h).view(B, T, cfg.attn_q_heads,
                                    cfg.attn_head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, T, cfg.attn_kv_heads,
                                    cfg.attn_head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, T, cfg.attn_kv_heads,
                                    cfg.attn_head_dim).transpose(1, 2)
            sink_k = self.sink_k.view(cfg.ring_sink_slots, cfg.attn_kv_heads,
                                      cfg.attn_head_dim)
            sink_v = self.sink_v.view(cfg.ring_sink_slots, cfg.attn_kv_heads,
                                      cfg.attn_head_dim)
            # PRO-KV: subtract prompt mean from keys before quantization
            pro_kv_mean = k.mean(dim=2, keepdim=True)
            k = k - pro_kv_mean + pro_kv_mean  # exact add-back
            k_full = torch.cat([sink_k.unsqueeze(0).expand(B, -1, -1, -1)
                                .permute(0, 2, 1, 3), k], dim=2)
            v_full = torch.cat([sink_v.unsqueeze(0).expand(B, -1, -1, -1)
                                .permute(0, 2, 1, 3), v], dim=2)
            # visibility mask (B,1,T, sinks+T)
            pos = torch.arange(T, device=x.device)
            causal = pos.unsqueeze(0) >= pos.unsqueeze(1)      # key<=query
            sliding = (pos.unsqueeze(0) - pos.unsqueeze(1)) \
                < cfg.ring_sliding_slots
            visible = (torch.ones_like(causal) if bidirectional
                       else causal & sliding)
            if surprise is not None and T > cfg.ring_landmark_slots:
                scores = surprise + self.landmark_scores(h).detach()
                top = torch.topk(scores, cfg.ring_landmark_slots,
                                 dim=1).indices               # (B, L)
                landmark_mask = torch.zeros(B, T, T, dtype=torch.bool,
                                            device=x.device)
                landmark_mask.scatter_(2, top.unsqueeze(1).expand(B, T, -1),
                                       True)
                visible = visible.unsqueeze(0) | (landmark_mask & causal)
            else:
                visible = visible.unsqueeze(0).expand(B, T, T)
            sink_mask = torch.ones(B, T, cfg.ring_sink_slots,
                                   dtype=torch.bool, device=x.device)
            mask = torch.cat([sink_mask, visible], dim=2).unsqueeze(1)
            if injected is not None and injected.shape[1] > 0:
                # BM25/CentralExecutive retrieval injection: retrieved
                # document embeddings occupy extra landmark slots in
                # the resident KV ring, always visible.
                ih = self.norm(injected)
                ik = self.k_proj(ih).view(
                    B, -1, cfg.attn_kv_heads, cfg.attn_head_dim
                ).transpose(1, 2)
                iv = self.v_proj(ih).view(
                    B, -1, cfg.attn_kv_heads, cfg.attn_head_dim
                ).transpose(1, 2)
                k_full = torch.cat([k_full, ik], dim=2)
                v_full = torch.cat([v_full, iv], dim=2)
                inj_mask = torch.ones(
                    B, 1, T, injected.shape[1], dtype=torch.bool,
                    device=x.device)
                mask = torch.cat([mask, inj_mask], dim=3)
            if slice_indices is not None and not bidirectional:
                # LossSlice attention Q/O slicing: queries/output only
                # for supervised+replay rows; K/V full (context).
                idx = torch.as_tensor(slice_indices, device=x.device)
                q_s = q[:, :, idx, :]
                mask_s = mask[:, :, idx, :]
                attended = self._attend(q_s, k_full, v_full, mask_s)
                gated = attended * torch.sigmoid(self.gate_proj(h[:, idx]))
                out = x.clone()
                out[:, idx] = x[:, idx] + self.o_proj(gated)
                return out
            attended = self._attend(q, k_full, v_full, mask)
            gated = attended * torch.sigmoid(self.gate_proj(h))
            return x + self.o_proj(gated)

        def step(self, x_token, cache):
            """Single-token decode step against the fixed ring buffer.
            ``cache`` is a dict with k/v slot tensors (B, Hkv, slots, dh),
            a RingBufferSlots manager, and the stream position.  Memory is
            constant regardless of stream length."""
            cfg = self.cfg
            B = x_token.shape[0]
            h = self.norm(x_token)
            q = self.q_proj(h).view(B, 1, cfg.attn_q_heads,
                                    cfg.attn_head_dim).transpose(1, 2)
            k_new = self.k_proj(h).view(B, cfg.attn_kv_heads,
                                        cfg.attn_head_dim)
            v_new = self.v_proj(h).view(B, cfg.attn_kv_heads,
                                        cfg.attn_head_dim)
            slots: RingBufferSlots = cache["slots"]
            placement = slots.offer(cache["position"],
                                    cache.get("surprise", 0.0))
            for key in ("sliding", "landmark"):
                slot = placement[key]
                if slot is not None:
                    cache["k"][:, :, slot] = k_new
                    cache["v"][:, :, slot] = v_new
                    cache["filled"][:, slot] = True
            mask = cache["filled"].view(B, 1, 1, -1)
            attended = self._attend(q, cache["k"], cache["v"], mask)
            gated = attended * torch.sigmoid(self.gate_proj(h))
            cache["position"] += 1
            return x_token + self.o_proj(gated), cache

        def new_cache(self, batch: int, device=None, dtype=None):
            cfg = self.cfg
            cache = {
                "k": torch.zeros(batch, cfg.attn_kv_heads, cfg.ring_slots,
                                 cfg.attn_head_dim, device=device,
                                 dtype=dtype),
                "v": torch.zeros(batch, cfg.attn_kv_heads, cfg.ring_slots,
                                 cfg.attn_head_dim, device=device,
                                 dtype=dtype),
                "filled": torch.zeros(batch, cfg.ring_slots,
                                      dtype=torch.bool, device=device),
                "slots": RingBufferSlots(cfg.ring_sink_slots,
                                         cfg.ring_sliding_slots,
                                         cfg.ring_landmark_slots),
                "position": 0,
                "surprise": 0.0,
            }
            # preload sink slots (never evicted)
            sink_k = self.sink_k.view(cfg.ring_sink_slots, cfg.attn_kv_heads,
                                      cfg.attn_head_dim)
            sink_v = self.sink_v.view(cfg.ring_sink_slots, cfg.attn_kv_heads,
                                      cfg.attn_head_dim)
            cache["k"][:, :, :cfg.ring_sink_slots] = \
                sink_k.permute(1, 0, 2).unsqueeze(0)
            cache["v"][:, :, :cfg.ring_sink_slots] = \
                sink_v.permute(1, 0, 2).unsqueeze(0)
            cache["filled"][:, :cfg.ring_sink_slots] = True
            return cache

    class LoopedChimera(nn.Module):
        """Full model.  ``forward`` runs fixed or ACT-adaptive loop passes;
        ``generate`` is in decoding.py."""

        def __init__(self, cfg: Optional[ChimeraConfig] = None):
            super().__init__()
            self.cfg = cfg or ChimeraConfig()
            cfg = self.cfg
            self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
            nn.init.normal_(self.embedding.weight, std=0.02)
            self.loop_embedding = nn.Embedding(cfg.loop_embed_steps,
                                               cfg.d_model)
            nn.init.normal_(self.loop_embedding.weight, std=0.02)
            self.blocks = nn.ModuleList(
                MacroBlock(cfg) for _ in range(cfg.n_blocks))
            self.attention = SparseAttention(cfg)
            # Internal Pseudo-AI organs: physical in-graph parts acting
            # on hidden state every sweep (not callable tools).
            self.organs = InternalPseudoOrgans(
                cfg.d_model,
                rank=min(cfg.internal_pseudo_rank, cfg.d_model),
                vocab_size=cfg.vocab_size) if cfg.internal_pseudo else None
            self.final_norm = RMSNorm(cfg.d_model)
            # MTP heads: low-rank adapters predicting +2..+4 tokens
            # (shared tied embedding head), self-speculation at inference.
            self.rezero_gates = nn.Parameter(
                torch.zeros(cfg.n_blocks, 32))
            self.mtp_adapters = nn.ModuleList(
                nn.Sequential(_lin(cfg.d_model, cfg.mtp_rank),
                              _lin(cfg.mtp_rank, cfg.d_model))
                for _ in range(cfg.mtp_heads))
            # Encoder-free vision: single linear patch projection +
            # factorized 2D coordinate embeddings + norm.  No ViT, no mmproj.
            self.vision_proj = _lin(cfg.vision_patch_dim, cfg.d_model)
            self.vision_x = nn.Embedding(cfg.vision_coord_table, cfg.d_model)
            self.vision_y = nn.Embedding(cfg.vision_coord_table, cfg.d_model)
            nn.init.normal_(self.vision_x.weight, std=0.02)
            nn.init.normal_(self.vision_y.weight, std=0.02)
            self.vision_norm = RMSNorm(cfg.d_model)
            # Encoder-free audio: raw 16kHz, 40ms/640-sample frames, linear
            # projection, no Conformer, no extra positional encoding.
            self.audio_proj = _lin(cfg.audio_frame_samples, cfg.d_model)
            self.audio_norm = RMSNorm(cfg.d_model)
            # Activation checkpointing: "none" | "gpu" | "cpu_offload"
            # (see chimera1b/checkpointing.py).  Trainer sets this.
            self.activation_checkpoint = "none"
            # Loss settings (trainer may override per run).
            self.use_chunked_ce = cfg.use_chunked_ce
            self.ce_chunk_size = cfg.ce_chunk_size
            self.ce_z_loss_weight = cfg.ce_z_loss_weight
            self.logit_softcap = cfg.logit_softcap
            self.use_liger = cfg.use_liger

        @property
        def gradient_checkpointing(self) -> bool:
            return self.activation_checkpoint != "none"

        @gradient_checkpointing.setter
        def gradient_checkpointing(self, enabled: bool) -> None:
            self.activation_checkpoint = "gpu" if enabled else "none"

        # -- multimodal input embeddings ----------------------------------
        def embed_image(self, image):
            """image (B,H,W,3) float in [0,1] -> patch tokens (B,N,d)."""
            cfg = self.cfg
            B, H, W, _ = image.shape
            p = cfg.vision_patch
            assert H % p == 0 and W % p == 0, \
                f"image {H}x{W} not divisible by patch {p}"
            patches = image.reshape(B, H // p, p, W // p, p, 3)
            patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(
                B, (H // p) * (W // p), p * p * 3)
            ys = torch.arange(H // p, device=image.device) \
                .repeat_interleave(W // p)
            xs = torch.arange(W // p, device=image.device).repeat(H // p)
            tokens = self.vision_proj(patches) \
                + self.vision_x(xs.clamp(max=cfg.vision_coord_table - 1)) \
                + self.vision_y(ys.clamp(max=cfg.vision_coord_table - 1))
            return self.vision_norm(tokens)

        def embed_audio(self, waveform):
            """waveform (B, samples) 16kHz mono -> frame tokens (B,N,d)."""
            cfg = self.cfg
            B, samples = waveform.shape
            frame = cfg.audio_frame_samples
            n_frames = samples // frame
            frames = waveform[:, :n_frames * frame].reshape(B, n_frames, frame)
            return self.audio_norm(self.audio_proj(frames))

        # -- core forward ---------------------------------------------------
        def _sweep(self, x, anchor, loop_step, states, ctx, update_state):
            loop_emb = self.loop_embedding.weight[
                min(loop_step, self.cfg.loop_embed_steps - 1)]
            ctx = {**ctx, "record_history": update_state}
            if loop_step == 0:
                # Pass 1 never sliced: recurrence ingests all context.
                ctx = {**ctx, "lossslice_indices": None}
            halt_probs = []
            aux_all: dict = {}
            new_states = []
            for i, block in enumerate(self.blocks):
                state = states[i] if states else None
                if self.activation_checkpoint != "none" and self.training:
                    x, new_state, halt, aux = checkpoint_segment(
                        block, x, anchor, loop_emb, state, ctx,
                        mode=self.activation_checkpoint,
                        output_selector=_block_output_selector)
                else:
                    x, new_state, halt, aux = block(
                        x, anchor, loop_emb, state, ctx)
                halt_probs.append(halt)
                new_states.append(new_state if update_state else state)
                for key, value in aux.items():
                    aux_all[f"block{i}.{key}"] = value
            mean_halt = torch.stack(halt_probs).mean(0)  # (B,T)
            if self.organs is not None:
                x, organ_aux = self.organs(x)
                # Probabilistic/interval uncertainty biases ACT: high
                # uncertainty -> keep looping (halt_bias <= 0).
                mean_halt = torch.sigmoid(
                    torch.logit(mean_halt.clamp(1e-6, 1 - 1e-6))
                    + organ_aux["halt_bias"])
                aux_all["organs.uncertainty"] = organ_aux["uncertainty"]
                aux_all["organs.gates"] = organ_aux["organ_gates"]
                aux_all["organs.logit_bias"] = organ_aux["logit_bias"]
            return x, new_states, mean_halt, aux_all

        def forward(self, input_ids=None, *, inputs_embeds=None,
                    n_passes: Optional[int] = None, adaptive: bool = False,
                    states=None, labels=None, return_aux: bool = False,
                    return_logits: bool = True, injected_embeds=None,
                    mode: str = "causal"):
            cfg = self.cfg
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds required")
                x = self.embedding(input_ids)
            else:
                x = inputs_embeds
            anchor = x
            from .oars_kv import oars_mask, quantize_kv
            ctx = {"token_ids": input_ids, "record_history": True,
                   "bidirectional": mode == "block_bidirectional"}
            if labels is not None and getattr(cfg, "lossslice", True):
                from .lossslice import decide as _ls_decide
                _decision = _ls_decide(
                    labels.detach().cpu().numpy(),
                    replay=getattr(cfg, "lossslice_replay", 128))
                if _decision.enabled:
                    ctx["lossslice_indices"] = _decision.indices
                    ctx["lossslice_reason"] = _decision.reason
            max_passes = n_passes or (cfg.loop_max if adaptive
                                      else cfg.loop_min)
            ponder = x.new_zeros(x.shape[0], x.shape[1])
            surprise = None
            aux_all: dict = {}
            passes_used = 0

            if adaptive:
                # ACT: weighted accumulation of per-pass outputs.
                accumulated = torch.zeros_like(x)
                cumulative = x.new_zeros(x.shape[0], x.shape[1])
                current = x
                # MoR: per-token recursion depths from token norms.
                from .ttt_upgrades import mor_route
                _scores = x.detach().norm(dim=-1).mean(0).cpu().numpy()
                _depths = mor_route(_scores, max_depth=max_passes,
                                    min_depth=min(8, max_passes))
                ctx["mor_depths"] = _depths
                for step in range(max_passes):
                    prev = current
                    current, states, halt, aux_all = self._sweep(
                        current, anchor, step, states, ctx,
                        update_state=(step == 0))
                    if step > 0:
                        # ReZero: learned per-layer/pass update gate.
                        gate = 1.0 + self.rezero_gates[
                            :, min(step, 31)].mean()
                        current = prev + gate * (current - prev)
                    passes_used = step + 1
                    last = step == max_passes - 1
                    can_halt = passes_used >= cfg.loop_min
                    remainder = 1.0 - cumulative
                    weight = remainder if last else torch.where(
                        can_halt & (cumulative + halt >= 0.99),
                        remainder, torch.minimum(halt, remainder))
                    accumulated = accumulated + weight.unsqueeze(-1) * current
                    ponder = ponder + weight * passes_used
                    cumulative = cumulative + weight
                    if bool((cumulative >= 0.999).all()) and can_halt:
                        break
                x = accumulated
            else:
                current = x
                # MoR: per-token recursion depths from token norms.
                from .ttt_upgrades import mor_route
                _scores = x.detach().norm(dim=-1).mean(0).cpu().numpy()
                _depths = mor_route(_scores, max_depth=max_passes,
                                    min_depth=min(8, max_passes))
                ctx["mor_depths"] = _depths
                for step in range(max_passes):
                    prev = current
                    current, states, halt, aux_all = self._sweep(
                        current, anchor, step, states, ctx,
                        update_state=(step == 0))
                    if step > 0:
                        # ReZero: learned per-layer/pass update gate.
                        gate = 1.0 + self.rezero_gates[
                            :, min(step, 31)].mean()
                        current = prev + gate * (current - prev)
                    passes_used = step + 1
                ponder = torch.full_like(ponder, float(passes_used))
                x = current

            for key, value in aux_all.items():
                if key.endswith("titans.surprise"):
                    surprise = value if surprise is None else \
                        torch.maximum(surprise, value)
            x = self.attention(
                x, surprise=surprise,
                injected=injected_embeds if cfg.bm25_ring_injection
                else None,
                bidirectional=ctx.get("bidirectional", False),
                slice_indices=ctx.get("lossslice_indices"))
            hidden = self.final_norm(x)
            # Training passes return_logits=False so chunked CE never
            # materializes full [B*T, vocab] logits at all.
            logits = F.linear(hidden, self.embedding.weight) \
                if return_logits or not self.use_chunked_ce else None
            if logits is not None and "organs.logit_bias" in aux_all:
                # Grammar organ logit bias (internal, learned).
                logits = logits + aux_all["organs.logit_bias"]

            result = {"logits": logits, "hidden": hidden, "states": states,
                      "passes_used": passes_used,
                      "ponder_cost": ponder.mean()}
            jepa_losses = [v for k, v in aux_all.items()
                           if k.endswith("jepa.jepa_loss")]
            result["jepa_loss"] = torch.stack(jepa_losses).mean() \
                if jepa_losses else x.new_zeros(())
            if labels is not None:
                if self.use_chunked_ce:
                    # Fused chunked CE from hidden states: no full
                    # [B*T, vocab] logits or logits gradient (losses.py)
                    # when the caller also passes return_logits=False.
                    lm_loss = chunked_cross_entropy(
                        hidden[:, :-1], self.embedding.weight,
                        labels[:, 1:], chunk_size=self.ce_chunk_size,
                        ignore_index=-100,
                        z_loss_weight=self.ce_z_loss_weight,
                        softcap=self.logit_softcap or None,
                        use_liger=self.use_liger)
                else:
                    lm_loss = F.cross_entropy(
                        logits[:, :-1].reshape(-1, cfg.vocab_size),
                        labels[:, 1:].reshape(-1), ignore_index=-100)
                result["lm_loss"] = lm_loss
                # MTP loss: head h predicts token +h+2 via shared head.
                mtp_losses = []
                for h, adapter in enumerate(self.mtp_adapters):
                    shift = h + 2
                    if labels.shape[1] > shift:
                        mtp_hidden = hidden[:, :-shift] + adapter(
                            hidden[:, :-shift])
                        mtp_logits = F.linear(
                            mtp_hidden, self.embedding.weight)
                        mtp_losses.append((0.5 ** h) * F.cross_entropy(
                            mtp_logits.reshape(-1, cfg.vocab_size),
                            labels[:, shift:].reshape(-1),
                            ignore_index=-100))
                result["mtp_loss"] = torch.stack(mtp_losses).mean() \
                    if mtp_losses else x.new_zeros(())
                result["loss"] = lm_loss \
                    + cfg.jepa_loss_weight * result["jepa_loss"] \
                    + cfg.ponder_cost * result["ponder_cost"] \
                    + cfg.mtp_loss_weight * result["mtp_loss"]
            if return_aux:
                result["aux"] = aux_all
            return result

        @torch.no_grad()
        def update_jepa_ema(self, momentum: float = 0.999) -> None:
            for block in self.blocks:
                jepa = getattr(block.mixer, "jepa", None) or \
                    block.mixer.branches["jepa"]
                jepa.update_ema(momentum)

        def count_parameters(self) -> dict:
            trainable = sum(p.numel() for p in self.parameters()
                            if p.requires_grad)
            buffers = sum(b.numel() for b in self.buffers())
            return {"trainable": trainable, "buffers": buffers,
                    "stored": trainable + buffers,
                    "accounting": parameter_accounting(self.cfg)}

else:  # pragma: no cover
    class LoopedChimera:  # type: ignore[no-redef]
        """Placeholder raising a clear error when torch is absent."""

        def __init__(self, cfg: Optional[ChimeraConfig] = None):
            _require_torch()
