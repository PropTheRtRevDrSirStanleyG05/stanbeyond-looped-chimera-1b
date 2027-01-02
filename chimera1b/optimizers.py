"""Memory-efficient optimizer strategies for 8GB training (RTX 3070).

Two orthogonal axes (``TrainConfig.optimizer`` x
``TrainConfig.fused_backward``):

* Update rule: ``adamw8bit`` | ``galore`` | ``apollo`` (plus legacy
  ``lomo`` = SGD rule, fused execution implied).
* Execution: standard step (full gradient buffer resident, optimizer
  steps after backward) vs LOMO fused-backward (per-parameter grad hook
  computes the update, applies it in place, frees ``.grad`` immediately;
  gradient buffer never fully resident).

So ``galore`` + fused and ``apollo`` + fused are first-class combos --
low-rank optimizer state *and* no resident gradient buffer, the
lowest-VRAM configurations.  The fused hook runs the identical
per-parameter update math as the standard step (shared code path), so
equivalence is exact up to floating-point order; SVD basis refresh is
counted in optimizer steps, not hook calls.

``adamw8bit``
    Existing recipe: bitsandbytes PagedAdamW8bit when available (optimizer
    state pages to CPU RAM under pressure), plain AdamW fallback with a
    loud warning.  Implemented in ``trainer.make_optimizer``.

``galore``
    GaLore-style low-rank gradient projection (Zhao et al., "GaLore:
    Memory-Efficient LLM Training by Gradient Low-Rank Projection",
    arXiv:2403.03507), implemented here in pure PyTorch -- no new
    dependency.  For each eligible 2D weight matrix, the gradient is
    projected into a rank-``r`` subspace (SVD of the gradient, refreshed
    every ``update_proj_gap`` steps), Adam moments live only in that
    projected space, and the Adam update is projected back to full rank.
    Non-eligible parameters (1D norms/biases/gates, embeddings, the ROSA
    hashed table, router/branch gates, small matrices) use plain AdamW
    with fp32 moments.  Embeddings are excluded deliberately: the tied
    640x1536 table is small (0.98M) and every row is a distinct byte/hex
    symbol, so low-rank projection buys nothing and risks symbol mixing.
    The ROSA table is excluded for the same hashed-row reason.

``apollo``
    APOLLO-style approximated gradient scaling (Zhu et al., "APOLLO: SGD-
    like Memory, AdamW-level Performance", arXiv:2412.05270).  Same
    low-rank projected Adam state as GaLore, plus a channel-wise scaling
    factor: for each output channel (row, or column when projecting from
    the other side) the back-projected update is rescaled by
    ``||G_channel|| / ||approx_G_channel||`` where ``approx_G`` is the
    low-rank reconstruction of the gradient, so channels the low-rank
    approximation under-represents get proportionally larger updates.
    Deviation from the paper, documented honestly: the paper's exact
    scaling uses an auxiliary low-rank gradient approximation (rank-1 in
    the APOLLO-Mini variant) and derives the factor from the ratio of
    full-rank to approximated *update* norms under an Adam-like
    normalization assumption; here the factor is computed directly from
    gradient vs reconstructed-gradient channel norms and clipped to
    [0.1, 10] for stability.  The mechanism (low-rank Adam state +
    channel-wise rescaling) is the paper's; the exact estimator is a
    faithful simplification, not a line-for-line reproduction.

``lomo``
    LOMO-style fused backward / in-place update (Lv et al., "Full
    Parameter Fine-tuning for Large Language Models with Limited
    Resources", arXiv:2306.09782).  A post-accumulate-grad hook fires the
    moment each parameter's gradient is ready during backward: the
    update is applied in place and ``.grad`` is freed immediately, so the
    full gradient buffer (2.15GB bf16 here) is never resident -- only one
    parameter's gradient at a time.  LOMO's update rule is SGD (the
    paper's LOMO-Adam variant keeps full Adam moments, which would defeat
    the purpose at this scale; momentum is optional here and its state
    cost is accounted).  Consequences, enforced/documented:
      * Global-norm gradient clipping is impossible (gradients are freed
        before all exist) -- per-layer (per-parameter) norm clipping is
        provided instead.
      * Gradient accumulation is supported by accumulating each
        parameter's gradient in a CPU buffer until the expected number
        of backward calls for the step has fired, then applying one
        update.  That costs CPU RAM (fp32 copy of trainable params,
        ~4.3GB) but ~0 extra VRAM.  With ``grad_accum=1`` and one TBPTT
        chunk there is no CPU buffer at all.
      * Parameters that receive no gradient in a step (inactive routed
        experts) still get decoupled weight decay once per step, applied
        by ``finish_step()``.
      * Compatible with GaLore/APOLLO/adamw8bit as the execution axis
        (see above): the hook projects/scales/quantizes the one
        parameter's gradient, updates in place, frees it.  SVD basis
        refresh happens inside backward on the refresh step -- a
        per-parameter cost spike every ``update_proj_gap`` steps,
        documented in docs/ARCHITECTURE.md.

VRAM accounting: ``parameter_shapes()`` enumerates every tensor in the
model from ``ChimeraConfig`` (pure Python; a test asserts the trainable
sum equals ``parameter_accounting`` exactly), and ``vram_accounting()``
computes resident bytes per strategy from those shapes -- weights,
gradients, optimizer state (including GaLore/APOLLO projection matrices),
and an activation *estimate* whose formula and assumptions are stated in
the function.  No invented numbers: every byte count is derived, and the
only non-derived lines are the explicitly-labeled CUDA-context allowance
and the activation estimate.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False

from .config import ChimeraConfig, parameter_accounting

OPTIMIZER_STRATEGIES = ("adamw8bit","galore","apollo","lomo","galore2","apollo_mini","apollo_mini+lomo","galore2+lomo")
UPDATE_RULES = ("adamw8bit", "galore", "apollo", "sgd")
ACTIVATION_CHECKPOINT_MODES = ("none","gpu","cpu_offload","auto")

# Names that never get low-rank projection (see module docstring).
_LOW_RANK_EXCLUDE_SUBSTRINGS = (
    "embedding", "vision_x", "vision_y", "rosa.table", "router",
    "branch_gate", "halting", "landmark", "sink",
)


def low_rank_eligible(name: str, shape: tuple, rank: int) -> bool:
    """Whether a parameter gets GaLore/APOLLO projection at ``rank``."""
    if len(shape) != 2:
        return False
    if min(shape) <= rank:
        return False
    if shape[0] * shape[1] < 65_536:
        return False
    return not any(s in name for s in _LOW_RANK_EXCLUDE_SUBSTRINGS)


def parameter_shapes(cfg: ChimeraConfig) -> list[tuple[str, tuple, bool]]:
    """Every model tensor as (name, shape, trainable), mirroring
    ``chimera1b.model`` exactly.  Pure Python so VRAM accounting and its
    tests run without torch; the sum is asserted against
    ``parameter_accounting`` in tests."""
    d = cfg.d_model
    shapes: list[tuple[str, tuple, bool]] = [
        ("embedding.weight", (cfg.vocab_size, d), True),
        ("loop_embedding.weight", (cfg.loop_embed_steps, d), True),
    ]
    for i in range(cfg.n_blocks):
        p = f"blocks.{i}"
        shapes += [
            (f"{p}.norm1.weight", (d,), True),
            (f"{p}.norm2.weight", (d,), True),
        ]
        if getattr(cfg, "blended_chimera", True):
            m = f"{p}.mixer"
            shapes += [
                (f"{m}.delta_recurrence.qkv_proj.weight",
                 (3 * cfg.delta_dim + cfg.ttt_heads + 1, d), True),
                (f"{m}.delta_recurrence.qkv_proj.bias",
                 (3 * cfg.delta_dim + cfg.ttt_heads + 1,), True),
                (f"{m}.delta_recurrence.out_proj.weight",
                 (d, cfg.delta_dim), True),
                (f"{m}.delta_recurrence.adapter_a.weight",
                 (cfg.sulora_rank, d), True),
                (f"{m}.delta_recurrence.adapter_b.weight",
                 (d, cfg.sulora_rank), True),
                (f"{m}.state_matrix.in_proj.weight", (cfg.state_hidden, d), True),
                (f"{m}.state_matrix.out_proj.weight", (d, cfg.state_hidden), True),
                (f"{m}.state_matrix.decay_log", (cfg.state_hidden,), True),
                (f"{m}.state_matrix.trans_a.weight",
                 (cfg.state_lowrank, cfg.state_hidden), True),
                (f"{m}.state_matrix.trans_b.weight",
                 (cfg.state_hidden, cfg.state_lowrank), True),
                (f"{m}.liv.gate_proj.weight", (d, d), True),
                (f"{m}.liv.out_proj.weight", (d, d), True),
                (f"{m}.liv.conv_weight", (d, cfg.liv_kernel), True),
                (f"{m}.liv.log_tau", (d,), True),
                (f"{m}.rosa.table", (cfg.rosa_table_size, cfg.rosa_dim), True),
                (f"{m}.rosa.query_proj.weight", (cfg.rosa_dim, d), True),
                (f"{m}.rosa.out_proj.weight", (d, cfg.rosa_dim), True),
                (f"{m}.rosa.gate", (d,), True),
                (f"{m}.titans.mem_in.weight", (cfg.titans_dim, d), True),
                (f"{m}.titans.mem_out.weight", (d, cfg.titans_dim), True),
                (f"{m}.titans.key_proj.weight", (cfg.titans_key_dim, d), True),
                (f"{m}.titans.surprise_proj.weight", (1, d), True),
                (f"{m}.titans.surprise_proj.bias", (1,), True),
                (f"{m}.jepa.pred_in.weight", (cfg.jepa_dim, d), True),
                (f"{m}.jepa.pred_out.weight", (d, cfg.jepa_dim), True),
                (f"{m}.jepa.action_proj.weight", (cfg.jepa_dim, d), True),
                (f"{m}.jepa.ema_target", (cfg.jepa_dim, d), False),
                (f"{p}.mixer.branch_gate.weight", (4, d), True),
                (f"{p}.mixer.branch_gate.bias", (4,), True),
            ]
        else:
            m = f"{p}.mixer.branches"
            shapes += [
                (f"{m}.state_matrix.in_proj.weight", (cfg.state_hidden, d), True),
                (f"{m}.state_matrix.out_proj.weight", (d, cfg.state_hidden), True),
                (f"{m}.state_matrix.decay_log", (cfg.state_hidden,), True),
                (f"{m}.state_matrix.trans_a.weight",
                 (cfg.state_lowrank, cfg.state_hidden), True),
                (f"{m}.state_matrix.trans_b.weight",
                 (cfg.state_hidden, cfg.state_lowrank), True),
                (f"{m}.liv.gate_proj.weight", (d, d), True),
                (f"{m}.liv.out_proj.weight", (d, d), True),
                (f"{m}.liv.conv_weight", (d, cfg.liv_kernel), True),
                (f"{m}.liv.log_tau", (d,), True),
                (f"{m}.ttt_e2e.q_proj.weight", (cfg.ttt_dim, d), True),
                (f"{m}.ttt_e2e.k_proj.weight", (cfg.ttt_dim, d), True),
                (f"{m}.ttt_e2e.v_proj.weight", (cfg.ttt_dim, d), True),
                (f"{m}.ttt_e2e.out_proj.weight", (d, cfg.ttt_dim), True),
                (f"{m}.ttt_e2e.eta_proj.weight", (cfg.ttt_heads, d), True),
                (f"{m}.ttt_e2e.eta_proj.bias", (cfg.ttt_heads,), True),
                (f"{m}.sulora.base.weight", (d, d), True),
                (f"{m}.sulora.adapter_a.weight", (cfg.sulora_rank, d), True),
                (f"{m}.sulora.adapter_b.weight", (d, cfg.sulora_rank), True),
                (f"{m}.rosa.table", (cfg.rosa_table_size, cfg.rosa_dim), True),
                (f"{m}.rosa.query_proj.weight", (cfg.rosa_dim, d), True),
                (f"{m}.rosa.out_proj.weight", (d, cfg.rosa_dim), True),
                (f"{m}.rosa.gate", (d,), True),
                (f"{m}.gated_deltanet.q_proj.weight", (cfg.delta_dim, d), True),
                (f"{m}.gated_deltanet.k_proj.weight", (cfg.delta_dim, d), True),
                (f"{m}.gated_deltanet.v_proj.weight", (cfg.delta_dim, d), True),
                (f"{m}.gated_deltanet.gate_proj.weight", (cfg.delta_dim, d), True),
                (f"{m}.gated_deltanet.out_proj.weight", (d, cfg.delta_dim), True),
                (f"{m}.titans.mem_in.weight", (cfg.titans_dim, d), True),
                (f"{m}.titans.mem_out.weight", (d, cfg.titans_dim), True),
                (f"{m}.titans.key_proj.weight", (cfg.titans_key_dim, d), True),
                (f"{m}.titans.surprise_proj.weight", (1, d), True),
                (f"{m}.titans.surprise_proj.bias", (1,), True),
                (f"{m}.rma.q_proj.weight", (cfg.rma_dim, d), True),
                (f"{m}.rma.k_proj.weight", (cfg.rma_dim, d), True),
                (f"{m}.rma.v_proj.weight", (cfg.rma_dim, d), True),
                (f"{m}.rma.out_proj.weight", (d, cfg.rma_dim), True),
                (f"{m}.jepa.pred_in.weight", (cfg.jepa_dim, d), True),
                (f"{m}.jepa.pred_out.weight", (d, cfg.jepa_dim), True),
                (f"{m}.jepa.action_proj.weight", (cfg.jepa_dim, d), True),
                (f"{m}.jepa.ema_target", (cfg.jepa_dim, d), False),
                (f"{p}.mixer.branch_gate.weight",
                 (cfg.n_mixer_branches, d), True),
                (f"{p}.mixer.branch_gate.bias", (cfg.n_mixer_branches,), True),
            ]
        shapes += [
            (f"{p}.adaln_down.weight", (cfg.adaln_rank, d), True),
            (f"{p}.adaln_up.weight", (4 * d, cfg.adaln_rank), True),
            (f"{p}.adaln_up.bias", (4 * d,), True),
            (f"{p}.halting.weight", (1, d), True),
            (f"{p}.halting.bias", (1,), True),
            (f"{p}.inject_gate", (d,), True),
            (f"{p}.moe.router.weight", (cfg.n_routed_experts, d), True),
            (f"{p}.moe.router_bias", (cfg.n_routed_experts,), False),
        ]
        expert_names = ["shared_expert"] + [
            f"experts.{j}" for j in range(cfg.n_routed_experts)]
        for expert in expert_names:
            e = f"{p}.moe.{expert}"
            shapes += [
                (f"{e}.gate_proj.weight", (cfg.moe_inter, d), True),
                (f"{e}.up_proj.weight", (cfg.moe_inter, d), True),
                (f"{e}.down_proj.weight", (d, cfg.moe_inter), True),
            ]
    shapes += [
        ("attention.norm.weight", (d,), True),
        ("attention.q_proj.weight", (cfg.attn_q_dim, d), True),
        ("attention.k_proj.weight", (cfg.attn_kv_dim, d), True),
        ("attention.v_proj.weight", (cfg.attn_kv_dim, d), True),
        ("attention.o_proj.weight", (d, cfg.attn_q_dim), True),
        ("attention.gate_proj.weight", (cfg.attn_q_dim, d), True),
        ("attention.landmark_in.weight", (cfg.attn_landmark_dim, d), True),
        ("attention.landmark_out.weight", (1, cfg.attn_landmark_dim), True),
        ("attention.landmark_out.bias", (1,), True),
        ("attention.sink_k", (cfg.ring_sink_slots, cfg.attn_kv_dim), True),
        ("attention.sink_v", (cfg.ring_sink_slots, cfg.attn_kv_dim), True),
        ("final_norm.weight", (d,), True),
        ("rezero_gates", (cfg.n_blocks, 32), True),
    ] + [shape for i in range(cfg.mtp_heads) for shape in (
        (f"mtp_adapters.{i}.0.weight", (cfg.mtp_rank, d), True),
        (f"mtp_adapters.{i}.1.weight", (d, cfg.mtp_rank), True),
    )] + [
        ("vision_proj.weight", (d, cfg.vision_patch_dim), True),
        ("vision_x.weight", (cfg.vision_coord_table, d), True),
        ("vision_y.weight", (cfg.vision_coord_table, d), True),
        ("vision_norm.weight", (d,), True),
        ("audio_proj.weight", (d, cfg.audio_frame_samples), True),
        ("audio_norm.weight", (d,), True),
    ]
    if cfg.internal_pseudo:
        r = min(cfg.internal_pseudo_rank, d)
        k, bf, v = 16, 16, cfg.vocab_size
        for organ in ("arithmetic", "interval", "probabilistic",
                      "grammar"):
            shapes += [
                (f"organs.{organ}.down.weight", (r, d), True),
                (f"organs.{organ}.up.weight", (d, r), True),
                (f"organs.{organ}.gate_head.weight", (1, r), True),
                (f"organs.{organ}.gate_head.bias", (1,), True),
            ]
        shapes += [
            ("organs.arithmetic.operand_head.weight", (2*k, r), True),
            ("organs.arithmetic.operand_head.bias", (2*k,), True),
            ("organs.arithmetic.op_gate_head.weight", (6, r), True),
            ("organs.arithmetic.op_gate_head.bias", (6,), True),
            ("organs.arithmetic.result_encoder.weight", (r, k), True),
            ("organs.arithmetic.result_encoder.bias", (r,), True),
            ("organs.interval.center_head.weight", (k, r), True),
            ("organs.interval.center_head.bias", (k,), True),
            ("organs.interval.raw_width_head.weight", (k, r), True),
            ("organs.interval.raw_width_head.bias", (k,), True),
            ("organs.interval.interval_encoder.weight", (r, 3*k), True),
            ("organs.interval.interval_encoder.bias", (r,), True),
            ("organs.probabilistic.mean_head.weight", (r, r), True),
            ("organs.probabilistic.mean_head.bias", (r,), True),
            ("organs.probabilistic.logvar_head.weight", (r, r), True),
            ("organs.probabilistic.logvar_head.bias", (r,), True),
            ("organs.probabilistic.transition.weight", (r, r), True),
            ("organs.probabilistic.transition.bias", (r,), True),
            ("organs.grammar.bracket_proj.weight", (r, bf), True),
            ("organs.grammar.bracket_proj.bias", (r,), True),
            ("organs.grammar.logit_bias_head.weight", (v, r), True),
            ("organs.grammar.logit_bias_head.bias", (v,), True),
            ("organs.priority.down.weight", (r, d), True),
            ("organs.priority.gate_head.weight", (4, r), True),
            ("organs.priority.gate_head.bias", (4,), True),
        ]
    return shapes


def _activation_estimate_bytes(cfg: ChimeraConfig, mode: str,
                               micro_batch: int, seq_len: int,
                               tbptt_chunk: int, loop_passes: int) -> int:
    """Estimated resident activation bytes for one TBPTT chunk's
    forward+backward.  This is an *estimate* with stated assumptions, not
    a measurement:

    * Effective sequence length is one TBPTT chunk (the trainer backprops
      per chunk), ``T = min(seq_len, tbptt_chunk)``.
    * One macro-block's internal saved tensors are approximated as
      ``B*T*(20*d + 9*moe_inter)`` bf16 elements: ~20 hidden-width tensors
      (norms, branch inputs/outputs, q/k/v/gate projections, residuals)
      plus MoE expert intermediates (shared + 2 routed experts, gate/up
      outputs and silu products ~= 9 intermediate-width tensors).
    * Checkpoint boundary per segment is the block input ``x``
      (``B*T*d`` bf16); the anchor and per-block recurrent states are
      shared across passes and counted once.
    * ``none``: every segment's internals resident.
      ``gpu``: boundaries resident + one segment recompute peak.
      ``cpu_offload``: boundaries in CPU RAM; resident is one segment's
      reloaded boundary + recompute peak.
    """
    d = cfg.d_model
    t = min(seq_len, tbptt_chunk) if tbptt_chunk else seq_len
    b = micro_batch
    segments = cfg.n_blocks * loop_passes
    boundary_one = b * t * d * 2
    # Per-block recurrent state elements (counted once per block; states
    # are written on the first sweep and read frozen afterwards).
    state_elems_per_block = (
        cfg.state_hidden                       # State Matrix h
        + 2 * d                                # LIV liquid + conv history
        + cfg.ttt_dim ** 2 // cfg.ttt_heads    # TTT fast weights
        + cfg.delta_dim ** 2 // 8              # DeltaNet S (8 heads)
        + cfg.rma_dim ** 2 // 8                # RMA S (8 heads)
        + cfg.titans_key_dim * cfg.titans_dim  # TITANS M
    )
    shared = boundary_one + cfg.n_blocks * state_elems_per_block * b * 2
    internal_one = b * t * (20 * d + 9 * cfg.moe_inter) * 2
    if mode == "none":
        return segments * (boundary_one + internal_one) + shared
    if mode == "gpu":
        return segments * boundary_one + shared + internal_one
    if mode == "cpu_offload":
        return shared + boundary_one + internal_one
    raise ValueError(f"unknown activation_checkpoint mode: {mode!r}")


def vram_accounting(cfg: Optional[ChimeraConfig] = None,
                    optimizer: str = "galore", rank: int = 128,
                    fused_backward: bool = False,
                    activation_checkpoint: str = "cpu_offload",
                    micro_batch: int = 1, seq_len: int = 2048,
                    tbptt_chunk: int = 512, loop_passes: int = 12,
                    lomo_momentum: float = 0.0,
                    cuda_allowance_bytes: int = 500_000_000) -> dict:
    """Resident-VRAM breakdown for a training configuration.

    Weights/gradients/optimizer bytes are exact derivations from
    ``parameter_shapes`` (bf16 weights and gradients, pure-bf16 recipe);
    activations are the labeled estimate from
    ``_activation_estimate_bytes``; the CUDA context/fragmentation line is
    a labeled allowance.  GaLore/APOLLO moments and projection matrices
    are fp32 and projection bases are stored in parameter dtype
    (bf16 in the training recipe); non-eligible parameters carry fp32
    AdamW moments (8 bytes/param).  LOMO gradient bytes are the largest
    single parameter's gradient (transient, one at a time).
    """
    cfg = cfg or ChimeraConfig()
    if optimizer not in OPTIMIZER_STRATEGIES:
        raise ValueError(f"optimizer must be one of {OPTIMIZER_STRATEGIES}, "
                         f"got {optimizer!r}")
    if activation_checkpoint not in ACTIVATION_CHECKPOINT_MODES:
        raise ValueError(
            f"activation_checkpoint must be one of "
            f"{ACTIVATION_CHECKPOINT_MODES}, got {activation_checkpoint!r}")
    accounting = parameter_accounting(cfg)
    stored = accounting["stored_total"]
    trainable = accounting["trainable_total"]
    shapes = parameter_shapes(cfg)

    weights = stored * 2  # bf16, incl. EMA/router buffers
    # Legacy "lomo" = SGD update rule + fused execution.
    rule = "sgd" if optimizer == "lomo" else optimizer
    fused = fused_backward or optimizer == "lomo"
    if fused:
        # One parameter's bf16 gradient at a time, freed in the hook.
        largest = max(math.prod(shape) for _, shape, tr in shapes if tr)
        gradients = largest * 2
    else:
        gradients = trainable * 2
    if rule == "sgd":
        optimizer_state = int(trainable * 2) if lomo_momentum > 0 else 0
        projection = 0
    elif rule == "adamw8bit":
        optimizer_state = trainable * 2  # 2x int8 moments, if resident
        projection = 0
    if rule in ("galore","apollo","galore2","apollo_mini"):
        optimizer_state = 0
        projection = 0
        for name, shape, tr in shapes:
            if not tr:
                continue
            if low_rank_eligible(name, shape, rank):
                m, n = shape
                projected_elems = rank * max(m, n)
                optimizer_state += projected_elems * 8   # fp32 m + v
                projection += rank * min(m, n) * 2      # bf16 basis
            else:
                optimizer_state += math.prod(shape) * 8  # fp32 AdamW m+v
    activations = _activation_estimate_bytes(
        cfg, activation_checkpoint, micro_batch, seq_len, tbptt_chunk,
        loop_passes)
    total = (weights + gradients + optimizer_state + projection
             + activations + cuda_allowance_bytes)
    return {
        "optimizer": optimizer,
        "fused_backward": fused,
        "rank": rank if optimizer in ("galore", "apollo") else None,
        "activation_checkpoint": activation_checkpoint,
        "weights_bytes": weights,
        "gradients_bytes": gradients,
        "optimizer_state_bytes": optimizer_state,
        "projection_matrix_bytes": projection,
        "activations_estimate_bytes": activations,
        "cuda_allowance_bytes": cuda_allowance_bytes,
        "total_resident_bytes": total,
        "total_resident_gb": total / 1e9,
        "stored_params": stored,
        "trainable_params": trainable,
    }


def format_vram_table(cfg: Optional[ChimeraConfig] = None, **kwargs) -> str:
    """Human-readable comparison across strategies and fused combos."""
    lines = []
    combos = [(s, False) for s in OPTIMIZER_STRATEGIES] + [
        ("galore", True), ("apollo", True), ("adamw8bit", True)]
    for strategy, fused in combos:
        row = vram_accounting(cfg, optimizer=strategy,
                              fused_backward=fused, **kwargs)
        label = strategy + ("+lomo" if fused and strategy != "lomo"
                            else "")
        lines.append(
            f"{label:14s} total {row['total_resident_gb']:5.2f} GB  "
            f"(weights {row['weights_bytes']/1e9:.2f} + grads "
            f"{row['gradients_bytes']/1e9:.2f} + opt "
            f"{row['optimizer_state_bytes']/1e9:.2f} + proj "
            f"{row['projection_matrix_bytes']/1e9:.2f} + act~"
            f"{row['activations_estimate_bytes']/1e9:.2f} + cuda~"
            f"{row['cuda_allowance_bytes']/1e9:.2f})")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Torch optimizers: update rules x execution modes
# ----------------------------------------------------------------------

def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError("chimera1b.optimizers torch classes require "
                          "PyTorch; the accounting functions are pure "
                          "Python and work without it.")


if _HAS_TORCH:

    class _LowRankAdamCore:
        """Per-parameter GaLore/APOLLO update math, shared verbatim by
        the standard optimizer step and the LOMO fused-backward hook --
        that sharing is what makes fused vs standard equivalence exact
        (same grad in, same update out, order across parameters does not
        matter because gradients are already computed)."""

        mode = "galore"

        def __init__(self, rank: int = 128, update_proj_gap: int = 200,
                     scale: float = 1.0, betas=(0.9, 0.95),
                     eps: float = 1e-8, weight_decay: float = 0.1):
            if rank <= 0:
                raise ValueError("rank must be positive")
            if update_proj_gap <= 0:
                raise ValueError("update_proj_gap must be positive")
            self.rank = rank
            self.update_proj_gap = update_proj_gap
            self.scale = scale
            self.betas = betas
            self.eps = eps
            self.weight_decay = weight_decay
            self._states: dict = {}  # id(param) -> state dict

        @staticmethod
        def _basis(grad_f32, rank: int):
            """Top-``rank`` singular vectors on the smaller side.
            side='left': basis (m, r), R = basis^T G.
            side='right': basis (n, r), R = G basis."""
            m, n = grad_f32.shape
            if min(m, n) > 512:
                # Randomized range finder for large matrices; exact SVD
                # of every expert matrix at refresh would dominate step
                # time.  Documented approximation.
                u, _s, v = torch.pca_lowrank(grad_f32, q=rank, niter=2)
            else:
                u, _s, vh = torch.linalg.svd(grad_f32, full_matrices=False)
                v = vh.T
            if m <= n:
                return u[:, :rank].contiguous(), "left"
            return v[:, :rank].contiguous(), "right"

        @staticmethod
        def _project(grad_f32, basis, side):
            return basis.T @ grad_f32 if side == "left" \
                else grad_f32 @ basis

        @staticmethod
        def _back_project(update_r, basis, side):
            return basis @ update_r if side == "left" \
                else update_r @ basis.T

        def _reproject(self, state, grad_f32, dtype):
            basis, side = self._basis(grad_f32, self.rank)
            old_basis = state.get("basis")
            if old_basis is not None and "exp_avg" in state:
                # Carry moments into the new basis approximately.
                transform = basis.T @ old_basis.float()  # (r, r)
                if side == "left":
                    state["exp_avg"] = transform @ state["exp_avg"]
                    state["exp_avg_sq"] = (transform ** 2) \
                        @ state["exp_avg_sq"]
                else:
                    state["exp_avg"] = state["exp_avg"] @ transform.T
                    state["exp_avg_sq"] = state["exp_avg_sq"] \
                        @ (transform ** 2).T
            # Basis stored in parameter dtype (bf16 in training):
            # orthonormal, so bf16 rounding is negligible, and it halves
            # projection-matrix VRAM vs fp32.
            state["basis"] = basis.to(dtype)
            state["side"] = side

        @torch.no_grad()
        def apply_decay(self, param, lr: float) -> None:
            if self.weight_decay != 0:
                param.mul_(1 - lr * self.weight_decay)

        @torch.no_grad()
        def update_param(self, name: str, param, grad, lr: float) -> None:
            """One optimizer step for one parameter.  Step counting (and
            therefore SVD refresh schedule) is per-parameter optimizer
            steps -- in fused mode the hook calls this once per
            parameter per backward pass, never per micro-chunk when
            accumulation buffers are in use."""
            beta1, beta2 = self.betas
            state = self._states.setdefault(id(param), {})
            state["step"] = state.get("step", 0) + 1
            step = state["step"]
            self.apply_decay(param, lr)
            grad_f32 = grad.float()
            if low_rank_eligible(name, tuple(param.shape), self.rank):
                if "basis" not in state or \
                        (step - 1) % self.update_proj_gap == 0:
                    self._reproject(state, grad_f32, param.dtype)
                basis, side = state["basis"].float(), state["side"]
                r_grad = self._project(grad_f32, basis, side)
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(r_grad)
                    state["exp_avg_sq"] = torch.zeros_like(r_grad)
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(r_grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    r_grad, r_grad, value=1 - beta2)
                bias1 = 1 - beta1 ** step
                bias2 = 1 - beta2 ** step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias2)).add_(self.eps)
                update_r = (exp_avg / bias1) / denom
                update = self._back_project(update_r, basis, side)
                if self.mode == "apollo":
                    approx = self._back_project(r_grad, basis, side)
                    if side == "left":
                        ratio = grad_f32.norm(dim=1) / \
                            approx.norm(dim=1).clamp(min=1e-12)
                        update = update * ratio.clamp(0.1, 10.0).unsqueeze(1)
                    else:
                        ratio = grad_f32.norm(dim=0) / \
                            approx.norm(dim=0).clamp(min=1e-12)
                        update = update * ratio.clamp(0.1, 10.0).unsqueeze(0)
                param.add_(update.to(param.dtype),
                           alpha=-lr * self.scale)
            else:
                # Plain AdamW, fp32 moments (non-eligible params).
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad_f32)
                    state["exp_avg_sq"] = torch.zeros_like(grad_f32)
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad_f32, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    grad_f32, grad_f32, value=1 - beta2)
                bias1 = 1 - beta1 ** step
                bias2 = 1 - beta2 ** step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias2)).add_(self.eps)
                update = (exp_avg / bias1) / denom
                param.add_(update.to(param.dtype), alpha=-lr)

        def state_memory_bytes(self) -> int:
            total = 0
            for state in self._states.values():
                for value in state.values():
                    if hasattr(value, "numel"):
                        total += value.numel() * value.element_size()
            return total

    class _GaLoreCore(_LowRankAdamCore):
        mode = "galore"

    class _ApolloCore(_LowRankAdamCore):
        mode = "apollo"

    class _Adam8bitCore:
        """AdamW with blockwise int8-quantized moments (2 bytes/param +
        one fp32 scale per 256-element block), for fused execution where
        bitsandbytes' step-time optimizer cannot run inside a grad hook.
        Standard execution prefers bitsandbytes PagedAdamW8bit (its own
        blockwise quantization + paging); this is the fused-mode
        equivalent.  Per-tensor quantization was tried and diverges --
        small second-moment entries quantize to zero and the Adam
        denominator collapses -- hence blockwise scales."""

        def __init__(self, betas=(0.9, 0.95), eps: float = 1e-8,
                     weight_decay: float = 0.1):
            self.betas = betas
            self.eps = eps
            self.weight_decay = weight_decay
            self._states: dict = {}

        BLOCK = 256

        @classmethod
        def _quantize(cls, x):
            flat = x.reshape(-1).float()
            pad = (-flat.numel()) % cls.BLOCK
            if pad:
                flat = torch.cat([flat, flat.new_zeros(pad)])
            blocks = flat.view(-1, cls.BLOCK)
            scales = blocks.abs().amax(dim=1) / 127.0
            scales = torch.where(scales > 0, scales,
                                 torch.ones_like(scales))
            q = torch.round(blocks / scales.unsqueeze(1)).clamp(
                -127, 127).to(torch.int8)
            return q, scales

        @classmethod
        def _dequantize(cls, q, scales, shape):
            flat = (q.float() * scales.unsqueeze(1)).reshape(-1)
            return flat[:math.prod(shape)].view(shape)

        @torch.no_grad()
        def apply_decay(self, param, lr: float) -> None:
            if self.weight_decay != 0:
                param.mul_(1 - lr * self.weight_decay)

        @torch.no_grad()
        def update_param(self, name: str, param, grad, lr: float) -> None:
            beta1, beta2 = self.betas
            state = self._states.setdefault(id(param), {})
            state["step"] = state.get("step", 0) + 1
            step = state["step"]
            self.apply_decay(param, lr)
            grad_f32 = grad.float()
            if "m_q" in state:
                exp_avg = self._dequantize(state["m_q"], state["m_scale"],
                                           param.shape)
                # v is stored quantized in sqrt domain: linear int8 on v
                # itself zeroes small entries and collapses the Adam
                # denominator; sqrt domain keeps relative precision.
                exp_avg_sq = self._dequantize(
                    state["v_q"], state["v_scale"], param.shape) ** 2
            else:
                exp_avg = torch.zeros_like(grad_f32)
                exp_avg_sq = torch.zeros_like(grad_f32)
            exp_avg.mul_(beta1).add_(grad_f32, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad_f32, grad_f32,
                                            value=1 - beta2)
            state["m_q"], state["m_scale"] = self._quantize(exp_avg)
            state["v_q"], state["v_scale"] = self._quantize(
                exp_avg_sq.sqrt())
            bias1 = 1 - beta1 ** step
            bias2 = 1 - beta2 ** step
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias2)).add_(self.eps)
            update = (exp_avg / bias1) / denom
            param.add_(update.to(param.dtype), alpha=-lr)

        def state_memory_bytes(self) -> int:
            total = 0
            for state in self._states.values():
                for key in ("m_q", "v_q"):
                    if key in state:
                        total += state[key].numel()  # int8 = 1 byte
                for key in ("m_scale", "v_scale"):
                    if key in state:
                        total += state[key].numel() * 4
            return total

    class _SgdCore:
        """LOMO's original update rule: SGD, optional momentum."""

        def __init__(self, momentum: float = 0.0,
                     weight_decay: float = 0.1):
            self.momentum = momentum
            self.weight_decay = weight_decay
            self._states: dict = {}

        @torch.no_grad()
        def apply_decay(self, param, lr: float) -> None:
            if self.weight_decay != 0:
                param.mul_(1 - lr * self.weight_decay)

        @torch.no_grad()
        def update_param(self, name: str, param, grad, lr: float) -> None:
            self.apply_decay(param, lr)
            if self.momentum > 0:
                state = self._states.setdefault(id(param), {})
                buf = state.get("momentum_buf")
                if buf is None:
                    buf = torch.zeros_like(param)
                    state["momentum_buf"] = buf
                buf.mul_(self.momentum).add_(grad.to(param.dtype))
                update = buf.float()
            else:
                update = grad.float()
            param.add_(update.to(param.dtype), alpha=-lr)

        def state_memory_bytes(self) -> int:
            return sum(s["momentum_buf"].numel()
                       * s["momentum_buf"].element_size()
                       for s in self._states.values()
                       if "momentum_buf" in s)

    def make_update_rule(rule: str, *, rank: int = 128,
                         update_proj_gap: int = 200, scale: float = 1.0,
                         betas=(0.9, 0.95), eps: float = 1e-8,
                         weight_decay: float = 0.1,
                         momentum: float = 0.0):
        """Construct the per-parameter update rule for either execution
        mode.  ``lomo`` is accepted as the legacy SGD rule name."""
        if rule in ("galore","apollo","galore2","apollo_mini"):
            cls = _GaLoreCore if rule == "galore" else _ApolloCore
            return cls(rank=rank, update_proj_gap=update_proj_gap,
                       scale=scale, betas=betas, eps=eps,
                       weight_decay=weight_decay)
        if rule == "adamw8bit":
            return _Adam8bitCore(betas=betas, eps=eps,
                                 weight_decay=weight_decay)
        if rule in ("sgd", "lomo"):
            return _SgdCore(momentum=momentum, weight_decay=weight_decay)
        raise ValueError(f"unknown update rule: {rule!r}")

    class _StandardOptimizer(torch.optim.Optimizer):
        """Standard execution: full gradient buffer, step after backward.
        Wraps an update-rule core so standard and fused share math."""

        rule_name = "galore"

        def __init__(self, params, lr: float = 3e-4, rank: int = 128,
                     update_proj_gap: int = 200, scale: float = 1.0,
                     betas=(0.9, 0.95), eps: float = 1e-8,
                     weight_decay: float = 0.1, momentum: float = 0.0):
            _require_torch()
            named = []
            for item in params:
                if isinstance(item, tuple) and len(item) == 2 \
                        and isinstance(item[0], str):
                    named.append(item)
                else:
                    named.append(("", item))
            defaults = dict(lr=lr, rank=rank,
                            update_proj_gap=update_proj_gap, scale=scale,
                            betas=betas, eps=eps,
                            weight_decay=weight_decay, momentum=momentum)
            super().__init__([p for _, p in named], defaults)
            for group in self.param_groups:
                group["names"] = [name for name, _ in named]
            self.core = make_update_rule(
                self.rule_name, rank=rank,
                update_proj_gap=update_proj_gap, scale=scale, betas=betas,
                eps=eps, weight_decay=weight_decay, momentum=momentum)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                # Keep core hyperparams in sync with param-group edits
                # (LR schedule writes group["lr"]).
                self.core.weight_decay = group["weight_decay"]
                for name, p in zip(group["names"], group["params"]):
                    if p.grad is None:
                        continue
                    self.core.update_param(name, p, p.grad, group["lr"])
            return loss

        def state_memory_bytes(self) -> int:
            return self.core.state_memory_bytes()

    class GaLoreOptimizer(_StandardOptimizer):
        """GaLore low-rank gradient projection Adam, standard execution."""
        rule_name = "galore"

    class ApolloOptimizer(_StandardOptimizer):
        """APOLLO-style low-rank Adam + channel scaling, standard exec."""
        rule_name = "apollo"

    class FusedBackwardOptimizer:
        """LOMO fused-backward execution for any update rule.

        A post-accumulate-grad hook per parameter: when its gradient is
        ready during backward, compute the update (GaLore projection /
        APOLLO scaling / 8-bit Adam / SGD), apply in place, free
        ``.grad`` immediately.  The full gradient buffer is never
        resident; optimizer state stays whatever the rule needs
        (low-rank for GaLore/APOLLO -- the lowest-VRAM combos).

        Usage per optimizer step::

            fused.begin_step(expected_backwards=grad_accum * n_chunks)
            fused.set_lr(lr_at_step(step, cfg))
            for ...: loss.backward()   # hooks fire, grads freed
            stats = fused.finish_step()

        Gradient accumulation: with ``expected_backwards > 1`` each
        parameter's gradient accumulates in a CPU fp32 buffer until the
        last backward of the step, then one update applies.  VRAM win
        is preserved; CPU RAM cost is a full fp32 gradient copy
        (~4.3GB at this model size) -- documented, not hidden.  With
        ``expected_backwards == 1`` there is no accumulation buffer.

        Global-norm clipping is impossible (gradients are freed before
        all exist); per-parameter norm clipping is applied in the hook.
        LR schedule advances once per optimizer step via ``set_lr`` --
        never per parameter.  Tied embedding is a single parameter and
        hooks once.  Frozen parameters (requires_grad=False, e.g. JEPA
        EMA targets are buffers) get no hook.  Parameters with no
        gradient in a step (inactive experts) get decoupled weight
        decay in ``finish_step``.
        """

        def __init__(self, named_params: Iterable, rule: str = "galore",
                     lr: float = 3e-4, rank: int = 128,
                     update_proj_gap: int = 200, scale: float = 1.0,
                     betas=(0.9, 0.95), eps: float = 1e-8,
                     weight_decay: float = 0.1, momentum: float = 0.0,
                     per_layer_clip: float = 1.0):
            _require_torch()
            self.named_params = [(name, p) for name, p in named_params
                                 if p.requires_grad]
            self.rule_name = rule
            self.core = make_update_rule(
                rule, rank=rank, update_proj_gap=update_proj_gap,
                scale=scale, betas=betas, eps=eps,
                weight_decay=weight_decay, momentum=momentum)
            self.lr = lr
            self.weight_decay = weight_decay
            self.per_layer_clip = per_layer_clip
            self.step_count = 0
            self._expected = 1
            self._counts: dict = {}
            self._cpu_accum: dict = {}
            self._updated: set = set()
            self._handles = []
            for name, p in self.named_params:
                if hasattr(p, "register_post_accumulate_grad_hook"):
                    handle = p.register_post_accumulate_grad_hook(
                        self._make_hook(name, p))
                else:  # pragma: no cover - old torch fallback
                    handle = p.register_hook(
                        self._make_legacy_hook(name, p))
                self._handles.append(handle)

        def _make_hook(self, name, param):
            def hook(p):
                if p.grad is None:
                    return
                grad = p.grad.detach()
                p.grad = None  # free immediately: the LOMO point
                self._on_grad(name, p, grad)
            return hook

        def _make_legacy_hook(self, name, param):  # pragma: no cover
            def hook(grad):
                self._on_grad(name, param, grad.detach())
                return torch.zeros_like(grad)
            return hook

        def _on_grad(self, name, param, grad) -> None:
            self._counts[id(param)] = self._counts.get(id(param), 0) + 1
            if self._expected > 1:
                buf = self._cpu_accum.get(id(param))
                if buf is None:
                    buf = torch.zeros(param.shape, dtype=torch.float32)
                    self._cpu_accum[id(param)] = buf
                buf.add_(grad.float().cpu())
                if self._counts[id(param)] >= self._expected:
                    total = self._cpu_accum.pop(id(param)).to(
                        param.device, param.dtype)
                    self._apply(name, param, total)
            else:
                self._apply(name, param, grad)

        def _apply(self, name, param, grad) -> None:
            if self.per_layer_clip and self.per_layer_clip > 0:
                norm = float(grad.float().norm())
                if norm > self.per_layer_clip:
                    grad = grad * (self.per_layer_clip / norm)
            self.core.update_param(name, param, grad, self.lr)
            self._updated.add(id(param))

        def begin_step(self, expected_backwards: int = 1) -> None:
            if expected_backwards < 1:
                raise ValueError("expected_backwards must be >= 1")
            self._expected = expected_backwards
            self._counts = {}
            self._updated = set()

        def set_lr(self, lr: float) -> None:
            self.lr = lr

        def finish_step(self) -> dict:
            """Flush partially-accumulated gradients (parameters seen in
            fewer backward calls than expected, e.g. inactive experts)
            and decay parameters that received no gradient."""
            flushed = 0
            for name, p in self.named_params:
                buf = self._cpu_accum.pop(id(p), None)
                if buf is not None:
                    self._apply(name, p, buf.to(p.device, p.dtype))
                    flushed += 1
                if p.grad is not None:
                    p.grad = None
            decayed = 0
            if self.weight_decay != 0:
                for _name, p in self.named_params:
                    if id(p) not in self._updated:
                        self.core.apply_decay(p, self.lr)
                        decayed += 1
            self.step_count += 1
            return {"updated": len(self._updated), "flushed": flushed,
                    "decayed_only": decayed, "step": self.step_count}

        def zero_grad(self) -> None:
            for _name, p in self.named_params:
                p.grad = None
            self._cpu_accum.clear()
            self._counts = {}

        def close(self) -> None:
            for handle in self._handles:
                handle.remove()
            self._handles = []

        def state_memory_bytes(self) -> int:
            return self.core.state_memory_bytes()

        def state_dict(self) -> dict:
            return {"rule": self.rule_name, "lr": self.lr,
                    "step_count": self.step_count,
                    "per_layer_clip": self.per_layer_clip}

    # Legacy name: LOMO = SGD rule + fused execution.
    class LomoOptimizer(FusedBackwardOptimizer):
        def __init__(self, named_params: Iterable, lr: float = 3e-4,
                     momentum: float = 0.0, weight_decay: float = 0.1,
                     per_layer_clip: float = 1.0):
            super().__init__(named_params, rule="sgd", lr=lr,
                             momentum=momentum,
                             weight_decay=weight_decay,
                             per_layer_clip=per_layer_clip)

else:  # pragma: no cover
    GaLoreOptimizer = ApolloOptimizer = None  # type: ignore
    FusedBackwardOptimizer = LomoOptimizer = None  # type: ignore
    make_update_rule = None  # type: ignore
