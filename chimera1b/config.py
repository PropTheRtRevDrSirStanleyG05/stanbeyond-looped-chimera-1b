"""Configuration and exact parameter accounting for STANBEYOND Looped Chimera 1B.

This module is pure Python (no torch) so the parameter budget can be audited
anywhere, including CI jobs without a GPU stack.

Reconciliation note
-------------------
The originating design thread quoted sub-totals (Chimera ~180M, MoE ~720M,
embeddings ~100M, one ~10M attention layer) that are arithmetically
inconsistent with six unique macro-blocks at d_model=1536 and a byte-level
vocabulary:

* A byte/hex vocabulary is tiny (640 ids here), so tied embeddings are
  ~1.0M parameters, not ~100M.  A 100M embedding table at d=1536 would need
  a ~65k vocabulary, which contradicts the byte-level design.
* The single sparse-attention layer at GQA 8Q/2KV, head_dim=64 has
  projections totalling ~3.0M parameters, not ~10M; reaching 10M would
  require padding it with parameters the mechanism does not need.
* With nine SwiGLU experts per block (1 shared + 8 routed, top-2), the MoE
  total and the mixer total trade off against the *active* budget: every
  parameter added to an expert adds 54x to the stored total but only 18x to
  the active-per-sweep count (6 blocks x 3 active experts), while mixer
  parameters count 6x in both.  Hitting ~1.0B stored *and* ~510M active
  therefore forces a comparatively large mixer (~43.8M/block, ~263M total)
  and a moderate expert size (intermediate 3200, ~14.7M/expert, ~796M of
  MoE across all blocks).  The thread's 180M/720M split would land near
  430M active, below the stated ~510M target.

Stanley then ruled the model "can be slightly over 1B, just needs to be
definitively under 2B", so the headroom was spent where it helps most --
routed-expert capacity (moe_inter 2912 -> 3200) -- landing the *computed*
totals at ~1.086B stored / ~468M active per text sweep: slightly over 1B,
definitively under 2B, and still trainable on an 8GB RTX 3070 with bf16
weights/gradients + (paged) 8-bit AdamW + gradient checkpointing (VRAM
arithmetic in docs/ARCHITECTURE.md).  ``parameter_accounting()``
derives every number from these fields; tests assert the bounds and, when
torch is present, that a constructed model matches the accounting exactly
for the tiny test fixture.

Definitions
-----------
stored_total
    Every parameter/buffer element that must be stored in a checkpoint,
    including the JEPA EMA target projections (non-trainable buffers) and
    the auxiliary-loss-free router biases (non-gradient buffers).
trainable_total
    stored_total minus EMA targets and router biases.
active_per_text_sweep
    Parameters participating in one full sweep of the six unique blocks for
    a text token at inference: stored_total minus the six inactive routed
    experts per block (top-2 of 8), minus the vision/audio input
    projections (inactive for text), minus the JEPA EMA targets (training
    only).  This is the standard MoE "active parameters" convention.  Note
    it is per *sweep* (one pass through all six blocks); an 8-pass easy
    answer therefore executes ~8x this many parameter-uses, reusing the
    same stored weights -- that reuse is the entire point of looping.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json


@dataclass(frozen=True)
class ChimeraConfig:
    """Full 1B configuration.  This IS the model; there is no smaller
    'dry-run' size.  ``tiny_test_fixture()`` exists only so unit tests can
    run a forward/backward pass on CPU in seconds."""

    # Core geometry
    d_model: int = 1536
    n_blocks: int = 6               # unique recurrent macro-blocks
    vocab_size: int = 640           # 256 bytes + 256 hex pairs + 128 specials
    loop_min: int = 8               # easy-input passes
    loop_max: int = 32              # hard-input ceiling (24-32 typical)
    loop_embed_steps: int = 32      # loop-step embedding rows (1..32)

    # Chimera mixer branch dimensions (per block)
    state_hidden: int = 1792        # State Matrix hidden width
    state_lowrank: int = 64         # State Matrix transition low-rank factor
    liv_kernel: int = 4             # LIV depthwise short-conv kernel
    ttt_dim: int = 1024             # TTT-E2E q/k/v width
    ttt_heads: int = 8              # per-head fast-weight learning rates
    sulora_rank: int = 128          # SuLoRA adapter rank
    rosa_table_size: int = 8192     # ROSA hashed n-gram table rows
    rosa_dim: int = 128             # ROSA table / query width
    delta_dim: int = 1024           # Gated DeltaNet q/k/v/gate width
    titans_dim: int = 1024          # TITANS memory-MLP hidden width
    titans_key_dim: int = 256       # TITANS key projection width
    rma_dim: int = 1024             # RMA q/k/v width
    jepa_dim: int = 1024            # JEPA predictor hidden / EMA target width
    adaln_rank: int = 256           # low-rank AdaLN conditioning bottleneck
    n_mixer_branches: int = 9       # the nine Chimera components

    # Sparse MoE channel mixing (per block)
    moe_inter: int = 3598           # SwiGLU intermediate size per expert
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    moe_top_k: int = 2

    # Singular sparse-attention layer (once per token, outside the loop)
    attn_q_heads: int = 8
    attn_kv_heads: int = 2
    attn_head_dim: int = 64
    attn_landmark_dim: int = 128    # TITANS-surprise landmark scorer hidden
    ring_slots: int = 512           # fixed resident KV ring buffer
    ring_sink_slots: int = 4
    ring_sliding_slots: int = 252  # 4+252+256=512 (thread said 4+256+256, which sums to 516)
    ring_landmark_slots: int = 256

    # Encoder-free multimodality
    vision_patch: int = 48          # 48x48x3 RGB patch -> one token
    vision_coord_table: int = 64    # factorized X / Y coordinate rows each
    audio_frame_samples: int = 640  # 40 ms at 16 kHz

    # Latent scratchpad
    latent_steps: int = 4

    # Chunkwise parallel kernels (compute only -- no parameters; see
    # chimera1b/kernels.py).  Default on for training/prefill; sequential
    # scans remain for single-token step() and equivalence testing.
    use_chunkwise: bool = True
    chunk_size: int = 64

    # Training / loss weights (defaults; trainer may override)
    ponder_cost: float = 1e-3       # ACT ponder-cost coefficient
    jepa_loss_weight: float = 0.1
    router_balance_weight: float = 0.0  # aux-loss-free: bias rule, no loss

    # Fused chunked cross-entropy (compute only -- no parameters; see
    # chimera1b/losses.py).  Chunked CE is the default LM loss path;
    # z-loss / logit softcapping default off.  use_liger is opt-in and
    # falls back cleanly when liger_kernel/CUDA are unavailable.
    use_chunked_ce: bool = True
    ce_chunk_size: int = 1024
    ce_z_loss_weight: float = 0.0
    logit_softcap: float = 0.0      # 0 = off
    use_liger: bool = False

    # Internal Pseudo-AI organs (physical in-graph parts, v0.3.0):
    # arithmetic/interval/probabilistic/grammar organs act on hidden
    # state every sweep; uncertainty biases ACT halting.
    internal_pseudo: bool = True
    internal_pseudo_rank: int = 128
    # CentralExecutive disk exact recall + BM25 KV-ring injection,
    # code-safe translator, live plasticity (FF-SuLoRA + 3-factor
    # Hebbian). Runtime features; no stored parameters.
    central_executive: bool = True
    bm25_ring_injection: bool = True
    generation_mode: str = "autoregressive"  # |block_diffusion|ar_diffusion_repair
    live_consolidation: bool = False  # fast->slow bridge toggle
    mtp_heads: int = 3               # multi-token prediction heads
    mtp_rank: int = 128
    mtp_loss_weight: float = 0.1
    branch_dropout_warmup: float = 0.25  # aux anneal-in fraction
    grammar_constrained_decoding: bool = True
    media_diffusion: bool = True     # lazy callable, separate weights
    blended_chimera: bool = True  # 9 branches -> 3 pathways + JEPA
    lossslice: bool = True        # auto-gated by supervision density
    lossslice_replay: int = 128   # bounded replay window B
    translator_mode: str = "off"   # off|passthrough|offline|web
    live_plasticity: bool = False  # opt-in toggle, base frozen

    def __post_init__(self) -> None:
        assert self.ring_sink_slots + self.ring_sliding_slots \
            + self.ring_landmark_slots == self.ring_slots, \
            "ring buffer partitions must sum to ring_slots"
        assert self.moe_top_k <= self.n_routed_experts
        assert self.loop_min <= self.loop_max <= self.loop_embed_steps
        assert self.attn_q_heads % self.attn_kv_heads == 0, "GQA grouping"
        assert self.chunk_size > 0, "chunk_size must be positive"
        assert self.ce_chunk_size > 0, "ce_chunk_size must be positive"
        assert self.generation_mode in (
            "autoregressive", "block_diffusion", "ar_diffusion_repair"), \
            f"bad generation_mode {self.generation_mode!r}"
        assert self.d_model % 64 == 0 and self.n_blocks > 0
        assert 0 < self.moe_top_k <= self.n_routed_experts

    # -- derived sizes -----------------------------------------------------
    @property
    def attn_q_dim(self) -> int:
        return self.attn_q_heads * self.attn_head_dim

    @property
    def attn_kv_dim(self) -> int:
        return self.attn_kv_heads * self.attn_head_dim

    @property
    def vision_patch_dim(self) -> int:
        return self.vision_patch * self.vision_patch * 3

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict) -> "ChimeraConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def tiny_test_fixture() -> ChimeraConfig:
    """Unit-test fixture ONLY.

    Same structure, miniature dimensions, so tests can exercise the real
    model code on CPU.  This is not a model size, not a training stage, and
    must never be presented as either (binding design decision: no micro
    dry-run model -- the full 1B config is the model).
    """
    return ChimeraConfig(
        d_model=64, n_blocks=2, vocab_size=640, loop_min=2, loop_max=4,
        loop_embed_steps=4, state_hidden=80, state_lowrank=8, liv_kernel=4,
        ttt_dim=48, ttt_heads=4, sulora_rank=8, rosa_table_size=256,
        rosa_dim=16, delta_dim=48, titans_dim=48, titans_key_dim=16,
        rma_dim=48, jepa_dim=48, adaln_rank=16, moe_inter=96,
        attn_q_heads=4, attn_kv_heads=2, attn_head_dim=16,
        attn_landmark_dim=16, ring_slots=32, ring_sink_slots=2,
        ring_sliding_slots=16, ring_landmark_slots=14,
        vision_patch=4, vision_coord_table=8, audio_frame_samples=40,
    )


def parameter_accounting(cfg: ChimeraConfig) -> dict:
    """Exact parameter counts derived from ``cfg``.

    Every entry corresponds to a named tensor (or buffer) in
    ``chimera1b.model``; keep the two in sync -- the torch smoke test
    asserts equality on the tiny fixture.
    """
    d = cfg.d_model

    # --- per-block Chimera mixer branches (nine components) ---
    mixer = {
        # State Matrix: in/out projections, per-channel decay, low-rank
        # state transition factors A (hidden->r) and B (r->hidden).
        "state_matrix": d * cfg.state_hidden + cfg.state_hidden * d
        + cfg.state_hidden + 2 * cfg.state_hidden * cfg.state_lowrank,
        # LIV: input gate projection, output projection, depthwise short
        # convolution, per-channel liquid time constants (log-tau).
        "liv": 2 * d * d + d * cfg.liv_kernel + d,
        # TTT-E2E: q/k/v projections, output projection, per-head
        # learning-rate projection (+bias).  The fast weights themselves
        # are recurrent state, not stored parameters.
        "ttt_e2e": 4 * d * cfg.ttt_dim + d * cfg.ttt_heads + cfg.ttt_heads,
        # SuLoRA: shared base projection + low-rank adapter A/B.
        "sulora": d * d + 2 * d * cfg.sulora_rank,
        # ROSA: hashed n-gram table, query projection, output projection,
        # per-channel match gate.
        "rosa": cfg.rosa_table_size * cfg.rosa_dim + d * cfg.rosa_dim
        + cfg.rosa_dim * d + d,
        # Gated DeltaNet: q/k/v/gate projections + output projection.
        "gated_deltanet": 5 * d * cfg.delta_dim,
        # TITANS: memory MLP (in/out), key projection, surprise gate (+bias).
        "titans": 2 * d * cfg.titans_dim + d * cfg.titans_key_dim + d + 1,
        # RMA: q/k/v projections + output projection.
        "rma": 4 * d * cfg.rma_dim,
        # JEPA predictor MLP (in/out).  EMA target counted separately below.
        "jepa_predictor": 3 * d * cfg.jepa_dim,  # +action transition head
        # Learned branch mixing gate over the nine branches (+bias).
        "branch_gate": d * cfg.n_mixer_branches + cfg.n_mixer_branches,
        # Low-rank AdaLN: loop embedding -> bottleneck -> shift/scale for
        # both pre-norms (+bias on the up projection).
        "adaln": d * cfg.adaln_rank + cfg.adaln_rank * 4 * d + 4 * d,
        # Two pre-norm RMSNorm weights.
        "norms": 2 * d,
        # ACT halting gate (+bias) and per-channel input-injection gate.
        "halting_gate": d + 1,
        "input_injection_gate": d,
    }
    if cfg.blended_chimera:
        # Unified pathways: (1) Delta-Recurrence shared QKV/decay/
        # surprise projection + out + SuLoRA adapter (GatedDeltaNet+
        # TTT-E2E+RMA+SuLoRA singular), (2) LIV->StateMatrix series,
        # (3) ROSA+TITANS memory bus, JEPA separate. Gate over 4.
        mixer = {
            "unified_delta_recurrence":
                d * (3 * cfg.delta_dim + cfg.ttt_heads + 1)
                + (3 * cfg.delta_dim + cfg.ttt_heads + 1) + d * cfg.delta_dim
                + 2 * d * cfg.sulora_rank,
            "liv_state_series": mixer["liv"] + mixer["state_matrix"],
            "rosa_titans_bus": mixer["rosa"] + mixer["titans"],
            "jepa_predictor": mixer["jepa_predictor"],
            "branch_gate": d * 4 + 4,
            "adaln": mixer["adaln"], "norms": mixer["norms"],
            "halting_gate": mixer["halting_gate"],
            "input_injection_gate": mixer["input_injection_gate"],
        }
    mixer_per_block = sum(mixer.values())

    # --- per-block MoE ---
    expert = 3 * d * cfg.moe_inter  # SwiGLU gate/up/down, no biases
    n_experts = cfg.n_shared_experts + cfg.n_routed_experts
    moe_per_block = n_experts * expert
    router_per_block = d * cfg.n_routed_experts + cfg.n_routed_experts
    #   router weight (trainable) + balancing bias (non-gradient buffer)

    per_block = mixer_per_block + moe_per_block + router_per_block

    # --- global tensors ---
    embedding = cfg.vocab_size * d          # tied input embedding / LM head
    loop_embedding = cfg.loop_embed_steps * d
    final_norm = d
    # Singular NoPE sparse-attention layer: q/k/v/o projections, output
    # gate projection, landmark scorer (in/out+bias), learned sink K/V
    # rows, pre-norm weight.
    attention = (
        d * cfg.attn_q_dim + d * cfg.attn_kv_dim + d * cfg.attn_kv_dim
        + cfg.attn_q_dim * d + d * cfg.attn_q_dim
        + d * cfg.attn_landmark_dim + cfg.attn_landmark_dim + 1
        + cfg.ring_sink_slots * 2 * cfg.attn_kv_dim + d
    )
    vision = cfg.vision_patch_dim * d + 2 * cfg.vision_coord_table * d + d
    audio = cfg.audio_frame_samples * d + d
    # JEPA EMA target projections: stored buffers, not trainable.
    jepa_ema_targets = cfg.n_blocks * d * cfg.jepa_dim
    router_biases = cfg.n_blocks * cfg.n_routed_experts

    # Internal Pseudo-AI organs: one shared organ stack applied every
    # sweep (stored once, active every sweep).
    if cfg.internal_pseudo:
        from .internal_pseudo import internal_pseudo_param_count
        internal_pseudo = internal_pseudo_param_count(
            d, rank=min(cfg.internal_pseudo_rank, d),
            vocab_size=cfg.vocab_size)
    else:
        internal_pseudo = 0
    mtp = cfg.mtp_heads * 2 * d * cfg.mtp_rank
    rezero = cfg.n_blocks * 32
    stored_total = (
        embedding + loop_embedding + final_norm + attention + vision + audio
        + jepa_ema_targets + cfg.n_blocks * per_block + internal_pseudo + mtp + rezero
    )
    trainable_total = stored_total - jepa_ema_targets - router_biases

    inactive_experts = cfg.n_blocks * (cfg.n_routed_experts - cfg.moe_top_k) \
        * expert
    active_per_text_sweep = (
        stored_total - inactive_experts - vision - audio - jepa_ema_targets - mtp
    )

    return {
        "mixer_branches_per_block": mixer,
        "mixer_per_block": mixer_per_block,
        "expert_params": expert,
        "moe_per_block": moe_per_block,
        "router_per_block": router_per_block,
        "per_block_total": per_block,
        "blocks_total": cfg.n_blocks * per_block,
        "embedding_tied": embedding,
        "loop_embedding": loop_embedding,
        "final_norm": final_norm,
        "sparse_attention": attention,
        "vision_projection": vision,
        "audio_projection": audio,
        "jepa_ema_targets_stored": jepa_ema_targets,
        "stored_total": stored_total,
        "trainable_total": trainable_total,
        "active_per_text_sweep": active_per_text_sweep,
        "inactive_routed_expert_params": inactive_experts,
        "mtp_heads": cfg.mtp_heads * 2 * d * cfg.mtp_rank,
        "internal_pseudo_organs": internal_pseudo,
    }


# Domain alignment of the routed experts.  This is a training-data routing
# prior / documentation contract, not a hard assignment: the router is
# learned, and domain-tagged training batches bias (never force) tokens
# toward their aligned experts via the auxiliary-loss-free bias rule.
EXPERT_DOMAINS = {
    "shared": "English, general reasoning, instruction following",
    0: "systems / reverse engineering",
    1: "systems / reverse engineering",
    2: "game development / 3D",
    3: "game development / 3D",
    4: "Socratic tutoring",
    5: "Socratic tutoring",
    6: "symbolic manipulation / tool routing",
    7: "symbolic manipulation / tool routing",
}
