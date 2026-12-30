# STANBEYOND Looped Chimera 1B — Architecture

Full specification, reconciled parameter accounting, and the decision log.
Origin: a Google AI Mode design thread Stanley approved for implementation
(2026-12-29), plus his later ruling: *"It can be slightly over 1B, just
needs to be definitively under 2B."*

**Honesty box.** No trained weights exist yet. Claims in the originating
thread about equivalence to 4B–27B models are unproven design
targets/hypotheses, labeled as such wherever they appear. Everything
numeric below is computed from `chimera1b/config.py` and asserted in tests.

## 1. Reconciled parameter accounting

The thread's sub-numbers (Chimera ~180M / MoE ~720M / embeddings ~100M /
attention ~10M / ~510M active) are arithmetically inconsistent with six
unique blocks at d_model 1536 and a byte-level vocabulary:

- A byte/hex vocabulary (640 ids) makes tied embeddings **0.98M**, not
  ~100M. A 100M table at d=1536 needs a ~65k vocab, contradicting the
  byte-level design.
- The GQA 8Q/2KV head_dim-64 attention layer's projections total
  **2.95M** (with gate, landmark scorer, sink rows, norm), not ~10M.
  Padding it to 10M would add parameters the mechanism doesn't need.
- The ring buffer "512 slots (4 sinks + 256 sliding + 256 landmarks)"
  sums to 516. Reconciled to **4 + 252 + 256 = 512**.
- Expert size trades stored vs active at 54:18 (9 experts × 6 blocks
  stored; 3 active × 6 blocks per sweep), while mixer size trades 6:6.
  Hitting ~1B stored *and* ~510M active forces a large mixer
  (~43.8M/block) — the thread's 180M mixer would land near 430M active.
- Stanley's "slightly over 1B" headroom was spent on routed-expert
  capacity (moe_inter 2912 → 3200), where it helps most.

### Computed totals (exact)

| Component | Parameters |
|---|---:|
| Mixer per block | 43,796,243 |
| — State Matrix | 5,736,192 |
| — LIV | 4,726,272 |
| — TTT-E2E | 6,303,752 |
| — SuLoRA | 2,752,512 |
| — ROSA | 1,443,328 |
| — Gated DeltaNet | 7,864,320 |
| — TITANS | 3,540,481 |
| — RMA | 6,291,456 |
| — JEPA predictor | 3,145,728 |
| — branch gate + AdaLN + norms + halting + injection | 1,993,570 |
| One SwiGLU expert (inter 3200) | 14,745,600 |
| MoE per block (1 shared + 8 routed) | 132,710,400 |
| Router per block (weight + bias) | 12,296 |
| **Per block total** | **176,518,939** |
| Six blocks | 1,059,113,634 |
| Tied embedding/head (640×1536) | 983,040 |
| Loop-step embeddings (32×1536) | 49,152 |
| Sparse attention layer | 2,951,809 |
| Vision projection + coords + norm | 10,814,976 |
| Audio projection + norm | 984,576 |
| JEPA EMA targets (stored, non-trainable) | 9,437,184 |
| Final norm | 1,536 |
| **Stored total** | **1,084,335,907** |
| **Trainable total** | **1,074,898,675** |
| **Active per text sweep** | **532,257,571** |

Definitions: *stored* = everything in a checkpoint including JEPA EMA
buffers and router biases; *trainable* = stored minus those buffers;
*active per text sweep* = stored minus the 36 inactive routed experts
(530,841,600), minus vision/audio projections (inactive for text), minus
JEPA EMA targets (training-only). This is the standard MoE active-params
convention, per sweep (one pass through all six blocks). Tests assert
stored ∈ (1.0B, 1.3B] and < 2.0B, active ∈ [480M, 580M], and — when torch
is present — that a constructed model matches the accounting exactly.

## 2. Core model

- **Looping.** Six unique pre-norm macro-blocks, adaptively looped:
  8 passes easy, 24–32 hard. ACT halting gate per block (mean across
  blocks), ponder-cost loss, min-pass floor 8, ceiling 32. Loop-step
  embeddings (1..32) condition each pass via low-rank AdaLN (shift/scale
  for both pre-norms). Input injection blends the step-0 anchor embedding
  into every pass through a learned per-channel gate.
- **Block order.** input injection → norm/AdaLN → Chimera mixer → residual
  → norm/AdaLN → MoE → residual + halting gate.
- **State isolation.** Temporal recurrent state is written only during the
  first sweep; later depth passes read a frozen copy and refine the
  representation. Depth looping cannot overwrite temporal memory.
- **Chimera mixer.** Nine parallel branches, learned per-token softmax
  mixing, no standard attention in the loop:
  1. *State Matrix* — state-space recurrence, per-channel decay, low-rank
     transition.
  2. *LIV* — causal depthwise short conv (k=4) + liquid time-constant
     recurrence, input-gated.
  3. *TTT-E2E* — per-head fast-weight matrices updated by gradient steps
     on a reconstruction objective at run time.
  4. *SuLoRA* — shared base projection + swappable low-rank adapter.
  5. *ROSA* — exact longest-suffix match over token history retrieving
     from a hashed n-gram table (exact symbolic recall for identifiers/hex).
  6. *Gated DeltaNet* — delta-rule associative state with learned gate
     and decay (overwrites stale associations).
  7. *TITANS* — surprise-gated long-term memory MLP + fast associative
     write; surprise scores nominate ring-buffer landmarks.
  8. *RMA* — normalized Hebbian associative memory (accumulates
     co-occurrence; deliberately distinct from the delta rule).
  9. *JEPA* — latent next-state predictor, EMA target (stop-gradient),
     MSE aux loss; predictor readout also joins the mixer.
- **MoE channel mixing.** 1 shared + 8 routed SwiGLU experts (inter 3200),
  top-2. Auxiliary-loss-free bias-balanced routing: selection by
  score+bias, gate weights from unbiased scores, bias nudged by a
  controller rule — no router loss term. Domain alignment (training prior,
  not hard assignment): experts 0–1 systems/reverse-engineering, 2–3 game
  dev/3D, 4–5 Socratic tutoring, 6–7 symbolic/tool routing; shared expert
  carries English/reasoning/instructions.
- **Singular sparse attention.** Once per token, after the loop, so loops
  never multiply KV. NoPE (no RoPE/absolute positions — order lives in
  recurrent state), GQA 8Q/2KV, head_dim 64, output gate, landmark scorer.
  Fixed 512-slot resident KV ring buffer: 4 learned sinks (never evicted)
  + 252 sliding-window (FIFO) + 256 TITANS-surprise landmarks
  (lowest-surprise evicted). Constant O(1) memory in stream length:
  **infinite streaming context, finite effective recall.** Verbatim recall
  through attention covers only resident slots; everything else survives
  as recurrent state. Never claim infinite verbatim recall.
- **Encoder-free multimodality** (Gemma-4-12B style). Vision: 48×48×3 RGB
  patches, single linear projection + factorized 2D X/Y coordinate
  embeddings + norm, straight into the token stream — no ViT, no mmproj.
  Audio: raw 16kHz, 40ms/640-sample frames, linear projection to d_model —
  no Conformer, no extra positional encoding.
- **Vocabulary.** 640 ids: 256 raw bytes, 256 hex-pair tokens (one token
  per byte of hex dump, exactly decodable), 128 special slots including
  FIM tokens, tool tags `<think> <calc> <solve> <verify> <cite>` (+closing
  tags, `<tool_result>`), 4 `<latent_step>` scratchpad tokens, image/audio
  markers, chat roles. Byte round-trip is lossless and tested over all 256
  values and random binary.

## 3. Pseudo-AI runtime (minus the 100M core)

The full Pseudo-AI architecture wraps the core; its former 100M reasoning
core is removed because this ~1.08B model replaces it.

- **Pre-loop:** deterministic perception (intent, numeric/date/unit
  parsing, loop-count suggestion) + BM25 retrieval injection with `<cite>`
  markers. (FM-index backend can implement the same search contract later.)
- **Mid-loop:** generation pauses at tool tags. Built-in deterministic
  tools, all real implementations in pure Python: safe AST calculator
  (exact rational arithmetic), linear/symbolic solver, e-graph
  equality-saturation canonicalizer (commutativity/associativity/identity/
  distributivity/constant-folding, cheapest-representative extraction),
  interval analysis (sound abstract domain), bracket/grammar mask +
  Python syntax checking, Bayesian update. Heavier solvers/verifiers plug
  in behind `SolverBackend`/`VerifierBackend` protocols — explicit
  backends, never silent stubs.
- **Post-loop central executive:** re-derives every `expr = number` claim
  with the calculator (grounding as an internal selection stage, not an
  optional sidecar), counts failed tool calls, selects the best candidate,
  and reports `verified: false` honestly when none pass — the caller
  retries with more loop passes instead of shipping a known-wrong answer.

## 4. Experimental features (all accepted)

- **Self-speculative decoding:** draft at 8 passes, verify at 24–32 in one
  forward; standard speculative acceptance, so output distribution equals
  the deep-pass distribution. Depth is the speculation axis; no draft model.
- **Contrastive/DoLa loop-depth decoding:** deep logits contrasted against
  shallow logits over the deep plausible head.
- **E-graph canonicalizer:** §3.
- **MeZO zeroth-order refinement:** overnight gradient-free fine-tuning by
  simultaneous perturbation; two forwards/step, inference-only memory.
  For small refinement sets, not pretraining.
- **Latent scratchpad:** 4 `<latent_step>` tokens carried as continuous
  hidden state before answering.

## 5. Rejected (do not build)

- `.chimera_state` curriculum cartridges and the strict
  entailment-abstention gate — standalone-risky; tutoring experts +
  cite/calc formatting instead.
- Micro dry-run model — the full ~1.08B config is the model. Tiny dims
  exist only as `tiny_test_fixture()`, labeled test-only, never presented
  as a model size or training stage.

## 6. Chunkwise kernels

`chimera1b/kernels.py` implements chunkwise parallel forms of the
recurrent branches whose mathematics allows them, mathematically
equivalent to the sequential scans (same outputs, same final states,
same gradients — asserted in `tests/test_chunkwise_kernels.py`).
Config: `use_chunkwise=True` by default, `chunk_size=64`. Chunkwise is
compute only: parameter accounting is unchanged. Sequential scans remain
for single-token `step()`/generation and as the equivalence oracle.
State shapes/dtypes carried between chunks (truncated BPTT) are
identical either way. Pure-PyTorch chunkwise (matmul / triangular
solve); **no Triton/GPU kernel is claimed** — Triton versions of these
same formulas are future work. Torch kernels accumulate in fp32
internally and cast back, so bf16 training differs from a bf16
sequential scan only by rounding.

| Branch | Form | Why |
|---|---|---|
| Gated DeltaNet | Chunkwise WY: intra-chunk unit lower-triangular solve `(I+L)U=RHS`, inter-chunk state carry; per-token decay folded in as cumulative-decay ratios (≤1, stable) | Delta rule is exactly the WY-representable recurrence |
| TTT-E2E | Same kernel on transposed state `S=Wᵀ`, decay 1 | Fast-weight update is the delta rule in W layout |
| LIV | Semiseparable diagonal recurrence (decay-masked matmul + carry); depthwise short conv was already parallel | Liquid recurrence is diagonal-linear with constant per-channel α |
| RMA | Decay-masked linear attention `(qkᵀ)v` intra-chunk + γ-decayed carry | Hebbian accumulation is linear attention |
| SuLoRA, JEPA | Already per-token parallel | No temporal recurrence |
| State Matrix | **Sequential** | `h=decay·h+tanh(u+B(Ah))`: nonlinear tanh low-rank feedback has no finite semiseparable/WY form; exact chunkwise does not exist without changing the mechanism. (Diagonal *linear* SSMs do chunk — that is the LIV kernel.) |
| TITANS | **Sequential** | Write strength depends on surprise norm `‖hidden−Mᵀk‖`, a nonlinear function of current memory coupling all writes |
| ROSA | **Sequential** | Exact longest-suffix symbolic matching over token history; data-dependent by design |

Complexity rationale (no speedup number is claimed — throughput on the
RTX 3070 is **unmeasured** until Stanley runs it): sequential scans do
T dependent steps of small matrix-vector work; chunkwise forms do T/64
dependent chunk steps whose intra-chunk work is dense matmuls
(O(T·C·d_head) for delta/RMA at chunk C=64, head_dim 128, vs
O(T·d_head²) sequential state updates) plus a C×C triangular solve per
chunk — the shape GPUs are good at, and the reason Mamba/DeltaNet use
this form. The three sequential branches and the MoE/loop structure
still bound end-to-end throughput; chunkwise removes the scan
bottleneck from four of nine branches, it does not make training fast
by itself.

Equivalence evidence: NumPy reference implementations of the identical
formulas are proven against sequential oracles here (max abs error
<1e-10 in float64 across chunk sizes 1–200, non-dividing lengths,
batch>1, state-carry splits); the PyTorch mirror, gradient equivalence,
and branch/full-model equivalence run in CI (CPU torch) and in the
release test gate.

## 7. Training on 8GB (RTX 3070)

Windows Tkinter GUI (dataset picker, loop count, context, start/stop,
loss/VRAM display; headless-safe import). Recipe: pure bf16, gradient
checkpointing, paged 8-bit AdamW (bitsandbytes; plain AdamW fallback with
a loud warning), truncated BPTT (512-token chunks, state carried detached),
train at 8–16 loop passes, seq 2048–4096, distillation from teacher records
+ execution-verified traces (upweighted), combined loss
LM + 0.1·JEPA + ponder. No router loss (aux-loss-free by design).

### VRAM arithmetic at 1.084B stored / 1.075B trainable

| Item | Bytes/param | GB |
|---|---:|---:|
| bf16 weights (stored) | 2 | 2.17 |
| bf16 gradients (trainable) | 2 | 2.15 |
| 8-bit AdamW states (2× int8, if resident) | 2 | 2.15 |
| **Subtotal, optimizer resident** | | **6.47** |
| Activations, checkpointed (seq 2048, micro-batch 1, 12 passes) | — | ~0.6–1.0 |
| CUDA context + fragmentation | — | ~0.5 |
| **Total, optimizer resident** | | **~7.6–8.0 (borderline)** |
| **Total, paged optimizer (default)** | optimizer pages to CPU RAM | **~5.4–5.8** |

Notes: pure-bf16 training (no fp32 master copy) is mandatory at this size
on 8GB — fp32 master + fp32 grads alone would be ~8.6GB. Checkpointed
activation estimate: block-boundary tensors for 12 passes × 6 blocks ×
2048 × 1536 × 2B ≈ 0.45GB plus one block's recompute peak. Seq 4096 or
16 passes roughly doubles the activation term; keep micro-batch 1 and use
gradient accumulation. These are estimates — the trainer reports measured
peak VRAM (`torch.cuda.max_memory_allocated`) every log step. Training
throughput, not just memory, is a real constraint: four of nine branches
now run chunkwise parallel forms (§6), but State Matrix/TITANS/ROSA
remain sequential scans and end-to-end tokens/sec on the 3070 is
unmeasured until run there.

## 8. GGUF export

Unrolls shared weights to fixed-depth layer lists: 8 passes → 48 layers
(fast), 24 passes → 144 layers (deep), duplicating tensors per pass (the
file is correspondingly larger than the looped checkpoint — documented,
not hidden). Tensor-name mapping is in `gguf_exporter.py`'s docstring.
Quantization to IQ3_M/Q4_K_M runs llama.cpp's `llama-quantize` when present
and raises a clear error when absent.

**Stock LM Studio / llama.cpp cannot run the exported file.** Architecture
string is the custom `looped-chimera`; Chimera recurrent tensors (TTT fast
weights, delta-rule state, ROSA tables, TITANS memory, JEPA) have no stock
implementation; stock runtimes cannot pause for Pseudo-AI tools. GGUF is a
storage + unroll format and a path to quantization tooling. The full
runtime is this repo's engine exposing an OpenAI-compatible API
(`api_server.py`), which without a checkpoint honestly returns 503 for
chat completions.

## 9. Standalone boundary

No KeimKern imports; the package is self-contained (pure-Python core +
optional torch). It may later replace the Pseudo-AI tier in KeimKern —
that integration is future work, not a current dependency in either
direction.
