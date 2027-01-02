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
| **Stored total** | **1,096,801,433** |
| **Trainable total** | **1,087,364,201** |
| **Active per text sweep** | **477,520,025** |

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
- **Chimera mixer.** Nine components blended into 3 pathways + JEPA, learned per-token softmax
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
core is removed because this ~1.09B model replaces it.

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
- Micro dry-run model — the full ~1.09B config is the model. Tiny dims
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

Windows Tkinter GUI (dataset picker, loop count, context, optimizer
dropdown + LOMO fused-backward checkbox, rank, activation-checkpoint
mode, chunked-CE/Liger checkboxes, live estimated-resident-VRAM display,
start/stop, loss/VRAM display; headless-safe import). Recipe: pure bf16
(no fp32 master copy — fp32 master + grads alone would be ~8.6GB),
truncated BPTT (512-token chunks, state carried detached), train at
8–16 loop passes, seq 2048–4096, distillation from teacher records +
execution-verified traces (upweighted), combined loss chunked-CE LM +
0.1·JEPA + ponder. No router loss (aux-loss-free by design).

### Memory axes (orthogonal)

**Update rule** (`optimizer`): `adamw8bit` | `galore` | `apollo` |
`lomo` (legacy SGD rule). **Execution** (`fused_backward`): standard
step vs LOMO fused-backward. The axes compose: galore+lomo and
apollo+lomo are first-class — the grad hook projects/scales the one
parameter's gradient, Adam-steps in low-rank space, applies in place,
frees `.grad`. Optimizer state stays low-rank *and* the gradient buffer
is never resident. Fused and standard share the identical
per-parameter update code, so equivalence is exact up to floating-point
order (asserted in tests for galore and apollo); SVD basis refresh is
counted in optimizer steps, not hook calls.

- **GaLore** (`optimizers.py`, own PyTorch implementation, no new
  dependency): eligible 2D matrices (min dim > rank, numel ≥ 65536,
  excluding embeddings/ROSA table/router/gates — hashed/symbol rows
  gain nothing from low-rank projection) project gradients to rank
  `r` (default 128) via SVD (randomized `pca_lowrank` for large
  matrices), refresh every `update_proj_gap=200` steps with moments
  carried into the new basis approximately. Adam moments fp32 in
  projected space; bases stored bf16. Non-eligible params: fp32 AdamW.
  Cost: SVD/range-finder per eligible matrix at refresh — in fused
  mode that spike lands inside backward, per parameter.
- **APOLLO**: same low-rank Adam state plus channel-wise scaling
  `||G_channel|| / ||approx_G_channel||` (clipped [0.1, 10]) applied
  to the back-projected update. Documented deviation: the paper
  derives its factor from an auxiliary low-rank approximation of the
  update; here it is computed directly from gradient vs
  reconstructed-gradient channel norms. Mechanism is the paper's,
  estimator is a faithful simplification.
- **LOMO fused-backward**: post-accumulate-grad hook per parameter;
  update in place, `.grad = None` immediately. Global-norm clipping is
  impossible (gradients are freed before all exist) — per-parameter
  norm clipping runs in the hook instead. Gradient accumulation is
  supported via per-parameter CPU fp32 accumulation buffers until the
  step's last backward: VRAM win preserved, CPU RAM cost ~4.3GB at
  this size (documented, not hidden); `expected_backwards=1` needs no
  buffer. LR schedule advances once per optimizer step. Tied embedding
  hooks once; frozen/EMA tensors get no hook; gradless parameters
  (inactive experts) get decoupled weight decay in `finish_step`.
  `optimizer="lomo"` is the original SGD rule (optional momentum,
  whose bf16 state costs 2.15GB if enabled — off by default).
  Fused adamw8bit uses own blockwise int8 moments (sqrt-domain v;
  per-tensor quantization diverges and is not used); standard
  adamw8bit prefers bitsandbytes PagedAdamW8bit.
- **Activation checkpointing** (`checkpointing.py`): `none` | `gpu`
  (torch recompute checkpoint) | `cpu_offload` (custom checkpoint:
  segment-boundary tensors to pinned CPU RAM in forward, reloaded for
  backward recompute; recurrent state is part of the boundary, ROSA
  history deep-copied so recompute cannot double-append, RNG saved/
  restored). Applied per macro-block loop pass. Tradeoff: ~230MB/step
  of PCIe traffic at 12 passes × 6 blocks × 512-token chunk (~20ms/step
  serialized at PCIe 3.0 x16 effective rates, less overlapped) in
  exchange for residency headroom. Throughput on the 3070 is
  **unmeasured**; no speedup claimed.
- **Fused chunked cross-entropy** (`losses.py`, default): custom
  autograd Function, sequence-chunked, exact vs `F.cross_entropy`
  including ignore_index (forward + gradient asserted), optional
  z-loss / logit softcapping with correct derivatives. Honesty: vocab
  is 640, so full logits were already small — this caps peak and
  future-proofs larger vocab; it is not where the 8GB win comes from.
  Trainer passes `return_logits=False` so full logits never
  materialize. **Liger-Kernel** is optional behind `use_liger=False`:
  fused linear CE only (the op that genuinely maps; RMSNorm/SwiGLU
  kernels are not wired — custom norm, routed-expert masking), clean
  fallback with a printed warning. Triton-based: RTX 3070 (sm_86)
  supported on Linux; Windows needs community triton-windows, not
  guaranteed — the Windows GUI works without it. Never a hard
  dependency.

### Resident VRAM by combo (computed, asserted in tests)

Weights/gradients/optimizer/projection bytes are exact derivations
from `parameter_shapes()` in `optimizers.py` (bf16 weights/grads;
GaLore/APOLLO fp32 projected moments + bf16 bases + fp32 AdamW for
non-eligible; fused gradient = largest single parameter, vision
projection 1536×6912). Activations are a labeled estimate (formula in
`_activation_estimate_bytes`: one TBPTT chunk of 512, micro-batch 1,
12 passes; boundary + one-segment recompute model) and CUDA
context/fragmentation is a labeled 0.50GB allowance. Trainer reports
measured peak VRAM every log step.

| Combo (cpu_offload ckpt unless noted) | Weights | Grads | Opt state | Proj | Act~ | Total~ |
|---|---:|---:|---:|---:|---:|---:|
| adamw8bit standard (resident; paged lowers steady state) | 2.17 | 2.15 | 2.15 | 0 | 0.07 | **7.04 GB** |
| **galore rank128 standard (default)** | 2.17 | 2.15 | 0.93 | 0.10 | 0.07 | **5.92 GB** |
| galore rank256 standard | 2.17 | 2.15 | 1.74 | 0.21 | 0.07 | **6.84 GB** |
| apollo rank128 standard | 2.17 | 2.15 | 0.93 | 0.10 | 0.07 | **5.92 GB** |
| **galore+lomo rank128** | 2.17 | 0.02 | 0.93 | 0.10 | 0.07 | **3.79 GB** |
| **apollo+lomo rank128** | 2.17 | 0.02 | 0.93 | 0.10 | 0.07 | **3.79 GB** |
| adamw8bit+lomo | 2.17 | 0.02 | 2.15 | 0 | 0.07 | **4.91 GB** |
| lomo (SGD, no momentum) | 2.17 | 0.02 | 0 | 0 | 0.07 | **2.76 GB** |
| galore rank128, gpu checkpoints | 2.17 | 2.15 | 0.93 | 0.10 | 0.18 | **6.04 GB** |
| galore rank128, no checkpoints | 2.17 | 2.15 | 0.93 | 0.10 | 4.51 | **10.36 GB** |

(Totals include the 0.50GB CUDA allowance.) Recommended default:
**GaLore rank 128 + CPU-offloaded checkpoints + chunked CE, standard
execution** (~5.92GB estimated, keeps global clipping and in-VRAM
accumulation). For maximum headroom (bigger chunk/passes):
**galore+lomo** (~3.79GB) at the cost of per-layer-only clipping,
CPU-RAM accumulation buffers, and SVD refresh spikes inside backward.
Seq 4096 / 16 passes roughly scale the activation term; keep
micro-batch 1 and use gradient accumulation. Training throughput
remains a real constraint: State Matrix/TITANS/ROSA are sequential
scans (§6) and end-to-end tokens/sec on the 3070 is unmeasured until
run there.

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

## 10. Unified base dataset (v0.3.0)

The trainer no longer requires the user to bring a dataset: releases
bundle a unified base dataset as a `dataset/` folder next to the app
(too large to commit to git or embed in the executable).
`dataset/manifest.json` is the contract: `name`, `version`,
`created_utc`, `total_rows`, `files[]` (`path` relative to the dataset
dir, `split` train/val, `rows`, `bytes`, `sha256`), `sources[]` (`id`,
`bucket`, `license`, `bundled`, `pulled`, `kept`, `refusal_removed`,
`notes`), and `buckets{}` row counts. Data lives in
`dataset/base/train.jsonl.gz` / `val.jsonl.gz`; rows are
`{"prompt", "completion"}` or `{"text"}` plus `bucket`, `source`,
`license`, `verified`, optional `image_ref`/`audio_ref`.
`dataset/sample.jsonl`, `dataset/DATASET_CARD.md` (provenance + license
attribution — the authority for redistribution), and
`dataset/audit_receipts.json` ship alongside.

**Discovery** (`chimera1b/dataset_discovery.py`, pure stdlib, headless):
`$STANBEYOND_CHIMERA_DATASET` (dir or manifest path, authoritative when
set) → `./dataset/` → `./data/base/` → next to the executable
(`sys.executable` dir, then PyInstaller `sys._MEIPASS`) → user data dir
(`~/.stanbeyond-chimera/dataset/`; Windows
`%LOCALAPPDATA%\STANBEYOND-Chimera\dataset\`) → repo-relative
`dataset/`. A candidate counts when it has `manifest.json` or
`base/train.jsonl.gz`. Missing/corrupt/invalid manifests never crash
discovery: trainable data with a bad manifest is usable with a warning
status; a manifest without its train file reports `data_missing`.
sha256 verification against the manifest is explicit opt-in
(`verify_hashes()`, GUI button) — never at startup, the files are large.

**Mixing** (`trainer.load_training_records`): base dataset (when
`TrainConfig.use_base_dataset`, default on; `base_dataset_weight`),
the legacy `dataset_path` (weight 1.0, unchanged behavior alone), and
`extra_dataset_paths` with parallel `extra_dataset_weights`. Weight
semantics: integer part duplicates, fractional part is a seeded sample
without replacement, weight < 1 subsamples; merged records are
deterministically shuffled by `TrainConfig.seed`; per-source
loaded/skipped/after-weight counts are logged. `load_records` accepts
`.jsonl`, `.jsonl.gz`, and `.txt` (blank-line-separated paragraphs).
Multimodal rows train on their text part whether or not the referenced
media file exists locally; rows with no text part are skipped at
packing and counted, never a crash. A requested-but-absent base dataset
is a logged warning when another source provides records, and a clear
error only when nothing provides records.

**Licensing**: NonCommercial-licensed rows are included in the bundle
with per-row `license` preserved; the dataset as a whole is therefore
**not MIT and not for commercial use where NC rows are included**. The
GUI shows `dataset_discovery.NC_NOTICE` prominently whenever the base
dataset is detected. `TrainConfig.exclude_noncommercial` (GUI checkbox
"Exclude NonCommercial rows") filters NC rows by license field at load
time across all sources (skipped count logged per source); default is
include. `is_noncommercial_license()` matches CC-BY-NC*/NC-SA/ND/
"NonCommercial" strings.

**Manifest-only sources** (`bundled: false` — not redistributed):
`pavanmanishd/pybytecode-decompile`,
`jeweled/decompile-sft-trajectories`,
`lukas-slif/x86-64-decompilation-grpo-train`,
`open-r1/OpenThoughts-114k-math`. `download_manifest_source()` fetches
one directly from Hugging Face into the user cache as unified JSONL,
capped at 20,000 rows by default: `datasets`/`huggingface_hub`
streaming when installed, otherwise the public HF datasets-server rows
API over stdlib `urllib`. The GUI lists them with a threaded Download
button and adds the cached file to the user's dataset list.

**Release packaging**: the dataset archive is staged on a dedicated
`dataset-latest` release (see `.github/workflows/release.yml` header
for the exact staging command); the release workflow downloads it,
publishes `StanBeyond-Looped-Chimera-1B_<version>_windows-x64.zip`
(exe + `dataset/` side by side, so discovery step 4 hits out of the
box) in addition to the bare exe, plus a standalone
`..._<version>_dataset.zip`, all covered by `SHA256SUMS.txt`. If the
staged archive is absent the workflow warns loudly in the release
notes and ships without the bundle rather than failing silently.

**Local completion** ("Complete the dataset"): the shipped bundle is
the lawful subset; no-license/gated sources stay out. Manifest entries
with `bundled: false, local_completion: true` are downloaded directly
from Hugging Face on the user's machine by
`dataset_discovery.complete_local_dataset()` and merged with the
bundled rows into one local unified file
(`~/.stanbeyond-chimera/dataset-complete/train.jsonl.gz`; Windows
`%LOCALAPPDATA%\STANBEYOND-Chimera\dataset-complete\`) — the full
unified dataset — exact-deduplicated against bundled and downloaded
rows, with a `completion_receipt.json` alongside. If
`chimera1b.dataset_builder.complete_local(...)` exists it is used
(full refusal filtering); otherwise the built-in merge runs (download
conversion + dedupe, plus the builder's refusal predicate when
exposed). Per-source failures (gated etc.) are recorded, not fatal;
`complete` in the result/receipt says whether every source landed.
The GUI button is threaded with a status label; on success the
completed file joins the user's dataset list and the bundled-base
checkbox is unchecked to avoid double-counting.

## v0.3.0 design round (2027-01-01)

- **Internal Pseudo-AI organs** (`chimera1b/internal_pseudo.py`,
  1,922,254 params): arithmetic (NALU-style soft op selection),
  interval, probabilistic (latent rollout; uncertainty biases ACT
  halting), and grammar (logit bias) organs act on hidden state every
  sweep, mixed by a learned symbolic-priority gate. Physical in-graph
  parts, not callable tools/plugins. New totals: **1,096,801,433
  stored / 477,520,025 active per text sweep**.
- **CentralExecutive** (`chimera1b/central_executive.py`): mmap
  `.obrain` disk exact-recall store inside the model runtime (minus
  the former 100M reasoning core). Corpus: bundled dataset,
  user-added datasets, past successful (verified) completions,
  user-added facts. Neural-first: recall only above threshold, iterate
  before responding, synthesize never dump raw; verified write-back;
  NegativeMemory warnings; BM25 + HDC signatures.
- **Identity files**: user-customizable `identity/Soul.md` (pinned to
  4 sink slots + anchor), `Memory.md`, `Personality.md`.
- **BM25 KV-ring injection**: retrieved document embeddings occupy
  extra landmark slots in the resident 512-slot ring, always visible
  to the sparse-attention layer (`injected_embeds`).
- **Code-safe translator** (`chimera1b/translator.py`): train/generate
  English + programming languages only; prose translated around
  shielded code/hex/tags/paths/asm with verified placeholder restore
  (fail-safe: original returned). Modes off/passthrough/offline
  (Argos)/web (explicit endpoint only).
- **Live plasticity** (`chimera1b/plasticity.py`, opt-in toggle):
  Forward-Forward goodness on SuLoRA adapters + three-factor Hebbian
  (modulator = verification/surprise) on RMA/ESN readouts; base frozen
  (hash-guarded), drift budget with rollback. Does not replace
  backprop training.
- Synthetic dataset traces now teach internal-organ activation,
  executive recall iteration, BM25 ring injection, plasticity, and
  translator shielding instead of tool-call framing.

## Blending + LossSlice + automatic phases (2027-01-01)

- **Blended Chimera** (`blended_chimera=True` default): 9 components
  into 3 unified pathways + JEPA separate. UnifiedDeltaRecurrence
  (GatedDeltaNet+TTT-E2E+RMA+SuLoRA singular: one shared
  Q/K/V/decay/surprise projection, one fast-weight state, delta +
  surprise-Hebbian write, SuLoRA adapter residual); LIV->StateMatrix
  series; ROSA+TITANS bus (ROSA miss gates TITANS surprise/landmarks).
  JEPA, deterministic solvers, MoE, attention stay separate.
  Savings reinvested in expert width (moe_inter 3598): stored
  1,096,801,433, active/text sweep 477,520,025 (down from 534M --
  same stored size, less active compute). Kernel-launch/speedup
  figures are design estimates, unmeasured.
- **Chimera-LossSlice** (`lossslice.py`, auto density gate <0.50):
  Pass-1 recurrence never sliced; row-wise MoE gather/scatter on
  passes 2+ to supervised + B=128 replay positions. Test-time variant
  slices plasticity to verified span + replay.
- **Automatic Long-Context Annealing** (final 10% steps): LR cosine
  1e-5->1e-6, streams 8,192->32,768 as 512-token TBPTT chunks,
  state carried, gradients detached between chunks.
- **Automatic Verification-Grounded RL**: GRPO/RLOO, G=2..4, no
  critic/reference model (SuLoRA snapshot reference), deterministic
  verifier rewards (+1 syntax, +1 exact calc, +0.5 grounded cite,
  -0.2 ponder/ungrounded), std==0 groups skip backward.

- **Auto-Detect-Optimal trainer** (`auto_config.py`): live model/GPU/
  dataset introspection selects rank, TBPTT, checkpoint tier
  (gpu if free VRAM >1.8GB else cpu_offload), batch/accum, LR/warmup,
  LossSlice/annealing/RL. Dynamic sequence packing (state reset at
  <eos>), modality bucketing, int8 moments, selective recomputation,
  torch.compile scan flag. Speedup figures are estimates.

- **Block Diffusion / AR Planner+Diffusion Refiner / Dual-Mode Shared
  Weights** (`diffusion.py`, additive, zero removals, AR default):
  causal vs block-bidirectional (B<=64) modes on same weights;
  masked block denoising via loop passes + causal commit; verifier-
  failed span inpainting 2-4 passes. GGUF export locked causal.
- **Live consolidation bridge** (`consolidation.py`): fast recurrent
  state updates slow backbone only via verifier-gated damped SuLoRA
  folding / surprise LOMO / EMA distillation, trust region, routed
  experts only, toggle off by default.
- **Latent world model** (`world_model.py` + JEPA action transition
  head): action-conditioned s_t+1 latent rollouts trained into
  weights, <sim> verified traces, <tree_sim> MCTS over calc/solve
  branches. Latent sim never trusted for exact values.
  Stored 1,096,801,433 / active 477,520,025.


## Current architecture (v0.3.0, 2027-01-01)

Blended Chimera pathways (all 9 components), internal Pseudo-AI
organs, CentralExecutive exact recall + BM25 ring injection,
code-safe translator, FF/Hebbian live plasticity, LossSlice,
long-context annealing + verification GRPO/RLOO, Auto-Detect-Optimal
training config, Block Diffusion + AR diffusion repair + dual-mode
shared weights, live fast->slow consolidation, latent world-model
rollouts + JEPA state-transition head + tree_sim MCTS, 13 internal
deterministic simulators/sandboxes, optimized layer organization
(docs/LAYER_ORGANIZATION.md), dataset synthetic coverage for every
component (COMPONENT_COVERAGE). Stored 1,096,801,433 / trainable
1,087,364,201 / active 477,520,025. No trained weights; all
capability/speedup figures are design estimates.

## Post-v0.3.0 (main, unreleased)
MTP heads (loss in trainer loop), branch-dropout curriculum,
grammar-constrained decoding (API grammar_mode), lazy MediaDiT +
CausalVAE + audio branch + micro-refiner, AV co-generation,
masked inpainting/interpolation, spatial-frequency loss,
self-critique, deterministic 3D pre-pass, ToMe/cache/REPA/RoPE
camera/aspect bucketing/disk streaming integrated into the DiT
loop, GUI render panel, auto-config/annealing wired in trainer.
All untrained; gains unmeasured.

Joint training: multimodal rows condition MediaDiT on Chimera
hidden state, media loss backprops into Chimera (~5.52GB est.).
Training logs: JSONL + summary per run, analyze_log() diagnosis.

## Latest main (2027-01-02)
As README latest section. Weight editor auto-runs post-training.
