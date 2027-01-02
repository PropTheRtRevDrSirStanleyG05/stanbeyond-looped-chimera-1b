# STANBEYOND Looped Chimera 1B

**Version 0.3.0** — unified base dataset bundled with releases and auto-detected by the trainer GUI (see below).

A standalone, slightly-over-1B-parameter fully recurrent Chimera MoE that
loops six unique macro-blocks adaptively (8 passes for easy inputs, 24–32
for hard ones), wrapped in a deterministic Pseudo-AI runtime.

**Status — read this first.** This repo is architecture + training/export
code. **No trained weights ship with it**, and **no capability equivalence
to 4B–27B models is claimed or proven** — those figures from the design
thread that spawned this project are design targets/hypotheses to test
once a model is actually trained. What exists today is real, tested code:
the model definition, chunkwise parallel kernels, the Pseudo-AI
deterministic stage, the trainer + GUI, decoding strategies, and GGUF
unroll export.

## Headline numbers (computed from `chimera1b/config.py`, asserted in tests)

| Quantity | Value |
|---|---|
| Stored parameters | **1,096,801,433** (~1.096B — slightly over 1B, definitively under 2B) |
| Trainable parameters | 1,087,364,201 |
| Active per text sweep (1 pass through 6 blocks) | **477,520,025** (~478M) |
| d_model / unique blocks | 1536 / 6, looped 8–32× with ACT halting |
| MoE | 1 shared + 8 routed SwiGLU experts, top-2, aux-loss-free balancing |
| Attention | exactly one NoPE sparse layer, fixed 512-slot KV ring buffer |
| Vocabulary | 640 ids: 256 bytes + 256 hex pairs + 128 specials (tied embeddings) |

"Active" uses the standard MoE convention (stored minus inactive routed
experts, minus vision/audio projections for text, minus training-only JEPA
EMA targets). An 8-pass answer executes ~8× the active count in
parameter-uses, reusing the same stored weights — that reuse is the point
of looping. Full reconciliation of the design thread's inconsistent
sub-numbers is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Architecture in one paragraph

Pre-norm macro-blocks loop with input injection (anchor residual), loop-step
embeddings + AdaLN conditioning, and an ACT halting gate with ponder-cost
loss. Time-mixing is fully recurrent Chimera — all nine components, blended into
singular pathways (unified delta recurrence, LIV->State Matrix series,
ROSA+TITANS bus, JEPA separate) with learned mixing: State Matrix, LIV liquid short-conv,
TTT-E2E fast weights, SuLoRA, ROSA exact suffix matching, Gated DeltaNet,
TITANS surprise-gated memory, RMA associative memory, JEPA latent
prediction (EMA target + aux loss). No standard attention inside the loop.
Channel mixing is sparse MoE with domain-aligned experts (systems/reverse
engineering, game dev/3D, Socratic tutoring, symbolic/tool routing; shared
expert for English/reasoning). After the loop, one tiny NoPE sparse-attention
layer (GQA 8Q/2KV, head_dim 64) attends over a fixed 512-slot resident KV
ring buffer (4 sinks + 252 sliding + 256 TITANS-surprise landmarks):
**infinite streaming context, finite effective recall** — constant O(1)
memory, never a claim of infinite verbatim recall. Multimodality is
encoder-free: 48×48×3 image patches and raw 16kHz/40ms audio frames project
linearly straight into the token stream.

Around the core sits the full Pseudo-AI architecture minus its former 100M
reasoning core (this model replaces it): pre-loop perception + BM25
retrieval injection, mid-loop deterministic tools via `<calc>`/`<solve>`/
`<verify>`/`<cite>` tags (safe AST calculator, e-graph canonicalizer,
interval analysis, grammar masks, Bayesian updates), and a post-loop
central executive that re-derives numeric claims and selects/repairs among
candidates. Calculator grounding is an internal stage of answer selection,
not an optional sidecar. Experimental decoding included: self-speculative
(8-pass draft, 24–32-pass verify), contrastive/DoLa loop-depth decoding,
latent scratchpad tokens, and MeZO zeroth-order overnight refinement.

**Chunkwise kernels** (`chimera1b/kernels.py`, on by default,
`chunk_size=64`): Gated DeltaNet and TTT-E2E run the WY
triangular-solve chunkwise form, LIV's diagonal recurrence and RMA's
linear attention run semiseparable decay-masked chunkwise forms — all
mathematically equivalent to the sequential scans (outputs, final
states, and gradients asserted in tests; NumPy reference proven
locally, PyTorch mirror proven in CI). State Matrix (nonlinear tanh
feedback), TITANS (surprise-norm-gated writes), and ROSA (exact
symbolic matching) remain sequential by necessity; SuLoRA/JEPA were
already per-token parallel. Pure-PyTorch chunkwise — no Triton claim,
and no speedup number claimed until measured on the target GPU.
Sequential scans remain for single-token generation.

Rejected by design: `.chimera_state` curriculum cartridges and a strict
entailment-abstention gate (standalone-risky; tutoring experts + cite/calc
formatting instead), and any micro dry-run model — the full ~1.09B config
is the model (tiny dimensions exist only as a labeled unit-test fixture).

## Quick start

Pure-Python parts (config accounting, tokenizer, Pseudo-AI runtime) need
nothing beyond Python 3.10+:

```bash
python -m unittest discover -s tests -v
python -c "from chimera1b.config import ChimeraConfig, parameter_accounting; print(parameter_accounting(ChimeraConfig()))"
```

Training (Windows GUI, no terminal required; needs PyTorch + ideally
bitsandbytes — see `requirements.txt`):

```bash
python -m chimera1b            # or: python -m chimera1b.trainer_gui
```

The GUI auto-detects the bundled **unified base dataset** (next section)
and trains on it by default; optionally add your own `.jsonl` /
`.jsonl.gz` / `.txt` files (`{"text": ...}` or `{"prompt": ...,
"completion": ...}` per line; `"verified": true` marks
execution-verified traces), set loop passes (train at 8–16) and context
(2048–4096), press Start.

**8GB training memory axes** (optimizer dropdown + LOMO checkbox in the
GUI, live VRAM estimate): update rule `adamw8bit` | `galore` | `apollo`
| `lomo`, orthogonal to execution — standard step vs LOMO fused-backward
(per-parameter grad hook updates in place and frees `.grad`, so the
gradient buffer is never resident; galore+lomo and apollo+lomo are
first-class). Plus CPU-offloaded activation checkpoints and fused
chunked cross-entropy (optional Liger-Kernel fused CE behind a flag,
clean fallback — Triton/Windows caveats in docs). Estimated resident
VRAM at micro-batch 1 / 12 passes, computed from parameter shapes and
asserted in tests: default **GaLore rank-128 + CPU-offload checkpoints
~5.92GB**; **galore+lomo ~3.79GB**; plain LOMO SGD ~2.76GB; resident
8-bit AdamW ~7.04GB. Full comparison table and tradeoffs (SVD refresh
cost, APOLLO estimator deviation, per-layer-only clipping in fused
mode, PCIe offload cost, small-vocab chunked-CE honesty) are in
docs/ARCHITECTURE.md §7. No throughput/speedup numbers are claimed
until measured on the target GPU.

Serving (OpenAI-compatible; without a checkpoint it honestly returns 503
for chat — no weights, no pretending):

```bash
python -m chimera1b.api_server --port 8080 [--checkpoint checkpoints/checkpoint-N.pt]
```

GGUF export unrolls shared weights to fixed 8-pass (fast) or 24-pass (deep)
layer lists, with IQ3_M/Q4_K_M quantization via llama.cpp's
`llama-quantize` when present. **Stock LM Studio / llama.cpp cannot run the
result** — the architecture is custom (`looped-chimera`), the Chimera
recurrent tensors have no stock implementation, and stock runtimes cannot
pause for Pseudo-AI tools. GGUF here is a storage + unroll format; the full
runtime is this repo's engine.

## Unified base dataset (v0.3.0)

Releases bundle a unified base training dataset so the app can train out
of the box: a `dataset/` folder with `manifest.json` (name, version,
row counts, per-file sha256, per-source license/bucket/audit counts),
`base/train.jsonl.gz` + `base/val.jsonl.gz`, `sample.jsonl`,
`DATASET_CARD.md`, and `audit_receipts.json`. Rows are
`{"prompt", "completion"}` or `{"text"}` plus `bucket`, `source`,
`license`, `verified`, and optional `image_ref`/`audio_ref` (rows train
on their text part; a missing media file never blocks training). The
dataset is too large for git, so it ships in the release assets: the
Windows zip (`..._windows-x64.zip`) contains the exe plus `dataset/`
side by side, and a standalone `..._dataset.zip` is published for
source installs. **License attribution for every bundled source is in
`dataset/DATASET_CARD.md`** — read it before redistributing. The MIT
license covers this code only: **the dataset as a whole is NOT MIT.**
NonCommercial-licensed rows are included in the bundle with their
per-row `license` field preserved, so the dataset is **not for
commercial use where NonCommercial rows are included**. The GUI shows
this notice prominently whenever the base dataset is detected.
Commercial users can tick **Exclude NonCommercial rows** in the GUI
(or set `TrainConfig(exclude_noncommercial=True)`): NC rows are
filtered out by their license field at load time, across all sources,
with the skipped count logged. NC rows are likewise filterable by the
`license` field in the files themselves.

**Auto-detection** (`chimera1b/dataset_discovery.py`), first match wins:

1. `$STANBEYOND_CHIMERA_DATASET` (dataset dir or its `manifest.json`)
2. `./dataset/`
3. `./data/base/`
4. next to the executable (`<exe dir>/dataset/`, PyInstaller bundle)
5. user data dir (`~/.stanbeyond-chimera/dataset/`; Windows
   `%LOCALAPPDATA%\STANBEYOND-Chimera\dataset\`)
6. repo-relative `dataset/` (source checkout)

The GUI shows the detected name/version/rows/size, a **Use bundled base
dataset** checkbox (on by default when detected), and a **Verify
hashes** button (sha256 vs the manifest; opt-in, never run at startup).
A missing/corrupt manifest is reported, not a crash — if
`base/train.jsonl.gz` is present the data still trains.

**Your own datasets** merge with the base set: the legacy single-file
picker plus **Add dataset...** (multi-file `.jsonl`/`.jsonl.gz`/`.txt`;
`.txt` loads as blank-line-separated paragraphs). Programmatically,
`TrainConfig(extra_dataset_paths=[...], extra_dataset_weights=[...],
base_dataset_weight=...)` sets per-file repeat weights — integer part
duplicates, fractional part is a seeded sample without replacement
(weight 2.5 on 100 rows → 250; 0.5 → 50) — and the merged records are
deterministically shuffled by `seed`. Per-source row counts are logged
at training start. `dataset_path` alone still works exactly as before.

**Shipped bundle = lawful subset; local completion = full unified.**
No-license/gated sources remain out of the shipped bundle. The GUI's
**Complete the dataset** button downloads those sources directly from
Hugging Face on your own machine and merges them with the bundled rows
into one local unified file
(`~/.stanbeyond-chimera/dataset-complete/train.jsonl.gz`, Windows under
`%LOCALAPPDATA%\STANBEYOND-Chimera\`), deduplicated (and
refusal-filtered when the dataset builder provides it), with a
completion receipt alongside. The GUI adds the completed file to your
dataset list and unchecks the bundled base set so rows are not counted
twice. Sources that fail (e.g. gated) are reported by name; the rest
still merge.

**Manifest-only sources** are listed in the manifest but *not*
redistributed in the bundle (`bundled: false`; completion sources also
carry `local_completion: true`):
`pavanmanishd/pybytecode-decompile`,
`jeweled/decompile-sft-trajectories`,
`lukas-slif/x86-64-decompilation-grpo-train`, and
`open-r1/OpenThoughts-114k-math`. The GUI lists them with a **Download**
button that fetches directly from Hugging Face into a local cache as
unified JSONL (capped at 20,000 rows; uses `huggingface_hub`/`datasets`
streaming when installed, otherwise the public HF datasets-server rows
API over stdlib `urllib` — no extra dependency required) and adds the
file to your dataset list. Their licenses are upstream's; see the
dataset card.

## Layout

```
chimera1b/
  config.py         geometry + exact computed parameter accounting
  kernels.py        chunkwise parallel kernels (WY delta, semiseparable
                    diagonal/linear-attention) + NumPy reference
  model.py          PyTorch model (nine Chimera branches, MoE, ring attention)
  tokenizer.py      byte/hex/FIM/tool-tag vocabulary, lossless round-trip
  pseudo_runtime.py calculator, BM25, e-graph, intervals, masks, executive
  decoding.py       self-speculative, DoLa contrastive, latent, MeZO
  optimizers.py     GaLore/APOLLO low-rank Adam, LOMO fused-backward
                    execution (orthogonal axes), exact VRAM accounting
  checkpointing.py  activation checkpoints: none / gpu / cpu_offload
  losses.py         fused chunked cross-entropy + optional Liger CE
  dataset_discovery.py  base-dataset auto-detection, hash verify,
                    manifest-only HF downloads (stdlib only)
  trainer.py        8GB training recipe (bf16, TBPTT, memory axes,
                    base+user dataset mixing with repeat weights)
  trainer_gui.py    Tkinter GUI (headless-safe import)
  gguf_exporter.py  unroll + GGUF writer + llama-quantize wrapper
  api_server.py     OpenAI-compatible server (stdlib only)
tests/              unittest suite; torch smoke tests skip without torch
docs/ARCHITECTURE.md  full spec, reconciled numbers, decisions/rejections
```

Standalone by design: no KeimKern imports. It may later replace the
Pseudo-AI tier there; until then it stands alone.

## License

MIT for this code. See [LICENSE](LICENSE). **The bundled dataset is
not MIT**: it includes NonCommercial-licensed rows (per-row `license`
preserved) and is not for commercial use where those rows are
included — exclude them with the GUI checkbox /
`exclude_noncommercial=True`, or filter by the `license` field.
Attribution for every source is in `dataset/DATASET_CARD.md`.


## v0.3.0 design round

Internal Pseudo-AI organs in-graph (not tools), CentralExecutive disk
exact recall (bundled + user datasets + verified completions + user
facts), editable `identity/Soul.md`/`Memory.md`/`Personality.md`, BM25
retrieval injection into the resident KV ring, code-safe translator
(English + programming languages training), and opt-in live plasticity
(Forward-Forward SuLoRA + three-factor Hebbian, base frozen). See
docs/ARCHITECTURE.md. Stored 1,096,801,433 / active 477,520,025.

Blended Chimera (3 unified pathways + JEPA), Chimera-LossSlice
(auto density-gated), automatic long-context annealing (final 10%)
and verification-grounded GRPO/RLOO RL (no critic) are implemented
in the architecture; see docs/ARCHITECTURE.md. Stored
1,096,801,433 / active 477,520,025 per text sweep.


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

## Post-v0.3.0 additions (main, unreleased, 2027-01-02)
MTP heads + trainer-loop loss, branch-dropout curriculum,
grammar-constrained decoding, lazy MediaDiT/CausalVAE/audio/
micro-refiner, AV co-generation, masked inpainting, spatial-
frequency loss, self-critique, 3D pre-pass, ToMe/DeepCache/
REPA/RoPE camera/aspect bucketing/mp4 disk streaming (ffmpeg via
imageio-ffmpeg), Dropout Forcing (arXiv:2612.49296), R-DiT
recursion (arXiv:2612.48479), dataset-distillation coreset
(arXiv:2612.43762, warmup stage only), joint main+media training
(~5.52GB computed estimate), detailed exportable training logs
with analyzer, speculative/contrastive decode strategies.
Stored 1,096,801,433 / trainable 1,087,364,201 / active
477,520,025. No trained weights; gains unmeasured.

## Latest main (2027-01-02)
Stored 1,096,801,433 / trainable 1,087,364,201 / active 477,520,025.
TNT, LaCT, In-Place TTT (on top of all existing TTT), ReZero gates,
MoR routing, GaLore2, APOLLO-Mini, stackable optimizers
(galore2+apollo_mini+lomo), automatic post-training weight editor
(task arithmetic, TIES merging, abliteration, steering, pruning,
quantization, LoRA extraction, direction discovery, eval, search).
No trained weights. Benefits unmeasured.
