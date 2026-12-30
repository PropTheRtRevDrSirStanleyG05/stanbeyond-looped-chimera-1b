# STANBEYOND Looped Chimera 1B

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
| Stored parameters | **1,084,335,907** (~1.084B — slightly over 1B, definitively under 2B) |
| Trainable parameters | 1,074,898,675 |
| Active per text sweep (1 pass through 6 blocks) | **532,257,571** (~532M) |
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
loss. Time-mixing is fully recurrent Chimera — all nine components as real
parallel branches with learned mixing: State Matrix, LIV liquid short-conv,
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
formatting instead), and any micro dry-run model — the full ~1.08B config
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

Pick a `.jsonl` dataset (`{"text": ...}` or `{"prompt": ..., "completion":
...}` per line; `"verified": true` marks execution-verified traces), set
loop passes (train at 8–16) and context (2048–4096), press Start.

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
  trainer.py        8GB training recipe (bf16, TBPTT, memory axes)
  trainer_gui.py    Tkinter GUI (headless-safe import)
  gguf_exporter.py  unroll + GGUF writer + llama-quantize wrapper
  api_server.py     OpenAI-compatible server (stdlib only)
tests/              unittest suite; torch smoke tests skip without torch
docs/ARCHITECTURE.md  full spec, reconciled numbers, decisions/rejections
```

Standalone by design: no KeimKern imports. It may later replace the
Pseudo-AI tier there; until then it stands alone.

## License

MIT. See [LICENSE](LICENSE).
