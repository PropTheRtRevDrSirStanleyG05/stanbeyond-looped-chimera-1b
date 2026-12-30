# stanbeyond-looped-chimera-1b-base v0.2.0

Unified base dataset for STANBEYOND Looped Chimera 1B (reasoning/code, reverse engineering, game dev, tutoring/math, multimodal-synthetic, plus STANBEYOND owner content).

## Licence notice (read first)

**This dataset is NOT MIT and is not licensed as a whole under any single licence.** Every row carries its own `license` field. Attribution-licensed rows (MIT / BSD / Apache-2.0 / CC-BY-4.0 / ODC-BY) are bundled with attribution below. NonCommercial rows (CC-BY-NC etc.), where present, are bundled too but are **NonCommercial-only**; they are identifiable and filterable via the per-row `license` field, and the dataset as a whole must not be used commercially where NC rows are included. The 2026-12-29 audit of all 19 candidate sources found **no NonCommercial source** among them (the two NVIDIA OpenCodeReasoning cards explicitly state commercial/non-commercial use is allowed), so this bundle currently contains no NC rows; the builder preserves NC rows under this rule if a future source is NC.

No-licence / all-rights-reserved / gated sources are **excluded from the redistributed bundle**. The shipped bundle is the lawful subset. Running the builder with `--complete-local` downloads those sources directly from Hugging Face on your own machine and merges them into your local unified file (same refusal filter and dedupe), producing the full unified dataset locally. Manifest entries for them have `bundled: false, local_completion: true`.

Total rows: **188179** (bundled build), created 2026-12-30T07:23:09Z.

## Bucket mix (actual)

| bucket | rows | % |
|---|---|---|
| reasoning_code | 59999 | 31.9% |
| reverse_engineering | 34000 | 18.1% |
| game_dev | 23494 | 12.5% |
| tutoring_math | 30000 | 15.9% |
| multimodal_synthetic | 39000 | 20.7% |
| stanbeyond | 1686 | 0.9% |

## Schema

Each row is one JSON object: `{"prompt", "completion"}` or `{"text"}`, always with `bucket`, `source`, `license`, `verified` (bool), optionally `image_ref` / `audio_ref`. `verified: true` means the repo's deterministic checker (calculator / solver / verifier) actually verified the answer; it is never set on trust. Multimodal rows use `<image>` / `<audio>` placeholders in the prompt.

**Multimodal refs caveat:** no image or audio bytes are bundled. `image_ref` / `audio_ref` are source URLs or HF path/ids (e.g. `hf://allenai/pixmo-docs/<image_id>`); fetching the media, and its licence terms at the source, are the user's responsibility.

## Sources and attribution

| source | bucket | licence | bundled | pulled | kept | refusal removed | dedupe removed | length removed |
|---|---|---|---|---|---|---|---|---|
| open-thoughts/OpenThoughts-114k | reasoning_code | apache-2.0 | yes | 34343 | 12000 | 0 | 4 | 22339 |
| nvidia/OpenCodeReasoning | reasoning_code | cc-by-4.0 | yes | 17950 | 9999 | 0 | 7945 | 5 |
| nvidia/OpenCodeReasoning-2 | reasoning_code | cc-by-4.0 | yes | 26751 | 8000 | 0 | 0 | 18751 |
| cognitivecomputations/dolphin-coder | reasoning_code | apache-2.0 | yes | 15074 | 15000 | 0 | 73 | 1 |
| m-a-p/CodeFeedback-Filtered-Instruction | reasoning_code | apache-2.0 | yes | 15042 | 15000 | 36 | 3 | 3 |
| ylfeng/ReF-Decompile-dataset | reverse_engineering | mit | yes | 20227 | 20000 | 0 | 57 | 170 |
| pavanmanishd/pybytecode-decompile | reverse_engineering | other (per-row permissive) | yes | 8180 | 8000 | 0 | 1 | 179 |
| noelo-lab/decbench-dataset | reverse_engineering | bsd-2-clause | yes | 6392 | 6000 | 0 | 2 | 390 |
| glaiveai/godot_4_docs | game_dev | apache-2.0 | yes | 3494 | 3494 | 0 | 0 | 0 |
| vishnuOI/unity-dev-instructions | game_dev | cc-by-4.0 | yes | 20417 | 20000 | 0 | 296 | 121 |
| nvidia/OpenMathInstruct-2 | tutoring_math | cc-by-4.0 | yes | 15098 | 15000 | 0 | 98 | 0 |
| project-numina/NuminaMath-CoT | tutoring_math | apache-2.0 | yes | 15057 | 15000 | 0 | 57 | 0 |
| allenai/pixmo-docs | multimodal_synthetic | odc-by | yes | 10726 | 10000 | 0 | 0 | 726 |
| allenai/pixmo-cap | multimodal_synthetic | odc-by | yes | 8000 | 8000 | 0 | 0 | 0 |
| lmms-lab-encoder/DocVQA | multimodal_synthetic | apache-2.0 | yes | 5283 | 5000 | 0 | 47 | 236 |
| openslr/librispeech_asr | multimodal_synthetic | cc-by-4.0 | yes | 8001 | 8000 | 1 | 0 | 0 |
| stanbeyond-synthetic-architecture-traces | multimodal_synthetic | MIT (generated) | yes | 8165 | 8000 | 0 | 165 | 0 |
| stanbeyond-website | stanbeyond | STANBEYOND (owner content) | yes | 977 | 766 | 0 | 211 | 0 |
| stanbeyond-looped-chimera-1b | stanbeyond | MIT | yes | 920 | 920 | 0 | 0 | 0 |
| lukas-slif/x86-64-decompilation-grpo-train | reverse_engineering | none (no license stated) | local-only | 0 | 0 | 0 | 0 | 0 |
| open-r1/OpenThoughts-114k-math | tutoring_math | none (no license stated) | local-only | 0 | 0 | 0 | 0 | 0 |
| jeweled/decompile-sft-trajectories | reverse_engineering | unknown (HTTP 401) | local-only | 0 | 0 | 0 | 0 | 0 |

Per-source notes (sampling method, licence evidence):

- **open-thoughts/OpenThoughts-114k** (attribution): conversations user/assistant; system prompt dropped
- **nvidia/OpenCodeReasoning** (attribution): rows API scan-size limit; one parquet shard, stride sample
- **nvidia/OpenCodeReasoning-2** (attribution): rows API scan-size limit; two python shards. Published question field is a '-' placeholder, so judged-correct r1_generation traces are kept as text rows when they fit the length cap
- **cognitivecomputations/dolphin-coder** (attribution): direct JSONL stream, stride sample across both files
- **m-a-p/CodeFeedback-Filtered-Instruction** (attribution): direct JSONL stream, stride sample
- **ylfeng/ReF-Decompile-dataset** (attribution): asm->C messages; tool schemas dropped; direct JSONL stream
- **pavanmanishd/pybytecode-decompile** (attribution): HF license 'other'; LICENSE file + card: every item row carries its source package licence (MIT/BSD-2-Clause/BSD-3-Clause/Apache-2.0, stdlib PSF-2.0) with evidence in items/packages.jsonl. Bundled from items/ only, per-row license preserved; CC BY-SA Stack Exchange replay rows are not in items/ and are excluded.
- **noelo-lab/decbench-dataset** (attribution): no row API (custom configs); decompiled-C function -> original source function pairs matched by function name
- **glaiveai/godot_4_docs** (attribution): all rows
- **vishnuOI/unity-dev-instructions** (attribution): direct JSONL stream, stride sample
- **nvidia/OpenMathInstruct-2** (attribution): rows API stride pages over train_1M
- **project-numina/NuminaMath-CoT** (attribution): audited as AI-MO/NuminaMath-CoT; renamed on HF to project-numina/NuminaMath-CoT (apache-2.0 confirmed)
- **allenai/pixmo-docs** (attribution): QA text only; image_ref is the HF image_id, no image bytes
- **allenai/pixmo-cap** (attribution): caption text only; image_ref is the source image_url
- **lmms-lab-encoder/DocVQA** (attribution): question/answer text only; image_ref is an HF path/id, no image bytes; validation split (5349 rows)
- **openslr/librispeech_asr** (attribution): transcript text only; audio_ref is the utterance id, no audio bytes; clean/train.100 stride pages
- **stanbeyond-synthetic-architecture-traces** (synthetic): deterministic seeded generation; verified=true only where calculate()/BuiltinSolver/BuiltinVerifier checked
- **stanbeyond-website** (owner): main text extracted from the local static export, chunked 1500-2500 chars
- **stanbeyond-looped-chimera-1b** (owner): FIM examples from this repo's chimera1b/*.py + tests/*.py
- **lukas-slif/x86-64-decompilation-grpo-train** (local_only): NO licence on card or repo: excluded from the bundle; --complete-local downloads it on the user's machine | not pulled in bundled build (pulled=0)
- **open-r1/OpenThoughts-114k-math** (local_only): exists but NO licence: excluded from the bundle; --complete-local downloads it on the user's machine | not pulled in bundled build (pulled=0)
- **jeweled/decompile-sft-trajectories** (local_only): HTTP 401 on audit (nonexistent or private): couldn't-check; excluded from the bundle; --complete-local attempts it and skips gracefully if still unreachable | not pulled in bundled build (pulled=0)

## Filtering and audit receipts

Scanned 240097 candidate rows; kept 188179; removed 37 refusal/moralizing demonstrations, 8959 exact/near duplicates (case/whitespace/punctuation-normalised prompt hash), 42921 over/under-length rows (prompt+completion cap 12000 chars). Per-source counts and up to 20 sampled removed refusal rows per source are in `audit_receipts.json` (audit evidence only, never training data).

Refusal filter design: patterns match assistant-refusal demonstrations in the completion — apology+inability openers, "I can't/cannot help/assist/comply" in refusal position, "As an AI (language model)", "I must decline", policy talk, and moralizing exhortations. It deliberately does not match code containing "cannot", math such as "cannot be divided", quoted refusals in discussion, or security write-ups. Limits: novel or non-English refusal phrasings can slip through, and a small number of legitimate apology-opening rows are lost; the receipts make both auditable.

Sampling is deterministic (seed 1337): evenly spaced offsets across each split (rows API pages / JSONL stride / parquet stride), then a seeded interleave across buckets and a 95/5 train/val split (`base/train.jsonl.gz`, `base/val.jsonl.gz`; `sample.jsonl` is 100 shuffled rows).

## Adding your own datasets

Write JSONL rows in the schema above (prompt/completion or text, plus bucket/source/license/verified) and either concatenate them with the decompressed bundle, or add a `SourceSpec` + adapter in `chimera1b/dataset_builder.py` and rebuild: `python -m chimera1b.dataset_builder build` (`--complete-local` for the full local unified file, `--only id,id` for a subset, `--scale` for smaller builds). The two OpenCodeReasoning sources need `pyarrow` at build time (their rows-API scan exceeds the datasets-server limit); everything else is stdlib-only.
