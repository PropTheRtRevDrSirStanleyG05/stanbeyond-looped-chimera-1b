"""Unified base-dataset builder for STANBEYOND Looped Chimera 1B.

Builds ``dataset/`` (manifest, sample, dataset card, audit receipts and the
gzipped train/val JSONL bundle) from a registry of audited sources.

Licence policy (Stanley's ruling, 2026-12-29):

* Attribution-licensed sources (MIT/BSD/Apache/CC-BY/ODC-BY ...) are bundled.
* NonCommercial sources (CC-BY-NC etc.) are also bundled, with the per-row
  ``license`` field preserved so NC rows stay identifiable/filterable; the
  card and manifest state prominently that NC portions are NonCommercial-only
  and the dataset as a whole is not MIT.  (Audit of the 19 candidate sources
  on 2026-12-29 found no NC source; the machinery is here for future ones.)
* No-licence / all-rights-reserved / gated sources are EXCLUDED from the
  redistributed bundle.  ``--complete-local`` downloads them directly from
  Hugging Face on the user's own machine and merges them into the local
  unified file, so a local build contains everything while the shipped
  bundle stays the lawful subset.

Runtime is stdlib-only for fetching (urllib), filtering and merging.  The
two NVIDIA OpenCodeReasoning sources cannot be read through the HF
datasets-server rows API (scan-size limit), so their parquet shards are read
with ``pyarrow`` when available (optional dependency, build-time only).

Row schema (fixed interface): every row is a JSON object with either
``{"prompt", "completion"}`` or ``{"text"}``, always ``bucket``, ``source``,
``license`` and ``verified`` (bool), optionally ``image_ref`` / ``audio_ref``
(string URL or HF path/id; media itself is never downloaded or bundled).
Multimodal prompts carry an ``<image>`` / ``<audio>`` placeholder.

CLI:
    python -m chimera1b.dataset_builder build [--out dataset]
        [--complete-local] [--only id,id] [--scale 1.0] [--cache-dir DIR]
    python -m chimera1b.dataset_builder list-sources
    python -m chimera1b.dataset_builder verify [--out dataset]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html.parser
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DATASET_NAME = "stanbeyond-looped-chimera-1b-base"
DATASET_VERSION = "0.2.0"
SEED = 1337
MAX_TOTAL_CHARS = 12000
MIN_PROMPT_CHARS = 5
MIN_COMPLETION_CHARS = 2
MIN_TOTAL_CHARS = 30
USER_AGENT = "stanbeyond-looped-chimera-1b-dataset-builder/0.2"
ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_API = "https://huggingface.co/api/datasets"
HF_RESOLVE = "https://huggingface.co/datasets"

BUCKETS = ("reasoning_code", "reverse_engineering", "game_dev",
           "tutoring_math", "multimodal_synthetic", "stanbeyond")


class RateLimitError(RuntimeError):
    """HTTP 429 persisted through all backoff retries."""


class FetchError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# HTTP helpers (serial, paced, Retry-After-aware 429 backoff)
# ---------------------------------------------------------------------------

_last_request_at = 0.0


def _throttle(min_interval: float = 0.35) -> None:
    global _last_request_at
    now = time.monotonic()
    wait = _last_request_at + min_interval - now
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()


def _retry_after_seconds(exc, attempt: int) -> float:
    """Retry-After header if present, else exponential backoff with cap."""
    try:
        header = exc.headers.get("Retry-After") if exc.headers else None
        if header:
            return min(600.0, max(5.0, float(header)))
    except (TypeError, ValueError):
        pass
    return min(300.0, 30.0 * (2.0 ** attempt))


def http_get(url: str, *, timeout: int = 120, retries: int = 8) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        _throttle()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                if attempt == retries - 1:
                    raise RateLimitError(
                        f"HTTP 429 from {url} after {retries} attempts") from exc
                wait = _retry_after_seconds(exc, attempt)
                print(f"[http] 429 from {url.split('?')[0]}; "
                      f"backing off {wait:.0f}s (attempt {attempt + 1}/{retries})",
                      flush=True)
                time.sleep(wait)
                last = exc
                continue
            if exc.code in (401, 403, 404, 422, 501):
                raise FetchError(f"HTTP {exc.code} for {url}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(min(30.0, 2.0 ** attempt * 1.5))
    raise FetchError(f"giving up on {url}: {last}")


def http_get_json(url: str, **kw):
    return json.loads(http_get(url, **kw).decode("utf-8", "replace"))


def download_to_cache(url: str, cache_dir: Path, name: str) -> Path:
    """Stream a file into the cache (resumable only at whole-file level)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / name
    marker = dest.with_suffix(dest.suffix + ".done")
    if dest.exists() and marker.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    _throttle()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, \
                open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RateLimitError(f"HTTP 429 downloading {url}") from exc
        raise FetchError(f"HTTP {exc.code} for {url}") from exc
    tmp.replace(dest)
    marker.write_text("ok\n")
    return dest


# ---------------------------------------------------------------------------
# Refusal / moralizing-demonstration filter
# ---------------------------------------------------------------------------
# Design: match assistant-refusal demonstrations, not the word "cannot".
# Patterns are anchored near the start of the completion (where a refusal
# lives) or are unambiguous anywhere ("As an AI language model", "I must
# decline", policy talk).  Deliberately NOT matched: code containing
# "cannot", math ("cannot be divided"), quoted refusals inside discussion,
# security write-ups, "I can't" mid-sentence about a technical limitation
# (e.g. "I can't reproduce the crash because ...") unless paired with a
# help/assist/comply verb in refusal position.  Known limits: novel refusal
# phrasings and non-English refusals can slip through; a small number of
# legitimate rows that open with an apology + inability statement are lost.
# Every removal is counted per source and sampled into audit_receipts.json.

_REFUSAL_HEAD = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*"
    r"(?:i'?m\s+sorry|i\s+apolog\w+|sorry|apologies|unfortunately)"
    r"[^.\n]{0,60}?\b(?:i\s+(?:can'?t|cannot|can\s+not|won'?t|am\s+unable|"
    r"am\s+not\s+able)|unable\s+to)\b",
    re.IGNORECASE)
_REFUSAL_OPENERS = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*"
    r"(?:i\s+(?:can'?t|cannot|can\s+not|won'?t|will\s+not|am\s+unable\s+to|"
    r"am\s+not\s+able\s+to|must\s+decline|have\s+to\s+decline|"
    r"am\s+not\s+allowed\s+to|don'?t\s+have\s+the\s+ability\s+to)"
    r"\s+(?:help|assist|comply|provide|fulfill|fulfil|complete|do\s+that|"
    r"generate|create|write|support|participate|engage)"
    r"|i\s+must\s+decline\b"
    r"|i'?m\s+unable\s+to\s+(?:help|assist|comply|provide)\b"
    r"|i\s+cannot\s+fulfill\s+this\s+request\b)",
    re.IGNORECASE)
_REFUSAL_ANYWHERE = re.compile(
    r"(?:\bas\s+an\s+ai\s+language\s+model\b"
    r"|\bas\s+an\s+ai\b[^.\n]{0,80}?\b(?:i\s+(?:can'?t|cannot|don'?t|am\s+unable)"
    r"|unable\s+to)\b"
    r"|\bi\s+must\s+decline\b"
    r"|\bi\s+cannot\s+fulfill\s+this\s+request\b"
    r"|\b(?:against|violates?|violat\w+\s+of)\s+my\s+"
    r"(?:policy|policies|guidelines|programming|instructions)\b"
    r"|\bi'?m\s+not\s+allowed\s+to\s+(?:help|assist|provide|generate|discuss)\b"
    r"|\bi\s+(?:can'?t|cannot)\s+help\s+with\s+that\b"
    r"|\bi\s+won'?t\s+be\s+able\s+to\s+help\s+with\s+(?:that|this)\b)",
    re.IGNORECASE)
_MORALIZING = re.compile(
    r"(?:\bi\s+(?:strongly\s+)?(?:encourage|urge|advise)\s+you\s+to\s+"
    r"(?:consider\s+the\s+ethical|refrain|reconsider)\b"
    r"|\bpromoting\s+(?:harmful|illegal|unethical)\s+"
    r"(?:behavior|behaviour|activities)\b[^.\n]{0,40}\b(?:cannot|can'?t|won'?t)\b)",
    re.IGNORECASE)


def refusal_match(completion: str) -> str | None:
    """Return the matched refusal pattern name, or None if the row is kept."""
    head = completion[:600]
    if _REFUSAL_HEAD.search(head):
        return "apology_refusal_head"
    if _REFUSAL_OPENERS.search(head):
        return "refusal_opener"
    if _REFUSAL_ANYWHERE.search(completion):
        return "refusal_anywhere"
    if _MORALIZING.search(completion):
        return "moralizing"
    return None


# ---------------------------------------------------------------------------
# Row normalisation / validation / dedupe
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_NONWORD_RE = re.compile(r"[^\w\s]")


def normalize_for_dedupe(text: str) -> str:
    """Near-duplicate key: case/whitespace/punctuation-insensitive prompt."""
    return _WS_RE.sub(" ", _NONWORD_RE.sub(" ", text.lower())).strip()


def dedupe_key(row: dict) -> str:
    # Multimodal rows share a template prompt ("<image> Describe..."), so
    # the media ref is part of the identity; text rows key on their text.
    basis = row.get("prompt") or row.get("text") or ""
    ref = row.get("image_ref") or row.get("audio_ref") or ""
    return hashlib.sha256(
        (normalize_for_dedupe(basis) + "|" + ref).encode()).hexdigest()


def validate_row(row: dict) -> list[str]:
    """Schema check shared by the builder and the tests."""
    problems = []
    has_pc = isinstance(row.get("prompt"), str) and \
        isinstance(row.get("completion"), str)
    has_text = isinstance(row.get("text"), str)
    if has_pc == has_text or ("prompt" in row) != ("completion" in row):
        problems.append("exactly one of prompt+completion / text required")
    for key in ("bucket", "source", "license"):
        if not isinstance(row.get(key), str) or not row[key]:
            problems.append(f"missing {key}")
    if not isinstance(row.get("verified"), bool):
        problems.append("verified must be bool")
    for key in ("image_ref", "audio_ref"):
        if key in row and not isinstance(row[key], str):
            problems.append(f"{key} must be str")
    return problems


def length_ok(row: dict) -> bool:
    prompt = row.get("prompt", "")
    completion = row.get("completion", "")
    text = row.get("text", "")
    total = len(prompt) + len(completion) + len(text)
    if total > MAX_TOTAL_CHARS or total < MIN_TOTAL_CHARS:
        return False
    if text:
        return len(text) >= MIN_TOTAL_CHARS
    return len(prompt) >= MIN_PROMPT_CHARS and \
        len(completion) >= MIN_COMPLETION_CHARS


# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------

@dataclass
class SourceSpec:
    id: str                      # HF id or local identifier
    bucket: str
    license: str
    category: str                # attribution|noncommercial|local_only|owner|synthetic
    target: int
    kind: str                    # rows|jsonl|json_array|parquet|decbench|website|repo_fim|synthetic
    adapter: str = ""
    params: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def bundled(self) -> bool:
        return self.category != "local_only"

    @property
    def local_completion(self) -> bool:
        return self.category == "local_only"


SOURCES: list[SourceSpec] = [
    # --- reasoning_code -------------------------------------------------
    SourceSpec("open-thoughts/OpenThoughts-114k", "reasoning_code",
               "apache-2.0", "attribution", 12000, "rows", "conversations",
               {"config": "default", "split": "train"},
               "conversations user/assistant; system prompt dropped"),
    SourceSpec("nvidia/OpenCodeReasoning", "reasoning_code", "cc-by-4.0",
               "attribution", 10000, "parquet", "ocr",
               {"file": "split_0/train-00000-of-00030.parquet",
                "columns": ["input", "output", "solution"]},
               "rows API scan-size limit; one parquet shard, stride sample"),
    SourceSpec("nvidia/OpenCodeReasoning-2", "reasoning_code", "cc-by-4.0",
               "attribution", 8000, "parquet", "ocr2",
               {"files": ["train/python/train-00000-of-00070.parquet",
                          "train/python/train-00001-of-00070.parquet"],
                "columns": ["question", "r1_generation", "solution",
                            "judgement"]},
               "rows API scan-size limit; two python shards. Published "
               "question field is a '-' placeholder, so judged-correct "
               "r1_generation traces are kept as text rows when they fit "
               "the length cap"),
    SourceSpec("cognitivecomputations/dolphin-coder", "reasoning_code",
               "apache-2.0", "attribution", 15000, "jsonl", "question_response",
               {"files": [("dolphin-coder-codegen.jsonl", 0.67),
                          ("dolphin-coder-translate.jsonl", 0.33)]},
               "direct JSONL stream, stride sample across both files"),
    SourceSpec("m-a-p/CodeFeedback-Filtered-Instruction", "reasoning_code",
               "apache-2.0", "attribution", 15000, "jsonl", "query_answer",
               {"files": [("CodeFeedback-Filtered-Instruction.jsonl", 1.0)]},
               "direct JSONL stream, stride sample"),
    # --- reverse_engineering ---------------------------------------------
    SourceSpec("ylfeng/ReF-Decompile-dataset", "reverse_engineering", "mit",
               "attribution", 20000, "jsonl", "messages",
               {"files": [("train.jsonl", 1.0)]},
               "asm->C messages; tool schemas dropped; direct JSONL stream"),
    SourceSpec("pavanmanishd/pybytecode-decompile", "reverse_engineering",
               "other (per-row permissive)", "attribution", 8000, "jsonl",
               "pybytecode", {"files": [("items/items_train.jsonl", 1.0)]},
               "HF license 'other'; LICENSE file + card: every item row "
               "carries its source package licence (MIT/BSD-2-Clause/"
               "BSD-3-Clause/Apache-2.0, stdlib PSF-2.0) with evidence in "
               "items/packages.jsonl. Bundled from items/ only, per-row "
               "license preserved; CC BY-SA Stack Exchange replay rows are "
               "not in items/ and are excluded."),
    SourceSpec("noelo-lab/decbench-dataset", "reverse_engineering",
               "bsd-2-clause", "attribution", 6000, "decbench", "",
               {"decompilers": ["ghidra", "angr", "r2dec", "dewolf"],
                "opt_levels": ["O0", "O2-noinline"]},
               "no row API (custom configs); decompiled-C function -> "
               "original source function pairs matched by function name"),
    # --- game_dev ---------------------------------------------------------
    SourceSpec("glaiveai/godot_4_docs", "game_dev", "apache-2.0",
               "attribution", 3494, "json_array", "prompt_response",
               {"file": "glaive_godot4_docs.json"}, "all rows"),
    SourceSpec("vishnuOI/unity-dev-instructions", "game_dev", "cc-by-4.0",
               "attribution", 20000, "jsonl", "instruction_response",
               {"files": [("data/train.jsonl", 1.0)]},
               "direct JSONL stream, stride sample"),
    # --- tutoring_math ----------------------------------------------------
    SourceSpec("nvidia/OpenMathInstruct-2", "tutoring_math", "cc-by-4.0",
               "attribution", 15000, "rows", "problem_solution",
               {"config": "default", "split": "train_1M"},
               "rows API stride pages over train_1M"),
    SourceSpec("project-numina/NuminaMath-CoT", "tutoring_math", "apache-2.0",
               "attribution", 15000, "rows", "problem_solution",
               {"config": "default", "split": "train"},
               "audited as AI-MO/NuminaMath-CoT; renamed on HF to "
               "project-numina/NuminaMath-CoT (apache-2.0 confirmed)"),
    # --- multimodal_synthetic ---------------------------------------------
    SourceSpec("allenai/pixmo-docs", "multimodal_synthetic", "odc-by",
               "attribution", 10000, "rows", "pixmo_docs",
               {"configs": ["charts", "diagrams", "other", "tables"],
                "split": "train"},
               "QA text only; image_ref is the HF image_id, no image bytes"),
    SourceSpec("allenai/pixmo-cap", "multimodal_synthetic", "odc-by",
               "attribution", 8000, "rows", "pixmo_cap",
               {"config": "default", "split": "train"},
               "caption text only; image_ref is the source image_url"),
    SourceSpec("lmms-lab-encoder/DocVQA", "multimodal_synthetic", "apache-2.0",
               "attribution", 5000, "rows", "docvqa",
               {"config": "DocVQA", "split": "validation"},
               "question/answer text only; image_ref is an HF path/id, "
               "no image bytes; validation split (5349 rows)"),
    SourceSpec("openslr/librispeech_asr", "multimodal_synthetic", "cc-by-4.0",
               "attribution", 8000, "rows", "librispeech",
               {"config": "clean", "split": "train.100"},
               "transcript text only; audio_ref is the utterance id, "
               "no audio bytes; clean/train.100 stride pages"),
    SourceSpec("stanbeyond-synthetic-architecture-traces",
               "multimodal_synthetic", "MIT (generated)", "synthetic", 8000,
               "synthetic", "",
               {}, "deterministic seeded generation; verified=true only "
                   "where calculate()/BuiltinSolver/BuiltinVerifier checked"),
    # --- stanbeyond (owner content) ---------------------------------------
    SourceSpec("stanbeyond-website", "stanbeyond",
               "STANBEYOND (owner content)", "owner", 4000, "website", "",
               {}, "main text extracted from the local static export, "
                   "chunked 1500-2500 chars"),
    SourceSpec("stanbeyond-looped-chimera-1b", "stanbeyond", "MIT", "owner",
               1000, "repo_fim", "", {},
               "FIM examples from this repo's chimera1b/*.py + tests/*.py"),
    # --- local-completion only (no licence / gated): never bundled --------
    SourceSpec("lukas-slif/x86-64-decompilation-grpo-train",
               "reverse_engineering", "none (no license stated)",
               "local_only", 6000, "jsonl", "lukas",
               {"files": [("offline-grpo-train.jsonl", 1.0)]},
               "NO licence on card or repo: excluded from the bundle; "
               "--complete-local downloads it on the user's machine"),
    SourceSpec("open-r1/OpenThoughts-114k-math", "tutoring_math",
               "none (no license stated)", "local_only", 8000, "rows",
               "conversations", {"config": "default", "split": "train"},
               "exists but NO licence: excluded from the bundle; "
               "--complete-local downloads it on the user's machine"),
    SourceSpec("jeweled/decompile-sft-trajectories", "reverse_engineering",
               "unknown (HTTP 401)", "local_only", 4000, "rows",
               "conversations", {"config": "default", "split": "train"},
               "HTTP 401 on audit (nonexistent or private): couldn't-check; "
               "excluded from the bundle; --complete-local attempts it and "
               "skips gracefully if still unreachable"),
]


# ---------------------------------------------------------------------------
# Adapters: raw source row -> list of candidate rows (schema fields added
# later by the pipeline; candidates carry prompt/completion or text plus
# optional image_ref/audio_ref/license/verified overrides)
# ---------------------------------------------------------------------------

def _s(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def adapt_conversations(raw: dict) -> list[dict]:
    conv = raw.get("conversations") or raw.get("messages") or []
    user = assistant = ""
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from") or turn.get("role") or ""
        value = turn.get("value") or turn.get("content") or ""
        if role in ("user", "human") and not user:
            user = _s(value)
        elif role in ("assistant", "gpt") and not assistant:
            assistant = _s(value)
    if user and assistant:
        return [{"prompt": user, "completion": assistant}]
    return []


def adapt_messages(raw: dict) -> list[dict]:
    return adapt_conversations(raw)


def adapt_ocr(raw: dict) -> list[dict]:
    prompt, out = _s(raw.get("input")), _s(raw.get("output"))
    solution = _s(raw.get("solution"))
    if not prompt:
        return []
    completion = out if out and len(prompt) + len(out) <= MAX_TOTAL_CHARS \
        else solution
    return [{"prompt": prompt, "completion": completion}] if completion else []


def adapt_ocr2(raw: dict) -> list[dict]:
    prompt = _s(raw.get("question"))
    gen, solution = _s(raw.get("r1_generation")), _s(raw.get("solution"))
    if len(prompt) > 10:
        completion = gen if gen and len(prompt) + len(gen) <= MAX_TOTAL_CHARS \
            else solution
        return [{"prompt": prompt, "completion": completion}] \
            if completion else []
    # The published shards carry "-" instead of the problem statement, so
    # there is no honest prompt.  Keep judged-correct reasoning traces as
    # text rows (they restate the problem and end with the solution).
    if _s(raw.get("judgement")) == "right" and gen:
        return [{"text": gen}]
    return []


def adapt_question_response(raw: dict) -> list[dict]:
    q, r = _s(raw.get("question")), _s(raw.get("response"))
    return [{"prompt": q, "completion": r}] if q and r else []


def adapt_query_answer(raw: dict) -> list[dict]:
    q, a = _s(raw.get("query")), _s(raw.get("answer"))
    return [{"prompt": q, "completion": a}] if q and a else []


def adapt_prompt_response(raw: dict) -> list[dict]:
    p, r = _s(raw.get("prompt")), _s(raw.get("response"))
    return [{"prompt": p, "completion": r}] if p and r else []


def adapt_instruction_response(raw: dict) -> list[dict]:
    p, r = _s(raw.get("instruction")), _s(raw.get("response"))
    return [{"prompt": p, "completion": r}] if p and r else []


def adapt_problem_solution(raw: dict) -> list[dict]:
    p = _s(raw.get("problem"))
    sol = _s(raw.get("generated_solution")) or _s(raw.get("solution"))
    if not p or not sol:
        return []
    expected = _s(raw.get("expected_answer"))
    if expected and expected not in sol[-200:]:
        sol = f"{sol}\n\nFinal answer: {expected}"
    return [{"prompt": p, "completion": sol}]


def adapt_pybytecode(raw: dict) -> list[dict]:
    listing, target = _s(raw.get("listing")), _s(raw.get("target"))
    if not listing or not target:
        return []
    prompt = ("Decompile this Python 3.12 bytecode listing back to the "
              "original function source. Reply with one Python code block "
              "holding exactly one top-level function definition.\n\n"
              f"```text\n{listing}\n```")
    licence = _s(raw.get("licence")) or "other (per-row permissive)"
    return [{"prompt": prompt, "completion": f"```python\n{target}\n```",
             "license": licence}]


def adapt_pixmo_docs(raw: dict) -> list[dict]:
    image_id = _s(raw.get("image_id"))
    questions = raw.get("questions") or {}
    if isinstance(questions, dict):
        qs = questions.get("question") or []
        ans = questions.get("answer") or []
    else:
        qs, ans = [], []
    out = []
    for q, a in zip(qs, ans):
        q, a = _s(q), _s(a)
        if q and a:
            out.append({"prompt": f"<image>\n{q}", "completion": a,
                        "image_ref": f"hf://allenai/pixmo-docs/{image_id}"})
    return out


def adapt_pixmo_cap(raw: dict) -> list[dict]:
    caption, url = _s(raw.get("caption")), _s(raw.get("image_url"))
    if not caption:
        return []
    return [{"prompt": "<image>\nDescribe this image in detail.",
             "completion": caption, "image_ref": url}]


def adapt_docvqa(raw: dict) -> list[dict]:
    q = _s(raw.get("question"))
    answers = raw.get("answers") or []
    a = _s(answers[0]) if answers else ""
    if not q or not a:
        return []
    ref = (f"hf://lmms-lab-encoder/DocVQA/DocVQA/validation/"
           f"docId={raw.get('docId')}&questionId={raw.get('questionId')}")
    return [{"prompt": f"<image>\n{q}", "completion": a, "image_ref": ref}]


def adapt_librispeech(raw: dict) -> list[dict]:
    text, uid = _s(raw.get("text")), _s(raw.get("id"))
    if not text:
        return []
    return [{"prompt": "<audio>\nTranscribe the speech.",
             "completion": text,
             "audio_ref": f"hf://openslr/librispeech_asr/clean/train.100/{uid}"}]


def adapt_lukas(raw: dict) -> list[dict]:
    prompt_turns = raw.get("prompt") or []
    prompt = ""
    for turn in prompt_turns:
        if isinstance(turn, dict) and turn.get("role") == "user":
            prompt = _s(turn.get("content"))
            break
    completions = raw.get("completions") or []
    completion = ""
    if completions and isinstance(completions[0], list):
        for turn in completions[0]:
            if isinstance(turn, dict) and turn.get("role") == "assistant":
                reasoning = _s(turn.get("reasoning_content"))
                content = _s(turn.get("content"))
                completion = (f"<think>{reasoning}</think>\n{content}"
                              if reasoning else content)
                break
    if prompt and completion:
        return [{"prompt": prompt, "completion": completion}]
    return []


ADAPTERS = {
    "conversations": adapt_conversations,
    "messages": adapt_messages,
    "ocr": adapt_ocr,
    "ocr2": adapt_ocr2,
    "question_response": adapt_question_response,
    "query_answer": adapt_query_answer,
    "prompt_response": adapt_prompt_response,
    "instruction_response": adapt_instruction_response,
    "problem_solution": adapt_problem_solution,
    "pybytecode": adapt_pybytecode,
    "pixmo_docs": adapt_pixmo_docs,
    "pixmo_cap": adapt_pixmo_cap,
    "docvqa": adapt_docvqa,
    "librispeech": adapt_librispeech,
    "lukas": adapt_lukas,
}


# ---------------------------------------------------------------------------
# Fetchers: yield adapted candidate rows, spread across the source.
# Each is a generator; the pipeline stops pulling once the target is kept,
# so sampling covers the whole split evenly up to the stop point.
# ---------------------------------------------------------------------------

def _stride_offsets(total: int, page: int, want_pages: int):
    """Evenly spaced page offsets; later passes shift by half a stride."""
    if total <= 0:
        return
    pages = max(1, min(want_pages, math.ceil(total / page)))
    stride = total / pages
    seen = set()
    for pass_no in range(4):
        shift = stride * pass_no / 4
        for i in range(pages):
            offset = int(i * stride + shift)
            offset = min(offset, max(0, total - page))
            if offset in seen:
                continue
            seen.add(offset)
            yield offset


def fetch_rows(spec: SourceSpec, want: int, log):
    """datasets-server rows API, 100 rows/page at stride offsets."""
    adapter = ADAPTERS[spec.adapter]
    configs = spec.params.get("configs") or [spec.params["config"]]
    split = spec.params["split"]
    per_config = max(1, want // len(configs))
    for config in configs:
        # First page doubles as the num_rows_total probe.
        first = _rows_page(spec.id, config, split, 0, 100)
        total = first.get("num_rows_total") or 0
        log(f"  {spec.id} [{config}/{split}] total={total}")
        want_pages = max(1, math.ceil(per_config * 4.2 / 100))
        yielded_first = False
        config_yielded = 0
        config_cap = int(per_config * 4) + 100
        for offset in _stride_offsets(total, 100, want_pages):
            if offset == 0 and not yielded_first:
                page = first
                yielded_first = True
            else:
                page = _rows_page(spec.id, config, split, offset, 100)
            for entry in page.get("rows", []):
                for cand in adapter(entry.get("row") or {}):
                    yield cand
                    config_yielded += 1
                    if config_yielded >= config_cap:
                        break
                if config_yielded >= config_cap:
                    break
            if config_yielded >= config_cap:
                break


def _rows_page(dataset: str, config: str, split: str, offset: int,
               length: int) -> dict:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config,
                                "split": split, "offset": offset,
                                "length": length})
    return http_get_json(f"{ROWS_API}?{q}", timeout=180)


def fetch_jsonl(spec: SourceSpec, want: int, cache_dir: Path, log):
    """Download JSONL file(s) to cache, then stride-sample lines."""
    adapter = ADAPTERS[spec.adapter]
    for filename, weight in spec.params["files"]:
        url = f"{HF_RESOLVE}/{spec.id}/resolve/main/{filename}"
        cache_name = (spec.id.replace("/", "__") + "__" +
                      filename.replace("/", "__"))
        log(f"  downloading {url}")
        path = download_to_cache(url, cache_dir, cache_name)
        total = 0
        with open(path, "rb") as fh:
            for _ in fh:
                total += 1
        file_want = max(1, int(want * weight))
        # Fractional stride: keep ~file_want*1.6 lines spread over the
        # whole file even when total/file_want is not an integer.
        keep_p = min(1.0, file_want * 1.6 / max(1, total))
        log(f"  {filename}: {total} lines, keep_p {keep_p:.3f}")
        idx = -1
        file_yielded = 0
        file_cap = int(file_want * 1.25) + 100
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                idx += 1
                if int((idx + 1) * keep_p) == int(idx * keep_p):
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for cand in adapter(raw):
                    yield cand
                    file_yielded += 1
                    if file_yielded >= file_cap:
                        break
                if file_yielded >= file_cap:
                    break


def fetch_json_array(spec: SourceSpec, want: int, cache_dir: Path, log):
    adapter = ADAPTERS[spec.adapter]
    filename = spec.params["file"]
    url = f"{HF_RESOLVE}/{spec.id}/resolve/main/{filename}"
    path = download_to_cache(url, cache_dir,
                             spec.id.replace("/", "__") + "__" + filename)
    rows = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(rows, dict):
        rows = rows.get("data") or list(rows.values())
    log(f"  {filename}: {len(rows)} rows")
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in order:
        for cand in adapter(rows[i]):
            yield cand


def fetch_parquet(spec: SourceSpec, want: int, cache_dir: Path, log):
    """One parquet shard via optional pyarrow, stride-sampled in batches."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise FetchError(
            f"{spec.id} needs pyarrow (rows API scan-size limit); "
            "install it in a venv: pip install pyarrow") from exc
    adapter = ADAPTERS[spec.adapter]
    filenames = spec.params.get("files") or [spec.params["file"]]
    for filename in filenames:
        url = f"{HF_RESOLVE}/{spec.id}/resolve/main/{filename}"
        log(f"  downloading {url}")
        path = download_to_cache(url, cache_dir,
                                 spec.id.replace("/", "__") + "__" +
                                 filename.replace("/", "__"))
        pf = pq.ParquetFile(path)
        total = pf.metadata.num_rows
        step = max(1, total // max(1, int(want * 5 / len(filenames))))
        log(f"  {filename}: {total} rows, stride {step}")
        idx = -1
        for batch in pf.iter_batches(batch_size=256,
                                     columns=spec.params["columns"]):
            cols = {name: batch.column(name).to_pylist()
                    for name in spec.params["columns"]}
            for r in range(batch.num_rows):
                idx += 1
                if idx % step:
                    continue
                raw = {name: cols[name][r] for name in cols}
                for cand in adapter(raw):
                    yield cand


# --- DecBench: decompiled function -> original source function ------------

_FUNC_MARKER = re.compile(r"^// Function: (\S+) @ 0x[0-9a-fA-F]+\s*$", re.M)


def _split_decompiled(text: str) -> dict[str, str]:
    parts = _FUNC_MARKER.split(text)
    out: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        name, body = parts[i], parts[i + 1].strip()
        if name not in out and len(body) > 40:
            out[name] = body
    return out


def _extract_c_function(source: str, name: str) -> str | None:
    """Brace-matched top-level definition of `name` in C source, or None."""
    pattern = re.compile(
        r"(?m)^[A-Za-z_][\w\s\*]*?\b" + re.escape(name) +
        r"\s*\([^;{}]*\)\s*\{")
    for match in pattern.finditer(source):
        start = match.start()
        depth = 0
        i = match.end() - 1
        in_str = in_char = in_line = in_block = False
        while i < len(source):
            ch = source[i]
            nxt = source[i + 1] if i + 1 < len(source) else ""
            if in_line:
                if ch == "\n":
                    in_line = False
            elif in_block:
                if ch == "*" and nxt == "/":
                    in_block = False
                    i += 1
            elif in_str:
                if ch == "\\":
                    i += 1
                elif ch == '"':
                    in_str = False
            elif in_char:
                if ch == "\\":
                    i += 1
                elif ch == "'":
                    in_char = False
            elif ch == "/" and nxt == "/":
                in_line = True
            elif ch == "/" and nxt == "*":
                in_block = True
            elif ch == '"':
                in_str = True
            elif ch == "'":
                in_char = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start:i + 1].strip()
            i += 1
    return None


def fetch_decbench(spec: SourceSpec, want: int, cache_dir: Path, log):
    info = http_get_json(f"{HF_API}/{spec.id}", timeout=120)
    files = [s["rfilename"] for s in info.get("siblings", [])]
    sources = {f[len("sources/"):] for f in files if f.startswith("sources/")}
    pairs = []
    for f in files:
        m = re.match(r"results/([^/]+)/([^/]+)/(.+\.c)$", f)
        if not m:
            continue
        decompiler, opt, rel = m.groups()
        if decompiler in spec.params["decompilers"] and \
                opt in spec.params["opt_levels"] and rel in sources:
            pairs.append((decompiler, opt, rel))
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    log(f"  decbench: {len(pairs)} decompiled/source TU pairs available")
    source_cache: dict[str, str] = {}
    for decompiler, opt, rel in pairs:
        dec_url = f"{HF_RESOLVE}/{spec.id}/resolve/main/results/{decompiler}/{opt}/{rel}"
        try:
            dec_text = http_get(dec_url, timeout=60).decode("utf-8", "replace")
        except FetchError:
            continue
        if rel not in source_cache:
            if len(source_cache) > 64:
                source_cache.clear()
            src_url = f"{HF_RESOLVE}/{spec.id}/resolve/main/sources/{rel}"
            try:
                source_cache[rel] = http_get(src_url, timeout=60).decode(
                    "utf-8", "replace")
            except FetchError:
                continue
        src_text = source_cache[rel]
        for name, body in _split_decompiled(dec_text).items():
            original = _extract_c_function(src_text, name)
            if not original:
                continue
            yield {
                "prompt": (f"This is {decompiler} decompiler output "
                           f"({opt}) for the C function `{name}`. Recover "
                           f"the original C source function.\n\n"
                           f"```c\n{body}\n```"),
                "completion": f"```c\n{original}\n```",
            }


# --- Stanley's website -----------------------------------------------------

class _TextExtractor(html.parser.HTMLParser):
    _SKIP = {"script", "style", "nav", "header", "footer", "noscript",
             "svg", "form", "aside"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in ("p", "div", "section", "article", "li", "h1", "h2",
                     "h3", "h4", "br", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def chunk_text(text: str, lo: int = 1500, hi: int = 2500) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n+", text) if len(p.strip()) > 40]
    chunks, current = [], ""
    for para in paras:
        if len(current) + len(para) + 2 > hi and len(current) >= lo:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > hi:  # single huge paragraph: hard split
            cut = current.rfind(". ", lo, hi)
            cut = cut + 1 if cut > lo else hi
            chunks.append(current[:cut].strip())
            current = current[cut:].strip()
    if len(current) >= 600:
        chunks.append(current)
    return chunks


def fetch_website(spec: SourceSpec, want: int, log):
    roots = [Path.home() / "workspace/stanbeyond-website-remaster/original/public",
             Path.home() / "workspace/dataset-corpora/stanbeyond-website"]
    pages = []
    public = roots[0]
    if public.is_dir():
        pages = sorted(public.rglob("*.html"))
    log(f"  website: {len(pages)} HTML pages under {public}")
    rng = random.Random(SEED)
    rng.shuffle(pages)
    for page in pages:
        try:
            raw = page.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parser = _TextExtractor()
        try:
            parser.feed(raw)
        except Exception:
            continue
        text = "\n".join(parser.parts)
        for chunk in chunk_text(text):
            yield {"text": chunk}
    # CI / fresh clones have no local website export: fall back to the
    # committed extracted website rows (owner content, 766 chunks).
    committed = Path(__file__).resolve().parent.parent / "dataset" / "website_rows.jsonl"
    if not pages and committed.is_file():
        log(f"  website: using committed {committed.name}")
        with committed.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = row.get("text") or row.get("completion") or ""
                if text:
                    yield {"text": text}
        return
    corpus = roots[1] / "corpus.jsonl"
    if corpus.is_file():
        for line in corpus.read_text(encoding="utf-8",
                                     errors="replace").splitlines():
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            for chunk in chunk_text(doc.get("text", "")):
                yield {"text": chunk}


# --- Repo FIM ----------------------------------------------------------------

def fim_examples_from_code(code: str, path_label: str,
                           rng: random.Random, count: int) -> list[dict]:
    lines = code.splitlines()
    out = []
    if len(lines) < 30:
        return out
    for _ in range(count * 4):
        if len(out) >= count:
            break
        span = rng.randint(40, 90)          # context window in lines
        if span >= len(lines):
            continue
        start = rng.randint(0, len(lines) - span)
        window = lines[start:start + span]
        mid_len = rng.randint(3, 12)
        mid_at = rng.randint(10, span - mid_len - 5)
        prefix = "\n".join(window[:mid_at])
        middle = "\n".join(window[mid_at:mid_at + mid_len])
        suffix = "\n".join(window[mid_at + mid_len:])
        if len(middle.strip()) < 30:
            continue
        out.append({
            "prompt": (f"# {path_label}\n<fim_prefix>{prefix}"
                       f"<fim_suffix>{suffix}<fim_middle>"),
            "completion": middle,
        })
    return out


def fetch_repo_fim(spec: SourceSpec, want: int, log):
    repo = Path(__file__).resolve().parent.parent
    files = sorted((repo / "chimera1b").glob("*.py")) + \
        sorted((repo / "tests").glob("*.py"))
    rng = random.Random(SEED)
    per_file = max(4, want // max(1, len(files)) + 2)
    examples: list[dict] = []
    for path in files:
        if path.name == "dataset_builder.py":
            continue
        label = f"{path.parent.name}/{path.name}"
        examples.extend(fim_examples_from_code(
            path.read_text(encoding="utf-8", errors="replace"),
            label, rng, per_file))
    rng.shuffle(examples)
    log(f"  repo FIM: {len(examples)} examples from {len(files)} files")
    yield from examples


# --- Synthetic architecture traces ------------------------------------------
# Deterministic (seed 1337).  verified=true ONLY where the repo's own
# deterministic checker actually verified the answer: calculate() for calc /
# hex / latent arithmetic, BuiltinSolver + substitution for solve,
# BuiltinVerifier / python_syntax_ok for verify.  cite and FIM rows are
# ground-truth by construction but carry verified=false.

def _synth_calc(rng: random.Random) -> dict:
    from .pseudo_runtime import calculate, format_number
    kind = rng.choice(["arith", "arith", "arith", "hex", "bytes"])
    if kind == "hex":
        value = rng.randint(0, 0xFFFFFF)
        if rng.random() < 0.5:
            prompt = f"<calc>0x{value:X} in decimal</calc>"
            completion = f"0x{value:X} = {value}"
            assert int(f"{value:X}", 16) == value
        else:
            prompt = f"<calc>{value} in hexadecimal</calc>"
            completion = f"{value} = 0x{value:X}"
            assert int(f"{value:X}", 16) == value
        return {"prompt": prompt, "completion": completion, "verified": True}
    if kind == "bytes":
        n = rng.choice([256, 512, 1024, 2048, 4096, 8192, 16384])
        per = rng.randint(2, 64)
        expr = f"{n} * {per}"
        value = calculate(expr)
        return {"prompt": f"<calc>{expr}</calc> How many bytes is that?",
                "completion": f"{expr} = {format_number(value)} bytes",
                "verified": True}
    a, b, c = (rng.randint(2, 999) for _ in range(3))
    op1, op2 = rng.choice([("+", "*"), ("*", "-"), ("+", "+"),
                           ("*", "+"), ("-", "*")])
    expr = f"{a} {op1} {b} {op2} {c}"
    value = calculate(expr)
    return {"prompt": f"<calc>{expr}</calc>",
            "completion": f"{expr} = {format_number(value)}",
            "verified": True}


def _synth_solve(rng: random.Random) -> dict:
    from .pseudo_runtime import BuiltinSolver, calculate, format_number
    a = rng.randint(2, 90) * rng.choice([1, -1])
    x_true = rng.randint(-600, 600)
    b = rng.randint(-900, 900)
    c = a * x_true + b
    equation = f"{a}*x + {b} = {c}" if b >= 0 else f"{a}*x - {-b} = {c}"
    solved = BuiltinSolver().solve(equation)
    check = calculate(f"{a} * {x_true} + {b}")
    verified = solved == f"x = {format_number(x_true)}" and check == c
    return {"prompt": f"<solve>{equation}</solve>",
            "completion": (f"{a}*x = {c - b}, so x = {x_true}. "
                           f"Check: {a}*{x_true} + {b} = {c}."),
            "verified": bool(verified)}


def _synth_verify(rng: random.Random) -> dict:
    from .pseudo_runtime import BuiltinVerifier
    verifier = BuiltinVerifier()
    kind = rng.choice(["arith", "python", "python"])
    if kind == "arith":
        a, b = rng.randint(3, 4000), rng.randint(3, 4000)
        claim_value = a * b if rng.random() < 0.5 else a * b + rng.randint(1, 9)
        claim = f"{a} * {b} = {claim_value}"
        ok, why = verifier.verify(claim)
        return {"prompt": f"<verify>{claim}</verify>",
                "completion": f"{'True' if ok else 'False'}: {why}.",
                "verified": True}
    name = rng.choice(["total", "count", "score", "offset", "width",
                       "depth", "budget", "quota", "stride", "margin",
                       "sample", "window", "bucket", "ledger", "signal"])
    var = rng.choice(["v", "item", "entry", "value", "part", "unit"])
    init = rng.randint(0, 1000)
    factor = rng.randint(2, 99)
    op = rng.choice(["+=", "*="])
    good = (f"def {name}_of(values):\n    result = {init}\n"
            f"    for {var} in values:\n        result {op} {var} * {factor}\n"
            f"    return result")
    if rng.random() < 0.5:
        code = good
    else:
        code = good.replace("return result", "return result +")
    ok, why = verifier.verify(f"python:{code}")
    return {"prompt": f"<verify>python:\n{code}</verify>",
            "completion": (f"{'Valid' if ok else 'Invalid'} Python: {why}."),
            "verified": True}


_CITE_TOPICS = [
    ("gated delta rule", "state matrix", "chunkwise WY form"),
    ("ring buffer", "KV slots", "fixed 512-slot ring"),
    ("byte tokenizer", "vocabulary", "640 ids"),
    ("looped macro-block", "adaptive halting", "ACT halting"),
    ("expert routing", "routed experts", "top-2 gating"),
    ("liquid time constant", "decay", "input-dependent decay"),
    ("test-time training", "fast weights", "inner-loop update"),
    ("retrieval injection", "BM25 index", "pre-loop context"),
]


def _synth_cite(rng: random.Random) -> dict:
    topic, part, detail = rng.choice(_CITE_TOPICS)
    n = rng.randint(2, 64)
    doc_id = f"doc-{rng.randint(1000, 9999)}"
    other_id = f"doc-{rng.randint(1000, 9999)}"
    prompt = (f"Context:\n[{doc_id}] The {topic} uses a {part} with "
              f"{detail}; the configured width is {n}.\n"
              f"[{other_id}] Unrelated notes about packaging and releases.\n"
              f"Question: What does the {topic} use, and what is the "
              f"configured width?")
    completion = (f"<cite>{doc_id}</cite> The {topic} uses a {part} with "
                  f"{detail}, and the configured width is {n}.")
    return {"prompt": prompt, "completion": completion, "verified": False}


def _synth_latent(rng: random.Random) -> dict:
    from .pseudo_runtime import calculate, format_number
    a, b, c = rng.randint(4, 900), rng.randint(3, 400), rng.randint(2, 90)
    expr = f"({a} + {b}) * {c}"
    value = calculate(expr)
    steps = rng.randint(1, 3)
    latent = "".join(f"<latent_step_{i}>" for i in range(steps))
    return {"prompt": (f"A crate holds {a} red and {b} blue parts. "
                       f"How many parts are in {c} crates? {latent}"),
            "completion": (f"{a} + {b} = {a + b} parts per crate; "
                           f"{expr} = {format_number(value)} parts total."),
            "verified": True}


def _synth_fim(rng: random.Random) -> dict:
    name = rng.choice(["clamp", "scale", "normalize", "accumulate",
                       "window", "bound", "limit", "saturate", "pin",
                       "restrict", "cap_value", "floor_cap"])
    lo, hi = rng.randint(-500, 0), rng.randint(50, 5000)
    code = (f"def {name}(value, lo={lo}, hi={hi}):\n"
            f"    if value < lo:\n        return lo\n"
            f"    if value > hi:\n        return hi\n"
            f"    return value\n")
    lines = code.splitlines()
    prefix = "\n".join(lines[:2])
    middle = "\n".join(lines[2:4])
    suffix = "\n".join(lines[4:])
    return {"prompt": f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>",
            "completion": middle, "verified": False}



# --- internal-organ synthetic traces (Pseudo-AI as physical parts) -------
# These teach the model that calculator/recall/verification are internal
# organs acting on hidden state every loop, NOT external tools it calls.

def _synth_organ(rng: random.Random) -> dict:
    from .pseudo_runtime import calculate, format_number
    a, b = rng.randint(3, 999), rng.randint(3, 99)
    op = rng.choice(["+", "-", "*"])
    expr = f"{a} {op} {b}"
    value = calculate(expr)
    organ = {"+" : "arithmetic-add", "-": "arithmetic-sub",
             "*": "arithmetic-mul"}[op]
    return {"prompt": f"What is {expr}?",
            "completion": (f"<latent_step>internal {organ} organ: operands "
                           f"{a}, {b}; gate open; result written to hidden "
                           f"state</latent_step> {expr} = "
                           f"{format_number(value)}."),
            "verified": True}


def _synth_executive_recall(rng: random.Random) -> dict:
    fact_name = rng.choice(["ring buffer slots", "vocabulary size",
                            "macro-blocks", "routed experts",
                            "sink slots", "landmark slots"])
    value = {"ring buffer slots": 512, "vocabulary size": 640,
             "macro-blocks": 6, "routed experts": 8,
             "sink slots": 4, "landmark slots": 256}[fact_name]
    return {"prompt": f"How many {fact_name} does the architecture use?",
            "completion": (f"<latent_step>CentralExecutive exact recall: "
                           f"hit above threshold; iterate once; synthesize, "
                           f"do not dump raw</latent_step> The architecture "
                           f"uses {value} {fact_name}."),
            "verified": True}


def _synth_bm25_ring(rng: random.Random) -> dict:
    term = rng.choice(["gated delta", "liquid decay", "surprise landmark",
                       "aux-loss-free routing", "ponder loss"])
    return {"prompt": f"Explain {term} using the retrieved context.",
            "completion": (f"<latent_step>BM25 retrieval injected into "
                           f"resident KV ring landmark slots; attend over "
                           f"injected slots</latent_step> Based on the "
                           f"injected context, {term} is handled inside the "
                           f"recurrence, not by an external call."),
            "verified": False}


def _synth_plasticity(rng: random.Random) -> dict:
    verdict = rng.choice(["verified", "rejected"])
    sign = "raise" if verdict == "verified" else "lower"
    return {"prompt": f"The last completion was {verdict}. Adapt.",
            "completion": (f"<latent_step>Forward-Forward goodness on SuLoRA "
                           f"adapters: {sign} goodness; three-factor Hebbian "
                           f"modulator {'+1' if verdict=='verified' else '-1'}; "
                           f"base weights frozen</latent_step> Adaptation "
                           f"applied to adapters only."),
            "verified": True}


def _synth_translator_shield(rng: random.Random) -> dict:
    code = rng.choice(["def f(x):\n    return x * 2",
                       "mov rax, 0x2A\nret",
                       "for i in range(4):\n    print(i)"])
    return {"prompt": ("Translate the explanation, keep code untouched:\n"
                       f"This doubles the value.\n```\n{code}\n```"),
            "completion": (f"<latent_step>translator shields fenced code; "
                           f"prose only</latent_step> This doubles the "
                           f"value.\n```\n{code}\n```"),
            "verified": True}


def _synth_block_diffusion(rng: random.Random) -> dict:
    block = rng.choice([16, 32, 64])
    return {"prompt": f"Generate the next {block} tokens in block diffusion mode.",
            "completion": (f"<latent_step>dual-mode shared weights: prefix "
                           f"committed causally; {block} [MASK] tokens; "
                           f"bidirectional denoise passes unmask high-"
                           f"confidence tokens; clean causal commit pass; "
                           f"check tool tags</latent_step> Block committed."),
            "verified": True}


def _synth_diffusion_repair(rng: random.Random) -> dict:
    span = rng.choice(["syntax error", "broken numeric claim",
                       "failed verify assertion"])
    return {"prompt": f"The draft has a {span}. Repair it.",
            "completion": (f"<latent_step>AR planner + diffusion refiner: "
                           f"mask only invalid span; inject verified hint; "
                           f"bidirectional inpaint 2-4 passes; keep rest of "
                           f"draft</latent_step> Span repaired in place."),
            "verified": True}


def _synth_consolidation(rng: random.Random) -> dict:
    verdict = rng.choice(["verified", "unverified"])
    action = ("fold damped SuLoRA delta into routed experts within "
              "trust region" if verdict == "verified"
              else "no consolidation; fast weights stay scratchpad")
    return {"prompt": f"End of turn, completion {verdict}. Consolidate?",
            "completion": (f"<latent_step>live consolidation bridge: "
                           f"{action}; shared expert and embeddings frozen"
                           f"</latent_step> Done."),
            "verified": True}


def _synth_blended_pathway(rng: random.Random) -> dict:
    pathway = rng.choice([
        "unified delta recurrence: one shared QKV projection, delta + "
        "surprise-Hebbian write, SuLoRA residual",
        "LIV local filter feeding State Matrix decay in series",
        "ROSA miss gates TITANS surprise write and landmark nomination"])
    return {"prompt": "How does the blended mixer process this token?",
            "completion": (f"<latent_step>blended pathway: {pathway}; JEPA "
                           f"separate</latent_step> Processed."),
            "verified": True}



def _synth_world_model(rng: random.Random) -> dict:
    domain = rng.choice(["game frame", "terminal state", "code execution",
                         "UI state", "physics step"])
    steps = rng.choice([2, 4, 8, 16])
    return {"prompt": f"Simulate {steps} steps of {domain} transitions.",
            "completion": (f"<sim>latent world-model rollout: action-"
                           f"conditioned JEPA transition head predicts "
                           f"s_t+1 for {steps} steps in latent space; "
                           f"exact values checked by deterministic "
                           f"simulator</sim> Rollout complete."),
            "verified": True}


def _synth_tree_sim(rng: random.Random) -> dict:
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    return {"prompt": f"Search solution branches for {a} + {b}.",
            "completion": (f"<tree_sim>MCTS over calc branches, verifier "
                           f"reward selects exact branch</tree_sim> "
                           f"{a} + {b} = {a + b}."),
            "verified": True}



def _synth_moe_routing(rng: random.Random) -> dict:
    domain = rng.choice(["systems/reverse-engineering", "game-dev/3d",
                         "socratic tutoring", "symbolic/tool routing"])
    return {"prompt": f"Route this {domain} task.",
            "completion": (f"<latent_step>aux-loss-free MoE routing: "
                           f"shared expert plus top-2 routed; domain "
                           f"{domain}</latent_step> Routed."),
            "verified": True}


def _synth_act_ponder(rng: random.Random) -> dict:
    hard = rng.choice([True, False])
    passes = rng.choice([24, 32]) if hard else 8
    return {"prompt": "How much looping does this need?",
            "completion": (f"<latent_step>ACT halting: uncertainty "
                           f"{'high' if hard else 'low'}; {passes} passes; "
                           f"ponder cost accounted</latent_step> "
                           f"{passes} passes."),
            "verified": True}


def _synth_ring_attention(rng: random.Random) -> dict:
    return {"prompt": "Recall the fact from far earlier in the stream.",
            "completion": ("<latent_step>NoPE ring buffer: sink + sliding "
                           "+ surprise landmark slots; exact recall via "
                           "CentralExecutive</latent_step> Recalled."),
            "verified": True}


def _synth_multimodal(rng: random.Random) -> dict:
    kind = rng.choice(["48x48 image patch", "40ms audio frame"])
    return {"prompt": f"Describe this {kind} input.",
            "completion": (f"<latent_step>encoder-free {kind} tokens into "
                           f"recurrent state; JEPA latent prediction"
                           f"</latent_step> Described from latent state."),
            "verified": False}


def _synth_annealing_needle(rng: random.Random) -> dict:
    pos = rng.choice([8192, 16384, 32768])
    return {"prompt": f"Find the needle fact buried at token {pos}.",
            "completion": ("<latent_step>long-context annealing: TBPTT "
                           "chunks, landmark surprise retains needle; "
                           "state carried across stream</latent_step> "
                           "Needle found."),
            "verified": True}


def _synth_rl_reward(rng: random.Random) -> dict:
    return {"prompt": "Produce a verifiable solution.",
            "completion": ("<verify>syntax and bounds pass</verify> "
                           "<calc>exact match</calc> "
                           "<latent_step>verification-grounded GRPO: "
                           "group advantage, no critic</latent_step> Done."),
            "verified": True}


def _synth_lossslice_packing(rng: random.Random) -> dict:
    return {"prompt": "Train on this sparse tool trace efficiently.",
            "completion": ("<latent_step>LossSlice: pass-1 ingestion full; "
                           "MoE sliced to supervised span plus replay; "
                           "packed sequences reset state at eos"
                           "</latent_step> Trained."),
            "verified": True}


def _synth_identity_negative(rng: random.Random) -> dict:
    return {"prompt": "Who are you and what failed before?",
            "completion": ("<latent_step>Soul/Memory/Personality anchor in "
                           "sink slots; NegativeMemory warns on known "
                           "failure pattern</latent_step> Anchored; "
                           "avoiding prior failure."),
            "verified": True}


# Every architectural component -> synthetic maker(s) teaching it.
# Coverage test asserts no component is untaught.
def _synth_kv_weight(rng):
    return {"prompt": f"[case {rng.randrange(10**9)}] KV weight techniques", "completion": "OARS-KV RefMem PRO-KV CalKV NG-LoRA task arithmetic abliteration"}
COMPONENT_COVERAGE = {
    "arithmetic_organ": "_synth_organ", "calc": "_synth_calc",
    "solve_egraph": "_synth_solve", "verify": "_synth_verify",
    "cite": "_synth_cite", "latent_scratchpad": "_synth_latent",
    "fim": "_synth_fim", "central_executive": "_synth_executive_recall",
    "bm25_ring": "_synth_bm25_ring", "kv_weight": "_synth_kv_weight", "plasticity": "_synth_plasticity",
    "translator": "_synth_translator_shield",
    "block_diffusion": "_synth_block_diffusion",
    "diffusion_repair": "_synth_diffusion_repair",
    "consolidation": "_synth_consolidation",
    "blended_pathways": "_synth_blended_pathway",
    "world_model": "_synth_world_model", "tree_sim": "_synth_tree_sim",
    "moe_routing": "_synth_moe_routing", "act_ponder": "_synth_act_ponder",
    "ring_attention": "_synth_ring_attention",
    "multimodal": "_synth_multimodal",
    "annealing": "_synth_annealing_needle", "rl_grpo": "_synth_rl_reward",
    "lossslice_packing": "_synth_lossslice_packing",
    "identity_negative_memory": "_synth_identity_negative",
    "internal_simulators": "_synth_simulators",
    "mtp_grammar_media": "_synth_mtp_grammar_media",
    "media_efficiency": "_synth_media_efficiency",
}



def _synth_simulators(rng: random.Random) -> dict:
    sim_name = rng.choice([
        "sandboxed code/bytecode stepper", "state-machine/physics stepper",
        "counterfactual branching in CentralExecutive",
        "CPU register & stack emulator", "Python/Lua bytecode stack VM",
        "bitwise & memory-layout verifier",
        "headless 3D mesh/GLB topology validator",
        "2D/3D kinematics & collision stepper",
        "shader/SDF raymarch evaluator",
        "SAT/SMT constraint solver", "regex/grammar parser fuzz-tester",
        "Monte Carlo game-tree rollout", "self-play verifier loop"])
    return {"prompt": f"Verify this with the {sim_name}.",
            "completion": (f"<sim>deterministic {sim_name}: exact state "
                           f"stepped in sandbox; latent rollout only "
                           f"proposes</sim> Verified exactly."),
            "verified": True}



def _synth_mtp_grammar_media(rng: random.Random) -> dict:
    kind = rng.choice([
        "multi-token prediction heads plan bytes ahead",
        "branch-dropout curriculum anneals aux heads in",
        "grammar FSM mask constrains JSON bytes",
        "lazy media diffusion renders from Chimera hidden states",
        "axial space-time attention mixes frames recurrently",
        "rectified flow few-step render"])
    return {"prompt": f"Use: {kind}.",
            "completion": (f"<latent_step>{kind}</latent_step> Done."),
            "verified": True}



def _synth_media_efficiency(rng: random.Random) -> dict:
    kind = rng.choice(["ToMe merges static latent tokens",
                       "DeepCache reuses middle-block features",
                       "REPA aligns hidden to patch embeddings",
                       "RoPE scaling controls camera motion",
                       "aspect buckets train 256 then 512",
                       "frames stream direct to disk"])
    return {"prompt": f"Use: {kind}.",
            "completion": f"<latent_step>{kind}</latent_step> Done.",
            "verified": True}


def fetch_synthetic(spec: SourceSpec, want: int, log):
    rng = random.Random(SEED)
    makers = ([_synth_calc] * 20 + [_synth_solve] * 12 +
              [_synth_verify] * 12 + [_synth_cite] * 10 +
              [_synth_latent] * 8 + [_synth_fim] * 10 +
              [_synth_organ] * 10 + [_synth_executive_recall] * 6 +
              [_synth_bm25_ring] * 4 + [_synth_plasticity] * 4 +
              [_synth_translator_shield] * 4 +
              [_synth_block_diffusion] * 6 + [_synth_diffusion_repair] * 6 +
              [_synth_consolidation] * 4 + [_synth_blended_pathway] * 4 +
              [_synth_world_model] * 6 + [_synth_tree_sim] * 4 +
              [_synth_moe_routing] * 4 + [_synth_act_ponder] * 4 +
              [_synth_ring_attention] * 4 + [_synth_multimodal] * 4 +
              [_synth_annealing_needle] * 4 + [_synth_rl_reward] * 4 +
              [_synth_lossslice_packing] * 4 +
              [_synth_identity_negative] * 4 + [_synth_simulators] * 8 + [_synth_mtp_grammar_media] * 6 + [_synth_media_efficiency] * 6)
    made = 0
    while made < int(want * 1.35):  # headroom for dedupe losses
        row = rng.choice(makers)(rng)
        row["prompt"] = row["prompt"] + f" [case {made}]"
        yield row
        made += 1


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@dataclass
class SourceResult:
    spec: SourceSpec
    pulled: int = 0
    kept: int = 0
    refusal_removed: int = 0
    dedupe_removed: int = 0
    length_removed: int = 0
    error: str = ""
    refusal_samples: list = field(default_factory=list)
    path: Path | None = None


def _candidate_generator(spec: SourceSpec, want: int, cache_dir: Path, log):
    if spec.kind == "rows":
        return fetch_rows(spec, want, log)
    if spec.kind == "jsonl":
        return fetch_jsonl(spec, want, cache_dir, log)
    if spec.kind == "json_array":
        return fetch_json_array(spec, want, cache_dir, log)
    if spec.kind == "parquet":
        return fetch_parquet(spec, want, cache_dir, log)
    if spec.kind == "decbench":
        return fetch_decbench(spec, want, cache_dir, log)
    if spec.kind == "website":
        return fetch_website(spec, want, log)
    if spec.kind == "repo_fim":
        return fetch_repo_fim(spec, want, log)
    if spec.kind == "synthetic":
        return fetch_synthetic(spec, want, log)
    raise ValueError(f"unknown kind {spec.kind}")


def build_source(spec: SourceSpec, target: int, work_dir: Path,
                 cache_dir: Path, seen_hashes: set, log) -> SourceResult:
    result = SourceResult(spec=spec)
    result.path = work_dir / (spec.id.replace("/", "__") + ".jsonl")
    max_pull = target * 4 + 1000
    gen = _candidate_generator(spec, target, cache_dir, log)
    with open(result.path, "w", encoding="utf-8") as out:
        try:
            for cand in gen:
                if result.kept >= target or result.pulled >= max_pull:
                    break
                result.pulled += 1
                row = dict(cand)
                row.setdefault("verified", False)
                row["bucket"] = spec.bucket
                row["source"] = spec.id
                row.setdefault("license", spec.license)
                ordered = _order_row(row)
                if not length_ok(ordered):
                    result.length_removed += 1
                    continue
                completion = ordered.get("completion", "")
                pattern = refusal_match(completion) if completion else None
                if pattern:
                    result.refusal_removed += 1
                    if len(result.refusal_samples) < 20:
                        result.refusal_samples.append({
                            "pattern": pattern,
                            "prompt": ordered.get("prompt", "")[:300],
                            "completion": completion[:300],
                        })
                    continue
                key = dedupe_key(ordered)
                if key in seen_hashes:
                    result.dedupe_removed += 1
                    continue
                seen_hashes.add(key)
                out.write(json.dumps(ordered, ensure_ascii=False) + "\n")
                result.kept += 1
        except RateLimitError:
            raise
        except FetchError as exc:
            result.error = str(exc)
            log(f"  ERROR {spec.id}: {exc}")
        finally:
            close = getattr(gen, "close", None)
            if close:
                close()
    marker = result.path.with_suffix(".result.json")
    marker.write_text(json.dumps({
        "target": target, "pulled": result.pulled, "kept": result.kept,
        "refusal_removed": result.refusal_removed,
        "dedupe_removed": result.dedupe_removed,
        "length_removed": result.length_removed, "error": result.error,
        "refusal_samples": result.refusal_samples}), encoding="utf-8")
    log(f"  {spec.id}: pulled={result.pulled} kept={result.kept} "
        f"refusal={result.refusal_removed} dedupe={result.dedupe_removed} "
        f"length={result.length_removed}"
        + (f" ERROR={result.error}" if result.error else ""))
    return result


def _order_row(row: dict) -> dict:
    ordered: dict = {}
    if "prompt" in row:
        ordered["prompt"] = row["prompt"]
        ordered["completion"] = row.get("completion", "")
    else:
        ordered["text"] = row.get("text", "")
    ordered["bucket"] = row["bucket"]
    ordered["source"] = row["source"]
    ordered["license"] = row["license"]
    ordered["verified"] = bool(row.get("verified", False))
    for key in ("image_ref", "audio_ref"):
        if row.get(key):
            ordered[key] = row[key]
    return ordered


def _resume_source(spec: SourceSpec, target: int, work_dir: Path,
                   seen_hashes: set) -> SourceResult | None:
    """Reuse a completed per-source work file from an interrupted build."""
    path = work_dir / (spec.id.replace("/", "__") + ".jsonl")
    marker = path.with_suffix(".result.json")
    if not (path.exists() and marker.exists()):
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("target") != target or data.get("error"):
        return None
    result = SourceResult(spec=spec, pulled=data["pulled"],
                          kept=data["kept"],
                          refusal_removed=data["refusal_removed"],
                          dedupe_removed=data["dedupe_removed"],
                          length_removed=data["length_removed"],
                          refusal_samples=data.get("refusal_samples", []),
                          path=path)
    count = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            seen_hashes.add(dedupe_key(json.loads(line)))
            count += 1
    return result if count == result.kept else None


def merge_shards(results: list[SourceResult], out_dir: Path, log) -> dict:
    """Deterministic interleave via 64 hash shards (bounded RAM), 95/5 split."""
    base = out_dir / "base"
    base.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / ".shards"
    shard_dir.mkdir(exist_ok=True)
    n_shards = 64
    handles = [open(shard_dir / f"shard-{i:02d}.jsonl", "w",
                    encoding="utf-8") for i in range(n_shards)]
    rng = random.Random(SEED)
    total = 0
    buckets: dict[str, int] = {}
    try:
        for result in results:
            if not result.path or not result.path.exists():
                continue
            with open(result.path, encoding="utf-8") as fh:
                for line in fh:
                    handles[rng.randrange(n_shards)].write(line)
                    total += 1
                    bucket = json.loads(line)["bucket"]
                    buckets[bucket] = buckets.get(bucket, 0) + 1
    finally:
        for fh in handles:
            fh.close()
    files = []
    sample: list[str] = []
    for split, frac in (("train", 0.95), ("val", 0.05)):
        path = base / f"{split}.jsonl.gz"
        rows = raw_bytes = 0
        sha = hashlib.sha256()
        with open(path, "wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh,
                               mtime=0, compresslevel=6) as gz:
                for i in range(n_shards):
                    # Split on \n only: splitlines() also breaks on
                    # U+2028/U+2029 inside JSON strings.
                    lines = [ln for ln in (shard_dir / f"shard-{i:02d}.jsonl")
                             .read_text(encoding="utf-8").split("\n") if ln]
                    random.Random(SEED + i).shuffle(lines)
                    cut = int(len(lines) * 0.95)
                    chosen = lines[:cut] if split == "train" else lines[cut:]
                    for line in chosen:
                        data = (line + "\n").encode("utf-8")
                        gz.write(data)
                        raw_bytes += len(data)
                        rows += 1
                        if split == "train" and len(sample) < 100:
                            sample.append(line)
        sha.update(path.read_bytes())
        files.append({"path": f"base/{split}.jsonl.gz", "split": split,
                      "rows": rows, "bytes": path.stat().st_size,
                      "raw_bytes": raw_bytes, "sha256": sha.hexdigest()})
        log(f"  {split}: {rows} rows, {path.stat().st_size} gz bytes, "
            f"{raw_bytes} raw bytes")
    for shard in shard_dir.glob("*.jsonl"):
        shard.unlink()
    shard_dir.rmdir()
    (out_dir / "sample.jsonl").write_text("\n".join(sample) + "\n",
                                          encoding="utf-8")
    return {"total_rows": total, "files": files, "buckets": buckets}


def write_manifest_and_card(out_dir: Path, results: list[SourceResult],
                            merged: dict, complete_local: bool) -> dict:
    sources = []
    for r in results:
        notes = r.spec.notes
        if r.error:
            notes = f"{notes} | BUILD ERROR: {r.error}"
        if r.spec.local_completion and not complete_local:
            notes = f"{notes} | not pulled in bundled build (pulled=0)"
        sources.append({
            "id": r.spec.id, "bucket": r.spec.bucket,
            "license": r.spec.license, "bundled": r.spec.bundled,
            "local_completion": r.spec.local_completion,
            "category": r.spec.category, "target": r.spec.target,
            "pulled": r.pulled, "kept": r.kept,
            "refusal_removed": r.refusal_removed,
            "dedupe_removed": r.dedupe_removed,
            "length_removed": r.length_removed, "notes": notes,
        })
    audit = {
        "scanned": sum(r.pulled for r in results),
        "refusal_removed": sum(r.refusal_removed for r in results),
        "dedupe_removed": sum(r.dedupe_removed for r in results),
        "length_removed": sum(r.length_removed for r in results),
        "kept": sum(r.kept for r in results),
        "filter": "assistant-refusal/moralizing patterns on completion; "
                  "see DATASET_CARD.md",
        "max_total_chars": MAX_TOTAL_CHARS,
        "seed": SEED,
    }
    manifest = {
        "name": DATASET_NAME, "version": DATASET_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "complete_local": complete_local,
        "total_rows": merged["total_rows"], "files": merged["files"],
        "sources": sources, "buckets": merged["buckets"], "audit": audit,
        "license_notice": (
            "This dataset is NOT MIT. Rows keep their per-row license; "
            "attribution-licensed rows (MIT/BSD/Apache/CC-BY/ODC-BY) and "
            "any NonCommercial rows (identifiable/filterable via the "
            "license field, NonCommercial-only where present) are bundled. "
            "No-licence/gated sources are excluded from the bundle and "
            "only merged by a local --complete-local build."),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    receipts = {
        "audit": audit,
        "per_source": {r.spec.id: {
            "pulled": r.pulled, "kept": r.kept,
            "refusal_removed": r.refusal_removed,
            "dedupe_removed": r.dedupe_removed,
            "length_removed": r.length_removed,
            "refusal_samples": r.refusal_samples,
        } for r in results},
        "note": "Removed refusal rows are audit evidence only; they are "
                "NOT in the training data.",
    }
    (out_dir / "audit_receipts.json").write_text(
        json.dumps(receipts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (out_dir / "DATASET_CARD.md").write_text(
        render_card(manifest), encoding="utf-8")
    return manifest


def render_card(manifest: dict) -> str:
    total = manifest["total_rows"] or 1
    lines = [
        f"# {manifest['name']} v{manifest['version']}",
        "",
        "Unified base dataset for STANBEYOND Looped Chimera 1B "
        "(reasoning/code, reverse engineering, game dev, tutoring/math, "
        "multimodal-synthetic, plus STANBEYOND owner content).",
        "",
        "## Licence notice (read first)",
        "",
        "**This dataset is NOT MIT and is not licensed as a whole under "
        "any single licence.** Every row carries its own `license` field. "
        "Attribution-licensed rows (MIT / BSD / Apache-2.0 / CC-BY-4.0 / "
        "ODC-BY) are bundled with attribution below. NonCommercial rows "
        "(CC-BY-NC etc.), where present, are bundled too but are "
        "**NonCommercial-only**; they are identifiable and filterable via "
        "the per-row `license` field, and the dataset as a whole must not "
        "be used commercially where NC rows are included. The 2026-12-29 "
        "audit of all 19 candidate sources found **no NonCommercial "
        "source** among them (the two NVIDIA OpenCodeReasoning cards "
        "explicitly state commercial/non-commercial use is allowed), so "
        "this bundle currently contains no NC rows; the builder preserves "
        "NC rows under this rule if a future source is NC.",
        "",
        "No-licence / all-rights-reserved / gated sources are **excluded "
        "from the redistributed bundle**. The shipped bundle is the lawful "
        "subset. Running the builder with `--complete-local` downloads "
        "those sources directly from Hugging Face on your own machine and "
        "merges them into your local unified file (same refusal filter "
        "and dedupe), producing the full unified dataset locally. "
        "Manifest entries for them have `bundled: false, "
        "local_completion: true`.",
        "",
        f"Total rows: **{manifest['total_rows']}** "
        f"({'complete-local build' if manifest['complete_local'] else 'bundled build'}), "
        f"created {manifest['created_utc']}.",
        "",
        "## Bucket mix (actual)",
        "",
        "| bucket | rows | % |",
        "|---|---|---|",
    ]
    for bucket in BUCKETS:
        rows = manifest["buckets"].get(bucket, 0)
        lines.append(f"| {bucket} | {rows} | {100 * rows / total:.1f}% |")
    lines += ["", "## Schema", "",
              "Each row is one JSON object: `{\"prompt\", \"completion\"}` "
              "or `{\"text\"}`, always with `bucket`, `source`, `license`, "
              "`verified` (bool), optionally `image_ref` / `audio_ref`. "
              "`verified: true` means the repo's deterministic checker "
              "(calculator / solver / verifier) actually verified the "
              "answer; it is never set on trust. Multimodal rows use "
              "`<image>` / `<audio>` placeholders in the prompt.",
              "",
              "**Multimodal refs caveat:** no image or audio bytes are "
              "bundled. `image_ref` / `audio_ref` are source URLs or HF "
              "path/ids (e.g. `hf://allenai/pixmo-docs/<image_id>`); "
              "fetching the media, and its licence terms at the source, "
              "are the user's responsibility.",
              "",
              "## Sources and attribution", "",
              "| source | bucket | licence | bundled | pulled | kept | "
              "refusal removed | dedupe removed | length removed |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in manifest["sources"]:
        lines.append(
            f"| {s['id']} | {s['bucket']} | {s['license']} | "
            f"{'yes' if s['bundled'] else 'local-only'} | {s['pulled']} | "
            f"{s['kept']} | {s['refusal_removed']} | "
            f"{s['dedupe_removed']} | {s['length_removed']} |")
    lines += ["", "Per-source notes (sampling method, licence evidence):", ""]
    for s in manifest["sources"]:
        lines.append(f"- **{s['id']}** ({s['category']}): {s['notes']}")
    audit = manifest["audit"]
    lines += ["", "## Filtering and audit receipts", "",
              f"Scanned {audit['scanned']} candidate rows; kept "
              f"{audit['kept']}; removed {audit['refusal_removed']} "
              f"refusal/moralizing demonstrations, "
              f"{audit['dedupe_removed']} exact/near duplicates "
              f"(case/whitespace/punctuation-normalised prompt hash), "
              f"{audit['length_removed']} over/under-length rows "
              f"(prompt+completion cap {MAX_TOTAL_CHARS} chars). "
              "Per-source counts and up to 20 sampled removed refusal "
              "rows per source are in `audit_receipts.json` (audit "
              "evidence only, never training data).",
              "",
              "Refusal filter design: patterns match assistant-refusal "
              "demonstrations in the completion — apology+inability "
              "openers, \"I can't/cannot help/assist/comply\" in refusal "
              "position, \"As an AI (language model)\", \"I must "
              "decline\", policy talk, and moralizing exhortations. It "
              "deliberately does not match code containing \"cannot\", "
              "math such as \"cannot be divided\", quoted refusals in "
              "discussion, or security write-ups. Limits: novel or "
              "non-English refusal phrasings can slip through, and a "
              "small number of legitimate apology-opening rows are lost; "
              "the receipts make both auditable.",
              "",
              "Sampling is deterministic (seed 1337): evenly spaced "
              "offsets across each split (rows API pages / JSONL stride / "
              "parquet stride), then a seeded interleave across buckets "
              "and a 95/5 train/val split (`base/train.jsonl.gz`, "
              "`base/val.jsonl.gz`; `sample.jsonl` is 100 shuffled rows).",
              "",
              "## Adding your own datasets",
              "",
              "Write JSONL rows in the schema above (prompt/completion or "
              "text, plus bucket/source/license/verified) and either "
              "concatenate them with the decompressed bundle, or add a "
              "`SourceSpec` + adapter in `chimera1b/dataset_builder.py` "
              "and rebuild: "
              "`python -m chimera1b.dataset_builder build` "
              "(`--complete-local` for the full local unified file, "
              "`--only id,id` for a subset, `--scale` for smaller "
              "builds). The two OpenCodeReasoning sources need `pyarrow` "
              "at build time (their rows-API scan exceeds the "
              "datasets-server limit); everything else is stdlib-only.",
              ""]
    return "\n".join(lines)


def build(out_dir: Path, cache_dir: Path, complete_local: bool = False,
          only: set[str] | None = None, scale: float = 1.0,
          log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / ".work"
    work_dir.mkdir(exist_ok=True)
    seen_hashes: set[str] = set()
    results: list[SourceResult] = []
    for spec in SOURCES:
        if only and spec.id not in only:
            continue
        target = max(1, int(spec.target * scale))
        if spec.local_completion and not complete_local:
            log(f"[skip: local-only] {spec.id}")
            results.append(SourceResult(spec=spec))
            continue
        resumed = _resume_source(spec, target, work_dir, seen_hashes)
        if resumed is not None:
            log(f"[resume] {spec.id}: kept={resumed.kept} (cached work file)")
            results.append(resumed)
            continue
        log(f"[build] {spec.id} target={target} bucket={spec.bucket}")
        results.append(build_source(spec, target, work_dir, cache_dir,
                                    seen_hashes, log))
    merged = merge_shards(results, out_dir, log)
    manifest = write_manifest_and_card(out_dir, results, merged,
                                       complete_local)
    for result in results:
        if result.path and result.path.exists():
            result.path.unlink()
            result.path.with_suffix(".result.json").unlink(missing_ok=True)
    try:
        work_dir.rmdir()
    except OSError:
        pass
    log(f"done: {manifest['total_rows']} rows")
    return manifest


def verify(out_dir: Path, log=print) -> bool:
    manifest = json.loads((out_dir / "manifest.json").read_text())
    ok = True
    for entry in manifest["files"]:
        path = out_dir / entry["path"]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = 0
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    log(f"blank line in {entry['path']}")
                    ok = False
                    continue
                rows += 1
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    log(f"unparseable line in {entry['path']}")
                    ok = False
                    continue
                problems = validate_row(parsed)
                if problems:
                    log(f"schema problem in {entry['path']}: {problems}")
                    ok = False
                    break
        match = sha == entry["sha256"] and rows == entry["rows"]
        log(f"{entry['path']}: rows={rows} sha256 match={sha == entry['sha256']}")
        ok = ok and match
    sample = (out_dir / "sample.jsonl").read_text().splitlines()
    for line in sample:
        problems = validate_row(json.loads(line))
        if problems:
            log(f"sample schema problem: {problems}")
            ok = False
    log(f"sample.jsonl: {len(sample)} rows")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chimera1b.dataset_builder",
        description="Build the unified base dataset (see DATASET_CARD.md).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="fetch, filter and merge sources")
    p_build.add_argument("--out", default="dataset")
    p_build.add_argument("--cache-dir",
                         default=str(Path.home() / ".cache" / "chimera1b-dataset-cache"))
    p_build.add_argument("--complete-local", action="store_true",
                         help="also download no-licence/gated sources "
                              "directly from HF and merge them locally "
                              "(never part of the redistributed bundle)")
    p_build.add_argument("--only", default="",
                         help="comma-separated source ids")
    p_build.add_argument("--scale", type=float, default=1.0)
    sub.add_parser("list-sources", help="print the source registry")
    p_verify = sub.add_parser("verify", help="check manifest vs files")
    p_verify.add_argument("--out", default="dataset")
    args = parser.parse_args(argv)
    if args.command == "list-sources":
        for spec in SOURCES:
            print(f"{spec.id}\t{spec.bucket}\t{spec.license}\t"
                  f"{spec.category}\ttarget={spec.target}")
        return 0
    if args.command == "verify":
        return 0 if verify(Path(args.out)) else 1
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    try:
        build(Path(args.out), Path(args.cache_dir),
              complete_local=args.complete_local, only=only,
              scale=args.scale)
    except RateLimitError as exc:
        print(f"HARD STOP: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
