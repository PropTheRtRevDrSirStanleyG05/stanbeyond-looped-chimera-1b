"""CentralExecutive: disk-based exact recall inside the model.

The CentralExecutive is a physical, always-active internal part of the
Looped Chimera 1B (not a callable tool or plugin): before responding,
the model's loop iterates over exact records recalled from disk, the
same way it iterates over its recurrent state.  It is the Pseudo-AI
central executive *minus* the former 100M reasoning parameters -- the
1B core itself does the reasoning; this module provides the exact,
verifiable memory substrate it reasons over:

* **.obrain append store** -- mmap-backed, length-prefixed JSON records
  with a sidecar offset index.  ``get_exact(id)`` returns the stored
  text byte-identically (UTF-8 round-trip), so recall is exact, never
  a lossy summary.
* **BM25 retrieval** (``chimera1b.pseudo_runtime.BM25Index``) plus an
  **HDC signature** (random-projection hashing of the token bag) for
  similarity checks.
* **Corpus ingestion** with per-record source-kind tags: the bundled
  base dataset, user-added datasets, past *verified* successful
  completions, and user-added facts.
* **Iterate-before-respond**: ``recall`` returns hits or ``None``
  (the cold path -- nothing on disk clears the threshold, so the loop
  proceeds from recurrent state alone); ``iterate`` refines the query
  with terms from its own hits over several rounds.
* **Verified write-back**: only ``verified=True`` completions are
  stored; failures go to **NegativeMemory** as warning patterns.
* **Soul.md / Memory.md / Personality.md**: user-customizable identity
  files; the Soul text is also exposed as a pinned 4-slot sink payload
  for the resident KV ring.

Pure stdlib; numpy is used for HDC vectors when available and is never
required.  No torch dependency.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import mmap
import random
import re
import struct
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

try:  # numpy optional: HDC vectors only
    import numpy as _np
except Exception:  # pragma: no cover - exercised only without numpy
    _np = None

from chimera1b.pseudo_runtime import BM25Index

MAGIC = b"OBRAIN01"
_FORMAT_VERSION = 1
_HEADER = struct.Struct(">8sII")          # magic, version, header length
_LEN = struct.Struct(">I")                # record length prefix
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

KIND_BUNDLED = "bundled_dataset"
KIND_USER_DATASET = "user_dataset"
KIND_COMPLETION = "completion"
KIND_USER_FACT = "user_fact"
KIND_NEGATIVE = "negative"
KINDS = (KIND_BUNDLED, KIND_USER_DATASET, KIND_COMPLETION,
         KIND_USER_FACT, KIND_NEGATIVE)

HDC_DIM = 1024
SOUL_SINK_SLOTS = 4


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# HDC signature: random-projection hashing of the token bag
# ---------------------------------------------------------------------------

def hdc_signature(text: str, dim: int = HDC_DIM):
    """Deterministic hyperdimensional signature of ``text``.

    Each token contributes a pseudo-random +/-1 vector seeded by the
    token's SHA-256 (so signatures are stable across processes and
    machines); contributions are count-weighted, summed, and L2
    normalized.  Returns a numpy array when numpy is available, else a
    list of floats.  Empty text yields the zero vector.
    """
    counts = Counter(_tokens(text))
    if _np is not None:
        vec = _np.zeros(dim, dtype=_np.float64)
        for token, count in counts.items():
            seed = int.from_bytes(
                hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
            rng = _np.random.default_rng(seed)
            vec += count * rng.choice([-1.0, 1.0], size=dim)
        norm = float(_np.linalg.norm(vec))
        return vec / norm if norm else vec
    vec = [0.0] * dim
    for token, count in counts.items():
        seed = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        for i in range(dim):
            vec[i] += count if rng.getrandbits(1) else -count
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def hdc_cosine(a, b) -> float:
    """Cosine similarity between two HDC signatures (either backend)."""
    if _np is not None and hasattr(a, "dot"):
        denom = float(_np.linalg.norm(a) * _np.linalg.norm(b))
        return float(a.dot(b) / denom) if denom else 0.0
    dot = sum(x * y for x, y in zip(a, b))
    denom = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dot / denom if denom else 0.0


# ---------------------------------------------------------------------------
# Records and hits
# ---------------------------------------------------------------------------

@dataclass
class Record:
    id: str
    kind: str
    text: str
    metadata: dict = field(default_factory=dict)
    created: float = 0.0


@dataclass
class RecallHit:
    id: str
    kind: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class IterateResult:
    hits: list[RecallHit]
    rounds_used: int
    queries: list[str]


# ---------------------------------------------------------------------------
# .obrain mmap append store
# ---------------------------------------------------------------------------

class ObrainStore:
    """Append-only mmap-backed record store.

    Layout: fixed header (magic, version, header length), then records
    as ``>I`` length-prefixed UTF-8 JSON objects.  A sidecar index file
    (``<path>.idx``, JSON) maps record id -> byte offset; it is
    rewritten on append and rebuilt by scanning if missing/corrupt.
    Reads go through an mmap, so exact recall touches only the pages
    of the records actually recalled.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.index_path = self.path.with_suffix(self.path.suffix + ".idx")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "wb") as fh:
                fh.write(_HEADER.pack(MAGIC, _FORMAT_VERSION, _HEADER.size))
        self._fh = open(self.path, "r+b")
        self._check_header()
        self._offsets: dict[str, int] = {}
        self._order: list[str] = []
        if not self._load_index():
            self._rebuild_index()
        self._remap()

    # -- internals ---------------------------------------------------------
    def _check_header(self) -> None:
        self._fh.seek(0)
        raw = self._fh.read(_HEADER.size)
        if len(raw) < _HEADER.size:
            raise ValueError(f"{self.path}: truncated .obrain header")
        magic, version, _hlen = _HEADER.unpack(raw)
        if magic != MAGIC:
            raise ValueError(f"{self.path}: not an .obrain file ({magic!r})")
        if version != _FORMAT_VERSION:
            raise ValueError(f"{self.path}: unsupported .obrain version {version}")

    def _remap(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
        self._fh.flush()
        size = self.path.stat().st_size
        self._mm = mmap.mmap(self._fh.fileno(), size,
                             access=mmap.ACCESS_READ)

    def _load_index(self) -> bool:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            offsets = {str(k): int(v) for k, v in data["offsets"].items()}
            order = [str(x) for x in data["order"]]
        except Exception:
            return False
        size = self.path.stat().st_size
        if any(not (_HEADER.size <= off < size) for off in offsets.values()):
            return False
        if set(order) != set(offsets):
            return False
        self._offsets, self._order = offsets, order
        return True

    def _rebuild_index(self) -> None:
        self._offsets, self._order = {}, []
        size = self.path.stat().st_size
        pos = _HEADER.size
        self._fh.seek(pos)
        while pos + _LEN.size <= size:
            raw = self._fh.read(_LEN.size)
            if len(raw) < _LEN.size:
                break
            (length,) = _LEN.unpack(raw)
            body = self._fh.read(length)
            if len(body) < length:
                break  # torn tail from a crash mid-append: ignore it
            try:
                rec = json.loads(body.decode("utf-8"))
                rid = str(rec["id"])
            except Exception:
                break
            if rid not in self._offsets:
                self._order.append(rid)
            self._offsets[rid] = pos
            pos += _LEN.size + length
        self._save_index()

    def _save_index(self) -> None:
        tmp = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        tmp.write_text(json.dumps(
            {"offsets": self._offsets, "order": self._order}),
            encoding="utf-8")
        tmp.replace(self.index_path)

    # -- public ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, record_id: str) -> bool:
        return record_id in self._offsets

    def ids(self) -> list[str]:
        return list(self._order)

    def append(self, record: Record) -> str:
        body = json.dumps(
            {"id": record.id, "kind": record.kind, "text": record.text,
             "metadata": record.metadata, "created": record.created},
            ensure_ascii=False).encode("utf-8")
        self._fh.seek(0, 2)
        offset = self._fh.tell()
        self._fh.write(_LEN.pack(len(body)) + body)
        if record.id not in self._offsets:
            self._order.append(record.id)
        self._offsets[record.id] = offset
        if not getattr(self, "_batching", False):
            self._fh.flush()
            self._save_index()
            self._remap()
        return record.id

    def batch(self):
        """Context manager: defer index save/remap until exit, so
        bulk-seeding 188k rows is O(N), not O(N^2)."""
        store = self

        class _Batch:
            def __enter__(self):
                store._batching = True
                return store

            def __exit__(self, *exc):
                store._batching = False
                store._fh.flush()
                store._save_index()
                store._remap()
                return False

        return _Batch()

    def get_record(self, record_id: str) -> Optional[Record]:
        offset = self._offsets.get(record_id)
        if offset is None:
            return None
        (length,) = _LEN.unpack_from(self._mm, offset)
        body = self._mm[offset + _LEN.size: offset + _LEN.size + length]
        data = json.loads(bytes(body).decode("utf-8"))
        return Record(id=data["id"], kind=data["kind"], text=data["text"],
                      metadata=data.get("metadata") or {},
                      created=data.get("created") or 0.0)

    def get_exact(self, record_id: str) -> Optional[str]:
        """Byte-identical stored text (UTF-8 round-trip), or None."""
        rec = self.get_record(record_id)
        return rec.text if rec is not None else None

    def records(self) -> Iterable[Record]:
        for rid in self._order:
            rec = self.get_record(rid)
            if rec is not None:
                yield rec


    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "ObrainStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Negative memory: failed patterns with warning lookup
# ---------------------------------------------------------------------------

class NegativeMemory:
    """Patterns that failed before, kept so the loop can be warned.

    Backed by its own .obrain store when a path is given, else purely
    in memory.  ``lookup`` BM25-matches a candidate against recorded
    failures and returns the warnings that clear the threshold.
    """

    def __init__(self, path: str | Path | None = None):
        self._store = ObrainStore(path) if path is not None else None
        self._index = BM25Index()
        self._reasons: dict[str, str] = {}
        if self._store is not None:
            for rec in self._store.records():
                self._index.add(rec.id, rec.text)
                self._reasons[rec.id] = rec.metadata.get("reason", "")

    def __len__(self) -> int:
        return len(self._index)

    def add(self, pattern: str, reason: str = "") -> str:
        rid = "neg-" + hashlib.sha256(
            pattern.encode("utf-8")).hexdigest()[:16]
        if self._store is not None:
            self._store.append(Record(rid, KIND_NEGATIVE, pattern,
                                      {"reason": reason}, time.time()))
        self._index.add(rid, pattern)
        self._reasons[rid] = reason
        return rid

    def lookup(self, text: str, threshold: float = 0.5,
               k: int = 5) -> list[RecallHit]:
        return [RecallHit(doc.doc_id, KIND_NEGATIVE, doc.text, doc.score,
                          {"reason": self._reasons.get(doc.doc_id, "")})
                for doc in self._index.search(text, top_k=k)
                if doc.score >= threshold]

    def warns(self, text: str, threshold: float = 0.5) -> bool:
        return bool(self.lookup(text, threshold=threshold, k=1))

    def seed_if_empty(self, bundled_train_path=None,
                      user_dataset_paths=(), identity_dir=None) -> dict:
        """First-launch auto-seed: bundled dataset + user datasets +
        identity files, only when the store is empty (idempotent)."""
        seeded = {"bundled": 0, "user": 0, "identity": False}
        if identity_dir:
            self.load_identity(identity_dir)
            seeded["identity"] = True
        if len(self) > 0:
            return seeded
        if bundled_train_path:
            seeded["bundled"] = self.ingest_bundled_dataset(
                bundled_train_path)
        for path in user_dataset_paths or ():
            seeded["user"] += self.ingest_user_dataset(path)
        return seeded

    def close(self) -> None:
        if self._store is not None:
            self._store.close()


# ---------------------------------------------------------------------------
# Soul.md / Memory.md / Personality.md
# ---------------------------------------------------------------------------

USER_FILES = ("Soul.md", "Memory.md", "Personality.md")

_TEMPLATES = {
    "Soul.md": (
        "# Soul\n\n"
        "Who the model is at its core. Edit freely -- this file is "
        "yours, and its text is pinned into the resident KV ring's "
        "sink slots on every response.\n\n"
        "- Name: \n- Purpose: \n- Values: \n"),
    "Memory.md": (
        "# Memory\n\n"
        "Durable facts and context the model should carry across "
        "sessions. Edit freely.\n\n- \n"),
    "Personality.md": (
        "# Personality\n\n"
        "Voice and manner: tone, verbosity, humor, formality. "
        "Edit freely.\n\n- Tone: \n- Verbosity: \n"),
}


@dataclass
class UserFiles:
    soul: str
    memory: str
    personality: str
    anchor_text: str
    directory: Path


def ensure_user_files(directory: str | Path) -> dict[str, Path]:
    """Create Soul.md/Memory.md/Personality.md templates if missing.

    Existing files are never overwritten.  Returns name -> path.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in USER_FILES:
        path = directory / name
        if not path.exists():
            path.write_text(_TEMPLATES[name], encoding="utf-8")
        paths[name] = path
    return paths


def load_user_files(directory: str | Path) -> UserFiles:
    """Load the three user files (creating templates first) + anchor."""
    paths = ensure_user_files(directory)
    soul = paths["Soul.md"].read_text(encoding="utf-8")
    memory = paths["Memory.md"].read_text(encoding="utf-8")
    personality = paths["Personality.md"].read_text(encoding="utf-8")
    anchor = (f"[Soul]\n{soul.strip()}\n\n[Memory]\n{memory.strip()}\n\n"
              f"[Personality]\n{personality.strip()}\n")
    return UserFiles(soul, memory, personality, anchor, Path(directory))


def soul_sink_payload(soul_text: str,
                      slots: int = SOUL_SINK_SLOTS) -> list[dict]:
    """Split Soul text into the pinned sink-slot payload (4 slots).

    Paragraphs are distributed in order across the slots so the whole
    Soul is resident; empty trailing slots carry empty text.  Each
    entry is ``{"slot": i, "text": ..., "pinned": True}`` for direct
    injection into the KV ring's sink slots.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", soul_text)
                  if p.strip()]
    buckets: list[list[str]] = [[] for _ in range(slots)]
    for i, para in enumerate(paragraphs):
        # Front-load: earlier paragraphs (identity core) land in the
        # earliest slots; overflow wraps in order.
        buckets[min(i, slots - 1) if i < slots else i % slots].append(para)
    return [{"slot": i, "text": "\n\n".join(buckets[i]), "pinned": True}
            for i in range(slots)]


# ---------------------------------------------------------------------------
# CentralExecutive
# ---------------------------------------------------------------------------

class CentralExecutive:
    """Disk-based exact recall the loop iterates on before responding.

    ``path`` is the .obrain store file (created if missing).  On open,
    the BM25 index and HDC signatures are rebuilt from the store, so a
    reopened executive recalls everything a previous session wrote.
    """

    def __init__(self, path: str | Path):
        self.store = ObrainStore(path)
        self._index = BM25Index()
        self._signatures: dict[str, object] = {}
        self._kinds: dict[str, str] = {}
        for rec in self.store.records():
            self._index_record(rec)
        neg_path = self.store.path.with_suffix(
            self.store.path.suffix + ".negative")
        self.negative = NegativeMemory(neg_path)
        self.user_files: Optional[UserFiles] = None

    # -- indexing ----------------------------------------------------------
    def _index_record(self, rec: Record) -> None:
        self._index.add(rec.id, rec.text)
        # HDC signatures are lazy (computed on first similarity call):
        # bulk-seeding 188k rows must stay fast.
        self._kinds[rec.id] = rec.kind

    def __len__(self) -> int:
        return len(self.store)

    def _make_id(self, kind: str, text: str) -> str:
        base = kind + "-" + hashlib.sha256(
            (kind + "\0" + text).encode("utf-8")).hexdigest()[:16]
        rid, n = base, 2
        while rid in self.store:
            # Duplicate text during bulk batch: mmap is stale until
            # batch exit, so suffix instead of comparing exact text.
            if not getattr(self.store, "_batching", False) and \
                    self.store.get_exact(rid) == text:
                break
            rid = f"{base}-{n}"
            n += 1
        return rid

    def add_record(self, kind: str, text: str,
                   record_id: Optional[str] = None,
                   metadata: Optional[dict] = None) -> str:
        if kind not in KINDS:
            raise ValueError(f"unknown source kind {kind!r}; expected {KINDS}")
        rid = record_id or self._make_id(kind, text)
        rec = Record(rid, kind, text, metadata or {}, time.time())
        self.store.append(rec)
        self._index_record(rec)
        return rid

    # -- ingestion ---------------------------------------------------------
    @staticmethod
    def _row_text(row: dict) -> str:
        if row.get("text"):
            return str(row["text"])
        prompt = str(row.get("prompt") or "")
        completion = str(row.get("completion") or "")
        return (prompt + "\n" + completion).strip() if prompt else completion

    def ingest_jsonl(self, path: str | Path, kind: str,
                     limit: Optional[int] = None) -> int:
        """Ingest a .jsonl / .jsonl.gz dataset file; returns row count."""
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        count = 0
        with self.store.batch(), opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if limit is not None and count >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = self._row_text(row) if isinstance(row, dict) else ""
                if not text:
                    continue
                meta = {"source_file": path.name}
                for key in ("source", "bucket", "license"):
                    if isinstance(row, dict) and row.get(key):
                        meta[key] = row[key]
                self.add_record(kind, text, metadata=meta)
                count += 1
        return count

    def ingest_text_file(self, path: str | Path, kind: str) -> int:
        """Ingest a .txt/.md file as one record per paragraph."""
        path = Path(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        count = 0
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                self.add_record(kind, para,
                                metadata={"source_file": path.name})
                count += 1
        return count

    def ingest_bundled_dataset(self, path: str | Path,
                               limit: Optional[int] = None) -> int:
        return self.ingest_jsonl(path, KIND_BUNDLED, limit=limit)

    def ingest_user_dataset(self, path: str | Path,
                            limit: Optional[int] = None) -> int:
        path = Path(path)
        if path.suffix in (".txt", ".md"):
            return self.ingest_text_file(path, KIND_USER_DATASET)
        return self.ingest_jsonl(path, KIND_USER_DATASET, limit=limit)

    def add_fact(self, text: str,
                 record_id: Optional[str] = None) -> str:
        """Store a user-added fact for exact recall."""
        return self.add_record(KIND_USER_FACT, text, record_id=record_id)

    # -- verified write-back -------------------------------------------------
    def write_back(self, prompt: str, completion: str,
                   verified: bool) -> Optional[str]:
        """Store a past completion ONLY if it was verified successful.

        Unverified completions are refused (returns None) -- the exact
        recall corpus must never be polluted with unchecked output.
        """
        if not verified:
            return None
        text = (prompt + "\n" + completion).strip() if prompt else completion
        return self.add_record(KIND_COMPLETION, text,
                               metadata={"prompt": prompt,
                                         "verified": True})

    # Alias matching the ingestion vocabulary.
    add_completion = write_back

    def record_failure(self, pattern: str, reason: str = "") -> str:
        return self.negative.add(pattern, reason)

    def warning_for(self, text: str,
                    threshold: float = 0.5) -> list[RecallHit]:
        return self.negative.lookup(text, threshold=threshold)

    # -- exact recall --------------------------------------------------------
    def get_exact(self, record_id: str) -> Optional[str]:
        return self.store.get_exact(record_id)

    def get_record(self, record_id: str) -> Optional[Record]:
        return self.store.get_record(record_id)

    def signature(self, record_id: str):
        sig = self._signatures.get(record_id)
        if sig is None:
            text = self.store.get_exact(record_id)
            if text is None:
                return None
            sig = hdc_signature(text)
            self._signatures[record_id] = sig
        return sig

    def similarity(self, text: str, record_id: str) -> float:
        sig = self.signature(record_id)
        if sig is None:
            return 0.0
        return hdc_cosine(hdc_signature(text), sig)

    def recall(self, query: str, k: int = 5,
               threshold: float = 0.5) -> Optional[list[RecallHit]]:
        """BM25 exact-recall lookup; ``None`` is the cold path.

        Returns hits clearing ``threshold`` (best first), or None when
        nothing on disk is relevant enough -- the loop then proceeds
        from recurrent state alone instead of iterating on weak hits.
        """
        hits = []
        for doc in self._index.search(query, top_k=k):
            if doc.score < threshold:
                continue
            rec = self.store.get_record(doc.doc_id)
            hits.append(RecallHit(
                doc.doc_id,
                rec.kind if rec else self._kinds.get(doc.doc_id, ""),
                doc.text, doc.score,
                rec.metadata if rec else {}))
        return hits or None

    def iterate(self, query: str, rounds: int = 3, k: int = 5,
                threshold: float = 0.5) -> IterateResult:
        """Iterate-before-respond: refine the query with hit terms.

        Each round recalls with the current query, then expands it
        with the most frequent non-query terms from the round's hits.
        Stops early when a round adds no new records.  Hits accumulate
        across rounds, keeping each record's best score.
        """
        best: dict[str, RecallHit] = {}
        queries: list[str] = []
        current = query
        rounds_used = 0
        for _ in range(max(1, rounds)):
            rounds_used += 1
            queries.append(current)
            hits = self.recall(current, k=k, threshold=threshold)
            if not hits:
                break
            new = [h for h in hits if h.id not in best]
            for hit in hits:
                if hit.id not in best or hit.score > best[hit.id].score:
                    best[hit.id] = hit
            if not new:
                break
            query_terms = set(_tokens(current))
            expansion = Counter()
            for hit in new:
                expansion.update(t for t in _tokens(hit.text)
                                 if t not in query_terms and len(t) > 2)
            extra = [t for t, _ in expansion.most_common(8)]
            if not extra:
                break
            current = current + " " + " ".join(extra)
        ranked = sorted(best.values(), key=lambda h: (-h.score, h.id))
        return IterateResult(ranked[:k] if k else ranked,
                             rounds_used, queries)

    # -- identity files --------------------------------------------------------
    def load_identity(self, directory: str | Path) -> UserFiles:
        """Ensure + load Soul/Memory/Personality; cache for anchoring."""
        self.user_files = load_user_files(directory)
        return self.user_files

    def anchor_text(self) -> str:
        return self.user_files.anchor_text if self.user_files else ""

    def soul_sink_slots(self) -> list[dict]:
        soul = self.user_files.soul if self.user_files else ""
        return soul_sink_payload(soul)

    def seed_if_empty(self, bundled_train_path=None,
                      user_dataset_paths=(), identity_dir=None) -> dict:
        """First-launch auto-seed: bundled dataset + user datasets +
        identity files, only when the store is empty (idempotent)."""
        seeded = {"bundled": 0, "user": 0, "identity": False}
        if identity_dir:
            self.load_identity(identity_dir)
            seeded["identity"] = True
        if len(self) > 0:
            return seeded
        if bundled_train_path:
            seeded["bundled"] = self.ingest_bundled_dataset(
                bundled_train_path)
        for path in user_dataset_paths or ():
            seeded["user"] += self.ingest_user_dataset(path)
        return seeded

    def seed_if_empty(self, bundled_train_path=None,
                      user_dataset_paths=(), identity_dir=None) -> dict:
        """First-launch auto-seed: bundled dataset + user datasets +
        identity files, only when the store is empty (idempotent)."""
        seeded = {"bundled": 0, "user": 0, "identity": False}
        if identity_dir:
            self.load_identity(identity_dir)
            seeded["identity"] = True
        if len(self) > 0:
            return seeded
        if bundled_train_path:
            seeded["bundled"] = self.ingest_bundled_dataset(
                bundled_train_path)
        for path in user_dataset_paths or ():
            seeded["user"] += self.ingest_user_dataset(path)
        return seeded

    def close(self) -> None:
        self.negative.close()
        self.store.close()

    def __enter__(self) -> "CentralExecutive":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "CentralExecutive", "ObrainStore", "NegativeMemory", "Record",
    "RecallHit", "IterateResult", "UserFiles", "ensure_user_files",
    "load_user_files", "soul_sink_payload", "hdc_signature",
    "hdc_cosine", "KINDS", "KIND_BUNDLED", "KIND_USER_DATASET",
    "KIND_COMPLETION", "KIND_USER_FACT", "KIND_NEGATIVE",
    "HDC_DIM", "SOUL_SINK_SLOTS",
]
