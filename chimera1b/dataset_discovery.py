"""Discovery + optional download of the unified base dataset.

The base dataset ships *next to* the app (it is far too large to commit
to git or embed in the executable): a ``dataset/`` folder containing
``manifest.json``, ``base/train.jsonl.gz``, ``base/val.jsonl.gz``,
``sample.jsonl``, ``DATASET_CARD.md`` and ``audit_receipts.json``.
Rows are ``{"prompt", "completion"}`` or ``{"text"}`` plus ``bucket``,
``source``, ``license``, ``verified`` and optional
``image_ref``/``audio_ref``.  See ``dataset/DATASET_CARD.md`` for
provenance and per-source licenses.

Search order (first usable candidate wins; documented in README and
docs/ARCHITECTURE.md):

1. ``$STANBEYOND_CHIMERA_DATASET`` -- a dataset directory, or a direct
   path to its ``manifest.json``.  When set it is authoritative: an
   invalid value is reported, not silently skipped.
2. ``./dataset/`` (current working directory).
3. ``./data/base/`` (current working directory).
4. Next to the executable: ``<sys.executable dir>/dataset/`` and, for
   PyInstaller onefile builds, ``<sys._MEIPASS>/dataset/``.
5. Per-user data dir: ``~/.stanbeyond-chimera/dataset/`` (Windows:
   ``%LOCALAPPDATA%\\STANBEYOND-Chimera\\dataset\\``).
6. Repo-relative ``dataset/`` (parent of this package) -- the
   source-checkout layout.

A candidate is usable when it contains ``manifest.json`` or
``base/train.jsonl.gz``.  A missing/corrupt/invalid manifest never
crashes discovery: if the train file is present the dataset is still
usable (status says the manifest is missing/corrupt); otherwise the
status explains what is wrong.  Hash verification against the
manifest is available via :func:`verify_hashes` but is *not* run by
default (the files are large; the GUI exposes it as a button).

Some sources are manifest-only (``bundled: false`` in the manifest --
not redistributed in the bundle).  :func:`list_manifest_only_sources`
lists them and :func:`download_manifest_source` fetches one directly
from Hugging Face into a local cache as unified JSONL, capped at
``max_rows`` (default 20,000).  It uses the ``datasets``/``huggingface_hub``
streaming path when installed, otherwise the public HF datasets-server
rows API over stdlib ``urllib`` -- no extra dependency required.

NonCommercial-licensed rows are included in the bundle with their
per-row ``license`` field preserved, so the dataset as a whole is not
MIT / not for commercial use where NC rows are included (see
``NC_NOTICE``; the trainer can exclude NC rows by license field).
No-license/gated sources stay out of the shipped bundle (the lawful
subset); ``complete_local_dataset`` ("Complete the dataset") downloads
them on the user's machine and merges one full local unified file.

Pure stdlib; importing this module needs no display and no torch.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

ENV_VAR = "STANBEYOND_CHIMERA_DATASET"
MANIFEST_NAME = "manifest.json"
TRAIN_REL = os.path.join("base", "train.jsonl.gz")
VAL_REL = os.path.join("base", "val.jsonl.gz")
DEFAULT_DOWNLOAD_CAP = 20000
DATASETS_SERVER = "https://datasets-server.huggingface.co"

#: Sources known to be manifest-only (not bundled) even before a
#: manifest is found, so the GUI can still offer the downloads.
#: The manifest, when present, is the authority and overrides this.
KNOWN_MANIFEST_ONLY_SOURCES = [
    {"id": "pavanmanishd/pybytecode-decompile", "bundled": False},
    {"id": "jeweled/decompile-sft-trajectories", "bundled": False},
    {"id": "lukas-slif/x86-64-decompilation-grpo-train", "bundled": False},
    {"id": "open-r1/OpenThoughts-114k-math", "bundled": False},
]


def human_bytes(n: Optional[float]) -> str:
    if n is None:
        return "unknown size"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # pragma: no cover


def user_data_dataset_dir(home: Optional[Path] = None,
                          system: Optional[str] = None,
                          localappdata: Optional[str] = None) -> Path:
    """Per-user dataset location (search-order step 5)."""
    system = system or platform.system()
    if system == "Windows":
        base = localappdata or os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "STANBEYOND-Chimera" / "dataset"
        home = home or Path.home()
        return home / "AppData" / "Local" / "STANBEYOND-Chimera" / "dataset"
    home = home or Path.home()
    return home / ".stanbeyond-chimera" / "dataset"


def default_cache_dir() -> Path:
    """Where manifest-only downloads land (next to the user dataset)."""
    return user_data_dataset_dir().parent / "cache"


def candidate_dirs(env: Optional[dict] = None,
                   cwd: Optional[Path] = None,
                   exe_dir: Optional[Path] = None,
                   meipass: Optional[Path] = None,
                   home: Optional[Path] = None,
                   system: Optional[str] = None,
                   localappdata: Optional[str] = None,
                   package_parent: Optional[Path] = None
                   ) -> list[tuple[str, Path]]:
    """(label, directory) candidates in search order, env var first.

    Every location is injectable so tests never touch the real
    filesystem layout.  The env-var entry is present only when set.
    """
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else Path(cwd)
    if exe_dir is None:
        exe_dir = Path(sys.executable).resolve().parent
    if meipass is None:
        meipass = getattr(sys, "_MEIPASS", None)
    if package_parent is None:
        package_parent = Path(__file__).resolve().parent.parent
    out: list[tuple[str, Path]] = []
    raw = (env.get(ENV_VAR) or "").strip()
    if raw:
        p = Path(raw).expanduser()
        if p.name == MANIFEST_NAME:
            p = p.parent
        out.append((f"${ENV_VAR}", p))
    out.append(("./dataset", cwd / "dataset"))
    out.append(("./data/base", cwd / "data" / "base"))
    out.append(("next to executable", Path(exe_dir) / "dataset"))
    if meipass:
        out.append(("PyInstaller bundle", Path(meipass) / "dataset"))
    out.append(("user data dir",
                user_data_dataset_dir(home, system, localappdata)))
    out.append(("repo-relative", Path(package_parent) / "dataset"))
    # De-duplicate identical paths, keeping the earliest (highest
    # priority) label -- e.g. cwd == repo root.
    seen: set[str] = set()
    deduped = []
    for label, path in out:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            deduped.append((label, path))
    return deduped


@dataclass
class DatasetDiscovery:
    """Result of :func:`discover`.  ``found`` means trainable data is
    present; ``status`` always explains the outcome in plain words."""
    found: bool = False
    status: str = "not_found"
    message: str = "Base dataset not found."
    dataset_dir: Optional[str] = None
    origin: Optional[str] = None          # which search step matched
    manifest: Optional[dict] = None
    manifest_error: Optional[str] = None
    train_path: Optional[str] = None
    val_path: Optional[str] = None
    total_rows: Optional[int] = None
    total_bytes: Optional[int] = None
    sources: list = field(default_factory=list)
    buckets: dict = field(default_factory=dict)
    searched: list = field(default_factory=list)

    @property
    def name(self) -> Optional[str]:
        return (self.manifest or {}).get("name")

    @property
    def version(self) -> Optional[str]:
        return (self.manifest or {}).get("version")

    @property
    def bundled_sources(self) -> list:
        return [s for s in self.sources if s.get("bundled")]

    @property
    def manifest_only_sources(self) -> list:
        return list_manifest_only_sources(self.manifest)

    def summary_line(self) -> str:
        """One line for the GUI status / logs."""
        if not self.found:
            return ("Base dataset not found -- place the dataset/ folder "
                    "next to the app (or set "
                    f"${ENV_VAR}).")
        name = self.name or "base dataset"
        version = f" v{self.version}" if self.version else ""
        rows = (f"{self.total_rows:,} rows"
                if self.total_rows is not None else "row count unknown")
        line = (f"{name}{version}: {rows}, {human_bytes(self.total_bytes)}"
                f" ({self.dataset_dir})")
        if self.manifest_error:
            line += f" [warning: {self.manifest_error}]"
        return line

    def to_dict(self) -> dict:
        return {
            "found": self.found, "status": self.status,
            "message": self.message, "dataset_dir": self.dataset_dir,
            "origin": self.origin, "train_path": self.train_path,
            "val_path": self.val_path, "total_rows": self.total_rows,
            "total_bytes": self.total_bytes,
            "name": self.name, "version": self.version,
            "sources": self.sources, "buckets": self.buckets,
            "manifest_error": self.manifest_error,
            "searched": self.searched,
        }


def _validate_manifest(manifest) -> Optional[str]:
    """Minimal schema check; returns an error string or None."""
    if not isinstance(manifest, dict):
        return "manifest is not a JSON object"
    for key in ("name", "version", "files"):
        if key not in manifest:
            return f"manifest is missing required key {key!r}"
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        return "manifest 'files' must be a non-empty list"
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or "path" not in entry \
                or entry.get("split") not in ("train", "val"):
            return ("manifest file entries need 'path' and "
                    "split 'train'/'val'")
    if "sources" in manifest and not isinstance(manifest["sources"], list):
        return "manifest 'sources' must be a list"
    if "buckets" in manifest and not isinstance(manifest["buckets"], dict):
        return "manifest 'buckets' must be an object"
    return None


def _inspect_dir(path: Path) -> Optional[DatasetDiscovery]:
    """Evaluate one candidate dir; None means 'nothing here, keep
    searching' (no manifest and no train file)."""
    manifest_path = path / MANIFEST_NAME
    train_default = path / TRAIN_REL
    if not manifest_path.is_file() and not train_default.is_file():
        return None
    result = DatasetDiscovery(dataset_dir=str(path))
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            result.manifest_error = f"manifest.json is corrupt: {exc}"
        if manifest is not None:
            error = _validate_manifest(manifest)
            if error:
                result.manifest_error = error
                manifest = None
    else:
        result.manifest_error = "manifest.json is missing"
    result.manifest = manifest

    train_path = val_path = None
    total_bytes = 0
    if manifest is not None:
        for entry in manifest["files"]:
            full = path / entry["path"]
            if entry["split"] == "train" and train_path is None:
                train_path = full
            if entry["split"] == "val" and val_path is None:
                val_path = full
            total_bytes += int(entry.get("bytes") or 0) or (
                full.stat().st_size if full.is_file() else 0)
        result.total_rows = manifest.get("total_rows")
        result.sources = list(manifest.get("sources") or [])
        result.buckets = dict(manifest.get("buckets") or {})
    if train_path is None and train_default.is_file():
        train_path = train_default
    if val_path is None and (path / VAL_REL).is_file():
        val_path = path / VAL_REL
    if not total_bytes:
        total_bytes = sum(
            p.stat().st_size for p in (train_path, val_path)
            if p is not None and p.is_file())
    result.total_bytes = total_bytes or None
    result.train_path = str(train_path) if train_path else None
    result.val_path = str(val_path) if val_path else None

    if train_path is not None and train_path.is_file():
        result.found = True
        result.status = "ok" if manifest is not None else (
            "manifest_corrupt" if result.manifest_error
            and "corrupt" in result.manifest_error
            else "manifest_missing")
        result.message = result.summary_line()
    else:
        result.found = False
        result.status = "data_missing"
        result.message = (
            f"Dataset folder found at {path} but the train file "
            f"({result.train_path or TRAIN_REL}) is missing -- "
            "re-extract the dataset archive.")
        if result.manifest_error:
            result.message += f" Also: {result.manifest_error}."
    return result


def discover(**kwargs) -> DatasetDiscovery:
    """Search for the base dataset (order in the module docstring).

    Keyword arguments are forwarded to :func:`candidate_dirs` so tests
    (and the GUI) can inject locations.  Never raises for a missing or
    corrupt dataset -- inspect ``found``/``status``/``message``.
    """
    candidates = candidate_dirs(**kwargs)
    searched = [str(p) for _label, p in candidates]
    env_authoritative = bool(candidates) and \
        candidates[0][0] == f"${ENV_VAR}"
    for label, path in candidates:
        result = _inspect_dir(path)
        if result is not None:
            result.origin = label
            result.searched = searched
            return result
        if env_authoritative and label == f"${ENV_VAR}":
            return DatasetDiscovery(
                found=False, status="env_invalid",
                message=(f"${ENV_VAR} points at {path}, which contains "
                         "neither manifest.json nor base/train.jsonl.gz."),
                dataset_dir=str(path), origin=label, searched=searched)
    return DatasetDiscovery(
        found=False, status="not_found",
        message=("Base dataset not found. Searched: "
                 + "; ".join(searched)
                 + ". Place the dataset/ folder next to the app or set "
                 f"${ENV_VAR}."),
        searched=searched)


def verify_hashes(discovery: Optional[DatasetDiscovery] = None,
                  dataset_dir: Optional[str] = None,
                  manifest: Optional[dict] = None) -> list[dict]:
    """sha256-check every manifest file.  Explicit/opt-in only -- the
    files are large, so this never runs at GUI startup.  Returns one
    dict per file: {path, ok, expected, actual, error}."""
    if discovery is not None:
        dataset_dir = dataset_dir or discovery.dataset_dir
        manifest = manifest or discovery.manifest
    if not dataset_dir or not manifest:
        return [{"path": None, "ok": False, "expected": None,
                 "actual": None,
                 "error": "no manifest to verify against"}]
    results = []
    for entry in manifest.get("files") or []:
        rel = entry.get("path")
        full = Path(dataset_dir) / str(rel)
        expected = entry.get("sha256")
        row = {"path": rel, "ok": False, "expected": expected,
               "actual": None, "error": None}
        if not full.is_file():
            row["error"] = "file missing"
        elif not expected:
            row["error"] = "manifest has no sha256 for this file"
        else:
            digest = hashlib.sha256()
            with open(full, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            row["actual"] = digest.hexdigest()
            row["ok"] = row["actual"].lower() == str(expected).lower()
            if not row["ok"]:
                row["error"] = "sha256 mismatch"
        results.append(row)
    return results


def list_manifest_only_sources(manifest: Optional[dict]) -> list[dict]:
    """Sources listed in the manifest but not bundled (direct-from-HF
    downloads).  With no manifest, the known manifest-only set is
    returned so the GUI can still offer them."""
    sources = (manifest or {}).get("sources") or []
    only = [dict(s) for s in sources if not s.get("bundled")]
    if only:
        return only
    if sources:
        return []
    return [dict(s) for s in KNOWN_MANIFEST_ONLY_SOURCES]


# ---------------------------------------------------------------------------
# Manifest-only download (direct from Hugging Face into a local cache)
# ---------------------------------------------------------------------------

_PROMPT_KEYS = ("prompt", "instruction", "question", "input", "problem")
_COMPLETION_KEYS = ("completion", "response", "answer", "output",
                    "solution", "generated_text")
_TEXT_KEYS = ("text", "content", "code", "document")


def convert_row(row: dict, source_id: str,
                source_meta: Optional[dict] = None) -> Optional[dict]:
    """One upstream row -> unified record, or None if unusable."""
    if not isinstance(row, dict):
        return None
    meta = source_meta or {}
    record: dict = {}
    prompt = next((row[k] for k in _PROMPT_KEYS
                   if isinstance(row.get(k), str) and row[k].strip()),
                  None)
    completion = next((row[k] for k in _COMPLETION_KEYS
                       if isinstance(row.get(k), str) and row[k].strip()),
                      None)
    if prompt and completion:
        record["prompt"] = prompt
        record["completion"] = completion
    else:
        text = next((row[k] for k in _TEXT_KEYS
                     if isinstance(row.get(k), str) and row[k].strip()),
                    None)
        if text is None and (prompt or completion):
            text = "\n\n".join(x for x in (prompt, completion) if x)
        if text is None:
            # Last resort: keep the row as JSON text rather than
            # silently dropping data the user asked to download.
            text = json.dumps(row, ensure_ascii=False, sort_keys=True)
            if text in ("{}", "[]"):
                return None
        record["text"] = text
    record["bucket"] = meta.get("bucket") or "manifest_only"
    record["source"] = source_id
    record["license"] = meta.get("license") or "see upstream dataset card"
    record["verified"] = False
    return record


def _default_fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "stanbeyond-looped-chimera-1b"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _rows_via_datasets_server(source_id: str, max_rows: int,
                              fetch: Callable[[str], bytes]
                              ) -> list[dict]:
    """HF datasets-server rows API (stdlib only).  ``fetch`` is
    injectable so tests run with no network."""
    quoted = urllib.parse.quote(source_id, safe="")
    splits = json.loads(fetch(
        f"{DATASETS_SERVER}/splits?dataset={quoted}").decode("utf-8"))
    entries = splits.get("splits") or []
    if not entries:
        raise RuntimeError(
            f"Hugging Face datasets-server lists no splits for "
            f"{source_id!r} (gated, script-based, or not converted). "
            "Download it manually from huggingface.co and add the file "
            "as a user dataset instead.")
    entry = next((e for e in entries if e.get("split") == "train"),
                 entries[0])
    config = urllib.parse.quote(str(entry.get("config", "default")),
                                 safe="")
    split = urllib.parse.quote(str(entry.get("split", "train")), safe="")
    rows: list[dict] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        url = (f"{DATASETS_SERVER}/rows?dataset={quoted}"
               f"&config={config}&split={split}"
               f"&offset={offset}&length={length}")
        payload = json.loads(fetch(url).decode("utf-8"))
        batch = payload.get("rows") or []
        if not batch:
            break
        rows.extend(item.get("row") or {} for item in batch)
        offset += len(batch)
        total = payload.get("num_rows_total")
        if total is not None and offset >= int(total):
            break
    return rows[:max_rows]


def _rows_via_datasets_library(source_id: str, max_rows: int
                               ) -> Optional[list[dict]]:
    """Streaming via ``datasets`` (which uses ``huggingface_hub``)
    when installed; None when it is not."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return None
    stream = load_dataset(source_id, split="train", streaming=True)
    rows = []
    for row in stream:
        rows.append(dict(row))
        if len(rows) >= max_rows:
            break
    return rows


def download_manifest_source(source_id: str,
                             cache_dir: Optional[str] = None,
                             max_rows: int = DEFAULT_DOWNLOAD_CAP,
                             manifest: Optional[dict] = None,
                             fetch: Optional[Callable[[str], bytes]] = None
                             ) -> dict:
    """Download one manifest-only source from Hugging Face into
    ``cache_dir`` as unified JSONL (capped at ``max_rows``, default
    20,000 -- these are optional extras, not the base dataset).

    Returns {path, rows, source_id, capped, max_rows}.  Raises
    RuntimeError with a plain explanation on network/conversion
    failure; never leaves a partial file behind.
    """
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    meta = next((s for s in (manifest or {}).get("sources") or []
                 if s.get("id") == source_id), None)
    try:
        if fetch is not None:
            raw_rows = _rows_via_datasets_server(source_id, max_rows, fetch)
        else:
            raw_rows = _rows_via_datasets_library(source_id, max_rows)
            if raw_rows is None:
                raw_rows = _rows_via_datasets_server(
                    source_id, max_rows, _default_fetch)
    except RuntimeError:
        raise
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Could not download {source_id!r} from Hugging Face: "
            f"{type(exc).__name__}: {exc}. Check the network "
            "connection, or download it manually from huggingface.co "
            "and add the file as a user dataset.") from exc
    records = [r for r in (convert_row(row, source_id, meta)
                           for row in raw_rows) if r is not None]
    if not records:
        raise RuntimeError(
            f"{source_id!r} returned no usable rows; nothing cached.")
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", source_id)
    path = cache / f"{safe}.jsonl"
    tmp = cache / f".{safe}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return {"path": str(path), "rows": len(records),
            "source_id": source_id, "capped": len(raw_rows) >= max_rows,
            "max_rows": max_rows}


def count_gzip_rows(path: str) -> int:
    """Row count of a .jsonl.gz (diagnostics; reads the whole file)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


# ---------------------------------------------------------------------------
# NonCommercial licensing
# ---------------------------------------------------------------------------

#: Prominent notice shown whenever the base dataset is detected.
#: NC-licensed rows ARE included in the bundle (per-row ``license``
#: preserved); that makes the dataset as a whole not-MIT.
NC_NOTICE = (
    "LICENSE NOTICE: portions of this dataset are NonCommercial-only "
    "(per-row license field preserved). The dataset as a whole is NOT "
    "MIT and is not for commercial use where NonCommercial rows are "
    "included. Commercial users: tick \"Exclude NonCommercial rows\" "
    "(rows are filtered by their license field at load time), or "
    "filter the files by the license field yourself.")

_NC_PATTERN = re.compile(
    r"(non[-\s]?commercial|[-_/]nc[-_/]|[-_/]nc$|^nc[-_/]|\bnc\b)",
    re.IGNORECASE)


def is_noncommercial_license(license_value) -> bool:
    """True for NC license strings: CC-BY-NC*, *-NC-SA/ND,
    'NonCommercial', etc.  MIT/Apache/CC-BY/CC0 are False."""
    if not license_value or not isinstance(license_value, str):
        return False
    return bool(_NC_PATTERN.search(license_value.strip()))


def noncommercial_sources(manifest: Optional[dict],
                          bundled_only: bool = True) -> list[dict]:
    """Manifest sources whose license is NonCommercial."""
    return [dict(s) for s in (manifest or {}).get("sources") or []
            if is_noncommercial_license(s.get("license"))
            and (s.get("bundled") or not bundled_only)]


def dataset_has_noncommercial(manifest: Optional[dict]) -> bool:
    return bool(noncommercial_sources(manifest))


# ---------------------------------------------------------------------------
# Local completion: no-license/gated sources, downloaded on the user's
# machine and merged into one local unified file.
#
# The shipped bundle is the lawful subset.  Sources that cannot be
# redistributed (no license / gated) stay out of it; the manifest lists
# them with bundled=false, local_completion=true.  "Complete the
# dataset" downloads those directly from Hugging Face on the user's own
# machine and merges them with the bundled rows into ONE local file
# (the full unified dataset), deduplicated.
#
# If chimera1b.dataset_builder provides complete_local(dataset_dir,
# cache_dir, max_rows_per_source, fetch) it is used (it can apply the
# full refusal filter); otherwise the built-in merge below runs:
# existing download conversion + exact dedupe + a refusal-marker
# heuristic only when the builder exposes a refusal predicate
# (is_refusal / contains_refusal / refusal_filter).
# ---------------------------------------------------------------------------

def list_local_completion_sources(manifest: Optional[dict]) -> list[dict]:
    """Sources to fetch for local completion: manifest entries with
    ``bundled=false`` and ``local_completion=true``.  With no manifest,
    the known manifest-only set is returned as the candidate list."""
    sources = (manifest or {}).get("sources") or []
    if sources:
        return [dict(s) for s in sources
                if not s.get("bundled") and s.get("local_completion")]
    return [dict(s, local_completion=True)
            for s in KNOWN_MANIFEST_ONLY_SOURCES]


def local_complete_path() -> Path:
    """The one local unified file produced by completion."""
    return (user_data_dataset_dir().parent / "dataset-complete"
            / "train.jsonl.gz")


def _row_key(record: dict) -> str:
    text = "\x00".join(str(record.get(k) or "")
                        for k in ("prompt", "completion", "text"))
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()


def _builder_refusal_predicate():
    try:
        from . import dataset_builder  # type: ignore
    except ImportError:
        return None
    for name in ("is_refusal", "contains_refusal", "refusal_filter"):
        fn = getattr(dataset_builder, name, None)
        if callable(fn):
            return fn
    return None


def _is_refusal(predicate, record: dict) -> bool:
    try:
        return bool(predicate(record))
    except TypeError:
        text = record.get("completion") or record.get("text") or ""
        return bool(predicate(text))


def complete_local_dataset(discovery: Optional[DatasetDiscovery] = None,
                           output_path: Optional[str] = None,
                           cache_dir: Optional[str] = None,
                           max_rows_per_source: int = DEFAULT_DOWNLOAD_CAP,
                           fetch: Optional[Callable[[str], bytes]] = None,
                           status: Optional[Callable[[str], None]] = None
                           ) -> dict:
    """Download local-completion sources and merge everything (bundled
    base rows + downloads) into one local unified JSONL.gz.

    Returns {path, rows_total, rows_base, rows_added, rows_deduped,
    rows_refusal_removed, sources: [{id, rows, error}], complete}.
    A source that fails (e.g. gated) is recorded and the rest still
    merge; ``complete`` is False then.  Raises ValueError when no base
    dataset is detected (completion merges *into* the base set).
    """
    if discovery is None:
        discovery = discover()
    if not discovery.found or not discovery.train_path:
        raise ValueError(
            "Cannot complete the dataset: no bundled base dataset "
            f"detected ({discovery.message})")
    # Prefer the builder's implementation when it exists (full refusal
    # filtering/dedupe); fall back to the built-in merge below.
    try:
        from . import dataset_builder  # type: ignore
    except ImportError:
        dataset_builder = None
    builder_fn = getattr(dataset_builder, "complete_local", None) \
        if dataset_builder is not None else None
    if callable(builder_fn):
        try:
            result = builder_fn(
                dataset_dir=discovery.dataset_dir,
                output_path=output_path or str(local_complete_path()),
                cache_dir=cache_dir,
                max_rows_per_source=max_rows_per_source, fetch=fetch)
            if isinstance(result, dict) and result.get("path"):
                result.setdefault("builder", "dataset_builder.complete_local")
                return result
        except Exception as exc:  # fall through to built-in merge
            if status is not None:
                status(f"dataset_builder.complete_local unavailable "
                       f"({exc}); using built-in merge.")

    sources = list_local_completion_sources(discovery.manifest)
    out = Path(output_path) if output_path else local_complete_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    refusal = _builder_refusal_predicate()

    seen: set[str] = set()
    rows_base = rows_added = rows_deduped = rows_refusal = 0
    source_reports = []
    tmp = out.with_suffix(out.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        opener = gzip.open if discovery.train_path.endswith(".gz") \
            else open
        with opener(discovery.train_path, "rt", encoding="utf-8") as base:
            for line in base:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                seen.add(_row_key(record))
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                rows_base += 1
        for source in sources:
            source_id = source.get("id", "")
            if status is not None:
                status(f"Downloading {source_id} from Hugging Face...")
            try:
                downloaded = download_manifest_source(
                    source_id, cache_dir=str(cache),
                    max_rows=max_rows_per_source,
                    manifest=discovery.manifest, fetch=fetch)
            except Exception as exc:
                source_reports.append({"id": source_id, "rows": 0,
                                       "error": str(exc)})
                continue
            added = 0
            with open(downloaded["path"], "r", encoding="utf-8") as dl:
                for line in dl:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if refusal is not None and _is_refusal(refusal,
                                                          record):
                        rows_refusal += 1
                        continue
                    key = _row_key(record)
                    if key in seen:
                        rows_deduped += 1
                        continue
                    seen.add(key)
                    fh.write(json.dumps(record, ensure_ascii=False)
                             + "\n")
                    added += 1
            rows_added += added
            source_reports.append({"id": source_id, "rows": added,
                                   "error": None})
    os.replace(tmp, out)
    complete = all(s["error"] is None for s in source_reports)
    result = {"path": str(out), "rows_total": rows_base + rows_added,
              "rows_base": rows_base, "rows_added": rows_added,
              "rows_deduped": rows_deduped,
              "rows_refusal_removed": rows_refusal,
              "sources": source_reports, "complete": complete,
              "builder": "built-in merge (dataset_discovery)"}
    receipt = out.parent / "completion_receipt.json"
    receipt.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if status is not None:
        status(f"Local unified dataset: {result['rows_total']:,} rows "
               f"({rows_base:,} bundled + {rows_added:,} downloaded, "
               f"{rows_deduped:,} duplicates removed) -> {out}")
    return result
