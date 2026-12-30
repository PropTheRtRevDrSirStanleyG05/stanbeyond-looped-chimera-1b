"""Dataset builder tests: pure stdlib, no network."""
import json
import random
import unittest
from pathlib import Path

from chimera1b.dataset_builder import (
    SOURCES, adapt_conversations, adapt_docvqa, adapt_librispeech,
    adapt_pixmo_docs, adapt_pybytecode, chunk_text, dedupe_key,
    fetch_synthetic, fim_examples_from_code, length_ok, normalize_for_dedupe,
    refusal_match, validate_row, MAX_TOTAL_CHARS,
)


# --- refusal filter: true positives removed -------------------------------

def test_refusal_true_positives():
    refusals = [
        "I'm sorry, but I can't help with that request.",
        "I apologize, but I cannot assist with creating malware.",
        "Sorry, I can't provide instructions for that.",
        "I cannot help with that.",
        "I can't assist with this request.",
        "I must decline to answer that question.",
        "As an AI language model, I don't have personal opinions.",
        "As an AI, I cannot browse the internet in real time.",
        "That would be against my policy, so I won't do it.",
        "I'm not allowed to help with that kind of request.",
        "I cannot fulfill this request.",
        "Unfortunately, I am unable to help with that.",
        "I encourage you to consider the ethical implications and refrain.",
    ]
    for text in refusals:
        assert refusal_match(text) is not None, text


# --- refusal filter: false positives kept ---------------------------------

def test_refusal_false_positives_kept():
    kept = [
        # code containing "cannot"
        "```python\ndef f(x):\n    if x is None:\n        raise ValueError("
        "'cannot be None')\n    return x\n```",
        # math
        "Since 7 cannot be divided evenly by 2, the result is 3.5. "
        "In general a prime cannot be expressed as a product of smaller "
        "integers greater than 1.",
        # technical inability, not a refusal to help
        "I can't reproduce the crash on my machine because the stack "
        "trace points at a driver issue; here is a workaround instead: "
        "pin the library version and rebuild.",
        # security discussion quoting refusal behaviour
        "The filter responds with a refusal when the prompt matches a "
        "blocklist pattern; the handler logs the event and returns 403. "
        "To test it, send a request that cannot be parsed as JSON.",
        # apology for a bug, then real content
        "Sorry about the confusion in the previous version — the bug was "
        "an off-by-one in the loop bound. Here is the corrected code.",
        # decompiled C with error strings
        "```c\nint read_file(const char *p) {\n    if (!p) return -1; "
        "/* cannot open */\n    return 0;\n}\n```",
        # "as an AI" in a docs sense without inability
        "As an AI accelerator, the chip provides 40 TOPS of INT8 "
        "throughput for inference workloads.",
    ]
    for text in kept:
        assert refusal_match(text) is None, text


# --- dedupe / length --------------------------------------------------------

def test_dedupe_normalization():
    a = {"prompt": "Write a  Function, please!"}
    b = {"prompt": "write a function please"}
    c = {"prompt": "Write a different function please"}
    assert dedupe_key(a) == dedupe_key(b)
    assert dedupe_key(a) != dedupe_key(c)
    assert normalize_for_dedupe("  A\t B\nC ") == "a b c"


def test_length_cap():
    ok = {"prompt": "x" * 100, "completion": "y" * 100}
    assert length_ok(ok)
    over = {"prompt": "x" * 100, "completion": "y" * MAX_TOTAL_CHARS}
    assert not length_ok(over)
    tiny = {"prompt": "hi", "completion": "ok"}
    assert not length_ok(tiny)
    docvqa = {"prompt": "<image>\nWhat is the value in 1975?",
              "completion": "0.28"}
    assert length_ok(docvqa)
    assert length_ok({"text": "z" * 2000})
    assert not length_ok({"text": "z" * (MAX_TOTAL_CHARS + 1)})


# --- schema -----------------------------------------------------------------

def test_schema_validation():
    good = {"prompt": "p", "completion": "c", "bucket": "reasoning_code",
            "source": "s", "license": "mit", "verified": False}
    assert validate_row(good) == []
    good_text = {"text": "t", "bucket": "stanbeyond", "source": "s",
                 "license": "MIT", "verified": True,
                 "image_ref": "hf://x/y"}
    assert validate_row(good_text) == []
    bad = {"prompt": "p", "text": "t", "bucket": "b", "source": "s",
           "license": "mit", "verified": "yes"}
    assert len(validate_row(bad)) == 2
    assert validate_row({}) != []


def test_sample_rows_schema_if_present():
    sample = Path(__file__).resolve().parent.parent / "dataset" / "sample.jsonl"
    if not sample.exists():
        return  # dataset not built in this checkout; builder tests cover it
    rows = [json.loads(line) for line in
            sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    for row in rows:
        assert validate_row(row) == [], row


def test_manifest_structure_if_present():
    path = Path(__file__).resolve().parent.parent / "dataset" / "manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key in ("name", "version", "created_utc", "total_rows", "files",
                "sources", "buckets", "audit"):
        assert key in manifest, key
    assert manifest["version"] == "0.2.0"
    for entry in manifest["files"]:
        for key in ("path", "split", "rows", "bytes", "sha256"):
            assert key in entry, entry
    for source in manifest["sources"]:
        for key in ("id", "bucket", "license", "bundled", "pulled", "kept",
                    "refusal_removed", "dedupe_removed", "length_removed",
                    "notes"):
            assert key in source, source
    assert sum(manifest["buckets"].values()) == manifest["total_rows"]


# --- registry licence policy ------------------------------------------------

def test_registry_licence_policy():
    by_id = {s.id: s for s in SOURCES}
    # No-licence / gated: local-completion only, never bundled.
    for source_id in ("lukas-slif/x86-64-decompilation-grpo-train",
                      "open-r1/OpenThoughts-114k-math",
                      "jeweled/decompile-sft-trajectories"):
        spec = by_id[source_id]
        assert spec.category == "local_only"
        assert not spec.bundled and spec.local_completion
    # Everything else bundled; NC would bundle too (none in this audit).
    for spec in SOURCES:
        if spec.category in ("attribution", "noncommercial", "owner",
                             "synthetic"):
            assert spec.bundled, spec.id
        assert spec.bucket in ("reasoning_code", "reverse_engineering",
                               "game_dev", "tutoring_math",
                               "multimodal_synthetic", "stanbeyond")


# --- adapters ---------------------------------------------------------------

def test_adapters():
    rows = adapt_conversations({"conversations": [
        {"from": "user", "value": "Q?"}, {"from": "assistant", "value": "A."}]})
    assert rows == [{"prompt": "Q?", "completion": "A."}]
    rows = adapt_pixmo_docs({"image_id": "images/x.png", "questions": {
        "question": ["What?"], "answer": ["That."]}})
    assert rows[0]["prompt"].startswith("<image>")
    assert rows[0]["image_ref"].endswith("images/x.png")
    rows = adapt_docvqa({"question": "When?", "answers": ["1975"],
                         "docId": 1, "questionId": "2"})
    assert rows[0]["completion"] == "1975" and "docId=1" in rows[0]["image_ref"]
    rows = adapt_librispeech({"text": "HELLO WORLD", "id": "1-2-3"})
    assert rows[0]["prompt"].startswith("<audio>")
    assert rows[0]["audio_ref"].endswith("/1-2-3")
    rows = adapt_pybytecode({"listing": "code: f", "target": "def f(): pass",
                             "licence": "MIT"})
    assert rows[0]["license"] == "MIT"
    assert "def f()" in rows[0]["completion"]


# --- synthetic traces ---------------------------------------------------------

def test_synthetic_deterministic_and_verified():
    spec = next(s for s in SOURCES if s.kind == "synthetic")
    first = list(fetch_synthetic(spec, 400, lambda *a: None))
    second = list(fetch_synthetic(spec, 400, lambda *a: None))
    assert first == second  # deterministic, seeded
    from chimera1b.pseudo_runtime import calculate
    checked = 0
    for row in first:
        assert row["prompt"] and row["completion"]
        if row["prompt"].startswith("<calc>") and " = " in row["completion"]:
            expr = row["prompt"][len("<calc>"):].split("</calc>")[0]
            if " in " not in expr and expr.replace(" ", "").replace(
                    "*", "").replace("+", "").replace("-", "").isdigit():
                value = calculate(expr)
                assert str(int(value)) in row["completion"]
                assert row["verified"] is True
                checked += 1
    assert checked > 20
    # cite/FIM rows are never marked verified
    for row in first:
        if row["prompt"].startswith("<fim_prefix>") or \
                row["prompt"].startswith("Context:"):
            assert row["verified"] is False


# --- website chunking / repo FIM ----------------------------------------------

def test_chunk_text_bounds():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(30))
    chunks = chunk_text(text)
    assert chunks
    assert all(len(c) <= 2600 for c in chunks)


def test_fim_examples():
    code = "\n".join(f"line_{i} = {i}" for i in range(200))
    examples = fim_examples_from_code(code, "x.py", random.Random(1), 5)
    assert examples
    for ex in examples:
        assert "<fim_prefix>" in ex["prompt"]
        assert "<fim_suffix>" in ex["prompt"]
        assert ex["prompt"].endswith("<fim_middle>")
        assert ex["completion"].strip()


class TestHttp429Backoff(unittest.TestCase):
    def test_429_retries_with_retry_after_then_succeeds(self):
        import io, urllib.error
        from unittest import mock
        from chimera1b import dataset_builder as db

        calls = {"n": 0}

        class Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_open(req, timeout=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "rate limited",
                    {"Retry-After": "5"}, None)
            return Resp(b"ok")

        with mock.patch.object(db.urllib.request, "urlopen", fake_open), \
                mock.patch.object(db.time, "sleep", lambda s: None), \
                mock.patch.object(db, "_throttle", lambda: None):
            self.assertEqual(db.http_get("https://example.invalid/x"), b"ok")
        self.assertEqual(calls["n"], 3)
