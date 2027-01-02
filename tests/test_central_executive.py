"""CentralExecutive tests: exact recall, ingestion, gating, identity."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from chimera1b.central_executive import (
    KIND_BUNDLED, KIND_COMPLETION, KIND_USER_DATASET, KIND_USER_FACT,
    CentralExecutive, NegativeMemory, ObrainStore, Record,
    ensure_user_files, hdc_cosine, hdc_signature, load_user_files,
    soul_sink_payload)


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def executive(self, name="brain.obrain"):
        return CentralExecutive(self.dir / name)


class TestObrainStore(_Tmp):
    def test_exact_round_trip_unicode_and_newlines(self):
        text = "Exact téxt ✓\nsecond line\t<calc>2+2</calc>  trailing  "
        with ObrainStore(self.dir / "a.obrain") as store:
            store.append(Record("r1", KIND_USER_FACT, text, {"k": 1}))
            self.assertEqual(store.get_exact("r1"), text)
            self.assertEqual(store.get_exact("r1").encode("utf-8"),
                             text.encode("utf-8"))
            self.assertIsNone(store.get_exact("missing"))

    def test_index_rebuild_when_sidecar_deleted(self):
        path = self.dir / "a.obrain"
        with ObrainStore(path) as store:
            store.append(Record("r1", KIND_USER_FACT, "alpha fact"))
            store.append(Record("r2", KIND_USER_FACT, "beta fact"))
        Path(str(path) + ".idx").unlink()
        with ObrainStore(path) as store:
            self.assertEqual(len(store), 2)
            self.assertEqual(store.get_exact("r2"), "beta fact")


class TestIngestion(_Tmp):
    def test_all_kinds_tagged(self):
        bundled = self.dir / "train.jsonl.gz"
        with gzip.open(bundled, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"prompt": "What is a delta rule?",
                                 "completion": "A gated update rule.",
                                 "source": "src-a"}) + "\n")
            fh.write(json.dumps({"text": "RWKV state is recurrent."}) + "\n")
        user = self.dir / "mine.jsonl"
        user.write_text(json.dumps(
            {"text": "My game uses a voxel chunk mesher."}) + "\n",
            encoding="utf-8")
        with self.executive() as ce:
            self.assertEqual(ce.ingest_bundled_dataset(bundled), 2)
            self.assertEqual(ce.ingest_user_dataset(user), 1)
            fact_id = ce.add_fact("Stanley trains on an RTX 3070.")
            comp_id = ce.write_back("2+2?", "4", verified=True)
            kinds = {rec.kind for rec in ce.store.records()}
            self.assertEqual(kinds, {KIND_BUNDLED, KIND_USER_DATASET,
                                     KIND_USER_FACT, KIND_COMPLETION})
            self.assertEqual(ce.get_record(fact_id).kind, KIND_USER_FACT)
            self.assertIn("4", ce.get_exact(comp_id))
            hits = ce.recall("voxel chunk mesher")
            self.assertEqual(hits[0].kind, KIND_USER_DATASET)

    def test_user_text_dataset_paragraphs(self):
        notes = self.dir / "notes.md"
        notes.write_text("First paragraph about shaders.\n\n"
                         "Second paragraph about physics.\n",
                         encoding="utf-8")
        with self.executive() as ce:
            self.assertEqual(ce.ingest_user_dataset(notes), 2)
            self.assertIsNotNone(ce.recall("shaders"))


class TestRecall(_Tmp):
    def test_cold_path_returns_none_warm_returns_hits(self):
        with self.executive() as ce:
            ce.add_fact("The gated delta rule updates a matrix state.")
            ce.add_fact("Godot scenes are node trees.")
            self.assertIsNone(ce.recall("quantum chromodynamics lattice"))
            self.assertIsNone(ce.recall("gated delta", threshold=999.0))
            hits = ce.recall("gated delta rule matrix")
            self.assertIsNotNone(hits)
            self.assertIn("delta", hits[0].text)

    def test_iterate_refines_and_accumulates(self):
        with self.executive() as ce:
            ce.add_fact("Delta rule memory uses a matrix state update.")
            ce.add_fact("Matrix state recall is exact from disk storage.")
            ce.add_fact("Unrelated cooking recipe for pancakes.")
            result = ce.iterate("delta rule memory", rounds=3, k=5)
            self.assertGreaterEqual(result.rounds_used, 1)
            self.assertTrue(result.hits)
            ids = [h.id for h in result.hits]
            self.assertEqual(len(ids), len(set(ids)))  # deduped
            cold = ce.iterate("zzzqqq nonexistent terms", rounds=3)
            self.assertEqual(cold.hits, [])


class TestWriteBackAndNegative(_Tmp):
    def test_unverified_completion_refused(self):
        with self.executive() as ce:
            self.assertIsNone(ce.write_back("q", "unchecked answer",
                                            verified=False))
            self.assertEqual(len(ce), 0)
            rid = ce.write_back("q", "checked answer", verified=True)
            self.assertIsNotNone(rid)
            self.assertEqual(len(ce), 1)

    def test_negative_memory_warning(self):
        with self.executive() as ce:
            ce.record_failure("dividing by zero in the physics step",
                              reason="crashed the simulation")
            warnings = ce.warning_for("physics step dividing by zero")
            self.assertTrue(warnings)
            self.assertEqual(warnings[0].metadata["reason"],
                             "crashed the simulation")
            self.assertEqual(ce.warning_for("baking bread at home"), [])

    def test_negative_memory_standalone_persistence(self):
        path = self.dir / "neg.obrain"
        neg = NegativeMemory(path)
        neg.add("infinite loop in the mesher", "froze the editor")
        neg.close()
        neg2 = NegativeMemory(path)
        self.assertTrue(neg2.warns("mesher infinite loop"))
        neg2.close()


class TestHDC(_Tmp):
    def test_signature_deterministic_and_similarity_ordered(self):
        a = hdc_signature("gated delta rule matrix state")
        b = hdc_signature("gated delta rule matrix state")
        self.assertAlmostEqual(hdc_cosine(a, b), 1.0, places=6)
        near = hdc_cosine(a, hdc_signature("delta rule matrix memory"))
        far = hdc_cosine(a, hdc_signature("pancake recipe butter flour"))
        self.assertGreater(near, far)


class TestUserFiles(_Tmp):
    def test_ensure_creates_templates_without_overwriting(self):
        paths = ensure_user_files(self.dir / "identity")
        self.assertEqual(set(paths),
                         {"Soul.md", "Memory.md", "Personality.md"})
        for path in paths.values():
            self.assertTrue(path.exists())
        paths["Soul.md"].write_text("# Soul\n\nI am Orion.\n",
                                     encoding="utf-8")
        ensure_user_files(self.dir / "identity")
        self.assertIn("Orion", paths["Soul.md"].read_text(encoding="utf-8"))

    def test_load_anchor_and_sink_payload(self):
        ident = self.dir / "identity"
        paths = ensure_user_files(ident)
        paths["Soul.md"].write_text(
            "# Soul\n\nCore identity paragraph.\n\nValues paragraph.\n\n"
            "Purpose paragraph.\n\nExtra paragraph.\n\nOverflow one.\n",
            encoding="utf-8")
        files = load_user_files(ident)
        self.assertIn("[Soul]", files.anchor_text)
        self.assertIn("Core identity", files.anchor_text)
        self.assertIn("[Personality]", files.anchor_text)
        payload = soul_sink_payload(files.soul)
        self.assertEqual(len(payload), 4)
        self.assertTrue(all(p["pinned"] for p in payload))
        joined = "\n".join(p["text"] for p in payload)
        for para in ("Core identity", "Values", "Purpose", "Overflow"):
            self.assertIn(para, joined)

    def test_executive_identity_integration(self):
        with self.executive() as ce:
            files = ce.load_identity(self.dir / "identity")
            self.assertEqual(ce.anchor_text(), files.anchor_text)
            slots = ce.soul_sink_slots()
            self.assertEqual(len(slots), 4)
            self.assertEqual([s["slot"] for s in slots], [0, 1, 2, 3])


class TestPersistence(_Tmp):
    def test_reopen_recalls_everything(self):
        path = self.dir / "brain.obrain"
        with CentralExecutive(path) as ce:
            fact_id = ce.add_fact("Exact recall survives reopening.")
            ce.write_back("capital of France?", "Paris", verified=True)
            ce.record_failure("hallucinated citation pattern", "unverified")
        with CentralExecutive(path) as ce:
            self.assertEqual(len(ce), 2)
            self.assertEqual(ce.get_exact(fact_id),
                             "Exact recall survives reopening.")
            self.assertIsNotNone(ce.recall("capital France Paris"))
            self.assertTrue(ce.warning_for("hallucinated citation"))
            self.assertGreater(ce.similarity(
                "exact recall reopening", fact_id), 0.0)


if __name__ == "__main__":
    unittest.main()
