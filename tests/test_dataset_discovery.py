"""Unified base dataset: discovery, mixing, manifest-only download.

No network, no torch, no display: temp-dir fixtures built to the fixed
manifest interface, mocked HF fetch.
"""

import gzip
import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

from chimera1b.dataset_discovery import (
    ENV_VAR, NC_NOTICE, candidate_dirs, complete_local_dataset,
    convert_row, dataset_has_noncommercial, discover,
    download_manifest_source, is_noncommercial_license,
    list_local_completion_sources, list_manifest_only_sources,
    noncommercial_sources, user_data_dataset_dir, verify_hashes)
from chimera1b.trainer import (TrainConfig, apply_weight, load_records,
                               load_training_records, pack_sequences,
                               record_to_ids)
from chimera1b.tokenizer import ByteHexTokenizer


def make_dataset(root: Path, rows=4, manifest=True, corrupt=False,
                 sources=None) -> Path:
    """Build a fixture dataset/ dir under ``root``; returns its path."""
    ds = root / "dataset"
    (ds / "base").mkdir(parents=True)
    train_rows = [{"prompt": f"q{i}", "completion": f"a{i}",
                   "bucket": "code", "source": "fixture",
                   "license": "MIT", "verified": i == 0}
                  for i in range(rows)]
    val_rows = [{"text": "val text", "bucket": "code",
                 "source": "fixture", "license": "MIT",
                 "verified": False}]
    files = []
    for split, data in (("train", train_rows), ("val", val_rows)):
        path = ds / "base" / f"{split}.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for row in data:
                fh.write(json.dumps(row) + "\n")
        files.append({"path": f"base/{split}.jsonl.gz", "split": split,
                      "rows": len(data), "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(
                          path.read_bytes()).hexdigest()})
    if manifest:
        doc = {"name": "fixture-base", "version": "9.9",
               "created_utc": "2026-12-29T00:00:00Z",
               "total_rows": rows + 1, "files": files,
               "sources": sources if sources is not None else [
                   {"id": "fixture/bundled", "bucket": "code",
                    "license": "MIT", "bundled": True, "pulled": rows,
                    "kept": rows, "refusal_removed": 0, "notes": ""},
                   {"id": "open-r1/OpenThoughts-114k-math",
                    "bucket": "math", "license": "Apache-2.0",
                    "bundled": False, "pulled": 0, "kept": 0,
                    "refusal_removed": 0, "notes": "manifest-only"}],
               "buckets": {"code": rows + 1}}
        text = "{not json" if corrupt else json.dumps(doc)
        (ds / "manifest.json").write_text(text, encoding="utf-8")
    return ds


def isolated_kwargs(tmp: Path) -> dict:
    """Discovery kwargs pointing every location inside ``tmp``."""
    return dict(env={}, cwd=tmp / "cwd", exe_dir=tmp / "exe",
                meipass=None, home=tmp / "home", system="Linux",
                package_parent=tmp / "repo")


class TestDiscovery(unittest.TestCase):
    def test_search_order_documented(self):
        labels = [label for label, _ in candidate_dirs(
            env={ENV_VAR: "/x/dataset"}, cwd=Path("/c"),
            exe_dir=Path("/e"), meipass=Path("/m"), home=Path("/h"),
            system="Linux", package_parent=Path("/r"))]
        self.assertEqual(labels, [f"${ENV_VAR}", "./dataset",
                                  "./data/base", "next to executable",
                                  "PyInstaller bundle", "user data dir",
                                  "repo-relative"])

    def test_env_var_wins_and_accepts_manifest_path(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env_ds = make_dataset(tmp / "elsewhere")
            make_dataset(tmp / "cwd")  # would win without the env var
            kwargs = isolated_kwargs(tmp)
            kwargs["env"] = {ENV_VAR: str(env_ds / "manifest.json")}
            result = discover(**kwargs)
            self.assertTrue(result.found)
            self.assertEqual(result.dataset_dir, str(env_ds))
            self.assertEqual(result.origin, f"${ENV_VAR}")
            self.assertEqual(result.name, "fixture-base")
            self.assertEqual(result.version, "9.9")
            self.assertEqual(result.total_rows, 5)
            self.assertTrue(result.train_path.endswith(
                os.path.join("base", "train.jsonl.gz")))
            self.assertTrue(result.val_path.endswith("val.jsonl.gz"))
            self.assertGreater(result.total_bytes, 0)
            self.assertIn("fixture-base v9.9", result.summary_line())
            self.assertIn("5 rows", result.summary_line())

    def test_env_var_invalid_is_authoritative(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd")
            kwargs = isolated_kwargs(tmp)
            kwargs["env"] = {ENV_VAR: str(tmp / "nowhere")}
            result = discover(**kwargs)
            self.assertFalse(result.found)
            self.assertEqual(result.status, "env_invalid")

    def test_cwd_beats_exe_and_repo(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cwd_ds = make_dataset(tmp / "cwd")
            make_dataset(tmp / "exe")
            make_dataset(tmp / "repo")
            result = discover(**isolated_kwargs(tmp))
            self.assertTrue(result.found)
            self.assertEqual(result.dataset_dir, str(cwd_ds))
            self.assertEqual(result.origin, "./dataset")

    def test_exe_dir_and_user_dir_and_repo_fallbacks(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exe_ds = make_dataset(tmp / "exe")
            result = discover(**isolated_kwargs(tmp))
            self.assertEqual(result.dataset_dir, str(exe_ds))
            self.assertEqual(result.origin, "next to executable")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            user_ds = make_dataset(tmp / "home" / ".stanbeyond-chimera")
            result = discover(**isolated_kwargs(tmp))
            self.assertEqual(result.dataset_dir, str(user_ds))
            self.assertEqual(result.origin, "user data dir")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo_ds = make_dataset(tmp / "repo")
            result = discover(**isolated_kwargs(tmp))
            self.assertEqual(result.dataset_dir, str(repo_ds))
            self.assertEqual(result.origin, "repo-relative")

    def test_windows_user_dir(self):
        path = user_data_dataset_dir(system="Windows",
                                     localappdata=r"C:\Users\x\AppData\Local")
        self.assertTrue(str(path).endswith(
            os.path.join("STANBEYOND-Chimera", "dataset")))

    def test_not_found_is_clear_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            result = discover(**isolated_kwargs(Path(td)))
            self.assertFalse(result.found)
            self.assertEqual(result.status, "not_found")
            self.assertIn("not found", result.summary_line())
            self.assertTrue(result.searched)

    def test_corrupt_manifest_still_trains_with_warning(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", corrupt=True)
            result = discover(**isolated_kwargs(tmp))
            self.assertTrue(result.found)
            self.assertEqual(result.status, "manifest_corrupt")
            self.assertIsNone(result.manifest)
            self.assertIn("warning", result.summary_line())

    def test_missing_manifest_still_trains_with_warning(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", manifest=False)
            result = discover(**isolated_kwargs(tmp))
            self.assertTrue(result.found)
            self.assertEqual(result.status, "manifest_missing")

    def test_invalid_manifest_schema_reported(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = make_dataset(tmp / "cwd")
            (ds / "manifest.json").write_text(
                json.dumps({"name": "x"}), encoding="utf-8")
            result = discover(**isolated_kwargs(tmp))
            self.assertTrue(result.found)  # train file still usable
            self.assertIn("missing required key", result.manifest_error)

    def test_manifest_without_train_file_is_data_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = make_dataset(tmp / "cwd")
            os.remove(ds / "base" / "train.jsonl.gz")
            result = discover(**isolated_kwargs(tmp))
            self.assertFalse(result.found)
            self.assertEqual(result.status, "data_missing")

    def test_verify_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = make_dataset(tmp / "cwd")
            result = discover(**isolated_kwargs(tmp))
            checks = verify_hashes(result)
            self.assertEqual(len(checks), 2)
            self.assertTrue(all(c["ok"] for c in checks))
            with gzip.open(ds / "base" / "train.jsonl.gz", "at") as fh:
                fh.write(json.dumps({"text": "tampered"}) + "\n")
            checks = verify_hashes(result)
            bad = [c for c in checks if not c["ok"]]
            self.assertEqual(len(bad), 1)
            self.assertEqual(bad[0]["error"], "sha256 mismatch")

    def test_manifest_only_sources(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd")
            result = discover(**isolated_kwargs(tmp))
            only = list_manifest_only_sources(result.manifest)
            self.assertEqual([s["id"] for s in only],
                             ["open-r1/OpenThoughts-114k-math"])
            self.assertEqual(len(result.bundled_sources), 1)
        known = list_manifest_only_sources(None)
        self.assertEqual(len(known), 4)
        self.assertIn("pavanmanishd/pybytecode-decompile",
                      [s["id"] for s in known])


class TestLoadRecords(unittest.TestCase):
    def test_jsonl_gz_and_txt(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gz = tmp / "a.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                fh.write('{"text": "one"}\n{"prompt": "p", '
                         '"completion": "c"}\n')
            self.assertEqual(len(load_records(str(gz))), 2)
            txt = tmp / "b.txt"
            txt.write_text("first para\nstill first\n\nsecond para\n",
                           encoding="utf-8")
            records = load_records(str(txt))
            self.assertEqual([r["text"] for r in records],
                             ["first para\nstill first", "second para"])

    def test_bad_json_names_line(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.jsonl"
            path.write_text('{"text": "ok"}\nnot json\n')
            with self.assertRaisesRegex(ValueError, ":2:"):
                load_records(str(path))


class TestMixing(unittest.TestCase):
    def test_apply_weight_counts_and_determinism(self):
        records = [{"text": str(i)} for i in range(100)]
        self.assertEqual(len(apply_weight(records, 1.0,
                                          random.Random(0))), 100)
        self.assertEqual(len(apply_weight(records, 2.5,
                                          random.Random(0))), 250)
        self.assertEqual(len(apply_weight(records, 0.5,
                                          random.Random(0))), 50)
        a = apply_weight(records, 0.3, random.Random(7))
        b = apply_weight(records, 0.3, random.Random(7))
        self.assertEqual(a, b)

    def test_merge_base_extra_and_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", rows=4)
            discovery = discover(**isolated_kwargs(tmp))
            extra = tmp / "extra.jsonl"
            extra.write_text("\n".join(
                json.dumps({"text": f"extra{i}"}) for i in range(10)),
                encoding="utf-8")
            legacy = tmp / "legacy.txt"
            legacy.write_text("legacy para", encoding="utf-8")
            cfg = TrainConfig(dataset_path=str(legacy),
                              extra_dataset_paths=[str(extra)],
                              extra_dataset_weights=[0.5], seed=3)
            logs = []
            records, report = load_training_records(
                cfg, discovery=discovery, log=logs.append)
            # base 4 + legacy 1 + extra 10*0.5=5
            self.assertEqual(len(records), 10)
            self.assertEqual(report["total_rows"], 10)
            by_label = {s["label"]: s for s in report["sources"]}
            self.assertEqual(by_label["base"]["rows_after_weight"], 4)
            self.assertEqual(by_label["extra"]["rows_after_weight"], 5)
            self.assertTrue(any(e["event"] == "dataset_source"
                                for e in logs))
            # deterministic shuffle
            again, _ = load_training_records(cfg, discovery=discovery)
            self.assertEqual(records, again)

    def test_base_weight_and_opt_out(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", rows=4)
            discovery = discover(**isolated_kwargs(tmp))
            cfg = TrainConfig(base_dataset_weight=2.0)
            records, _ = load_training_records(cfg, discovery=discovery)
            self.assertEqual(len(records), 8)
            extra = tmp / "extra.jsonl"
            extra.write_text('{"text": "only"}\n', encoding="utf-8")
            cfg = TrainConfig(use_base_dataset=False,
                              extra_dataset_paths=[str(extra)])
            records, _ = load_training_records(cfg, discovery=discovery)
            self.assertEqual(len(records), 1)

    def test_missing_base_warns_but_user_data_trains(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            discovery = discover(**isolated_kwargs(tmp))
            self.assertFalse(discovery.found)
            user = tmp / "user.jsonl"
            user.write_text('{"text": "hi"}\n', encoding="utf-8")
            cfg = TrainConfig(dataset_path=str(user))
            records, report = load_training_records(
                cfg, discovery=discovery)
            self.assertEqual(len(records), 1)
            self.assertTrue(report["warnings"])

    def test_no_data_at_all_raises_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            discovery = discover(**isolated_kwargs(tmp))
            with self.assertRaisesRegex(ValueError,
                                        "No training records"):
                load_training_records(TrainConfig(),
                                      discovery=discovery)

    def test_multimodal_rows_text_trains_no_text_skipped(self):
        tok = ByteHexTokenizer()
        with_media = {"prompt": "describe", "completion": "a cat",
                      "image_ref": "missing/cat.png"}
        ids, labels = record_to_ids(with_media, tok)
        self.assertTrue(ids)
        no_text = {"image_ref": "missing/cat.png"}
        self.assertEqual(record_to_ids(no_text, tok), ([], []))
        sequences = pack_sequences([with_media, no_text,
                                    {"text": "plain"}], tok, seq_len=64)
        self.assertTrue(sequences)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mm.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in
                                      [with_media, no_text]),
                            encoding="utf-8")
            cfg = TrainConfig(use_base_dataset=False,
                              dataset_path=str(path))
            records, report = load_training_records(cfg)
            self.assertEqual(len(records), 1)
            self.assertEqual(
                report["sources"][0]["rows_skipped_no_text"], 1)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            TrainConfig(base_dataset_weight=0)
        with self.assertRaises(ValueError):
            TrainConfig(extra_dataset_paths=["a"],
                        extra_dataset_weights=[1.0, 2.0])
        with self.assertRaises(ValueError):
            TrainConfig(extra_dataset_paths=["a"],
                        extra_dataset_weights=[-1.0])


class TestDownload(unittest.TestCase):
    def _mock_fetch(self, rows):
        def fetch(url):
            if "/splits?" in url:
                return json.dumps({"splits": [
                    {"dataset": "x/y", "config": "default",
                     "split": "train"}]}).encode()
            self.assertIn("/rows?", url)
            return json.dumps({
                "rows": [{"row": r} for r in rows],
                "num_rows_total": len(rows)}).encode()
        return fetch

    def test_download_converts_to_unified_jsonl(self):
        rows = [{"instruction": "decompile this", "output": "def f(): ..."},
                {"text": "plain text row"},
                {"question": "2+2?", "answer": "4"}]
        with tempfile.TemporaryDirectory() as td:
            result = download_manifest_source(
                "jeweled/decompile-sft-trajectories", cache_dir=td,
                fetch=self._mock_fetch(rows))
            self.assertEqual(result["rows"], 3)
            self.assertFalse(result["capped"])
            records = load_records(result["path"])
            self.assertEqual(records[0]["prompt"], "decompile this")
            self.assertEqual(records[0]["completion"], "def f(): ...")
            self.assertEqual(records[1]["text"], "plain text row")
            for record in records:
                self.assertEqual(record["source"],
                                 "jeweled/decompile-sft-trajectories")
                self.assertIn("license", record)
                self.assertFalse(record["verified"])

    def test_download_cap(self):
        rows = [{"text": f"row{i}"} for i in range(50)]

        def fetch(url):
            if "/splits?" in url:
                return json.dumps({"splits": [
                    {"config": "default", "split": "train"}]}).encode()
            # length= is capped by max_rows in the request itself
            length = int(url.split("length=")[1])
            return json.dumps({
                "rows": [{"row": r} for r in rows[:length]],
                "num_rows_total": 50}).encode()

        with tempfile.TemporaryDirectory() as td:
            result = download_manifest_source(
                "open-r1/OpenThoughts-114k-math", cache_dir=td,
                max_rows=10, fetch=fetch)
            self.assertEqual(result["rows"], 10)
            self.assertTrue(result["capped"])

    def test_download_network_failure_is_clear(self):
        def fetch(url):
            raise OSError("connection refused")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,
                                        "Could not download"):
                download_manifest_source("x/y", cache_dir=td, fetch=fetch)
            self.assertEqual(os.listdir(td), [])  # no partial file

    def test_convert_row_fallbacks(self):
        self.assertIsNone(convert_row({}, "x/y"))
        record = convert_row({"weird": [1, 2]}, "x/y",
                             {"bucket": "rev", "license": "MIT"})
        self.assertIn("weird", record["text"])
        self.assertEqual(record["bucket"], "rev")
        self.assertEqual(record["license"], "MIT")


class TestGuiHeadless(unittest.TestCase):
    def test_gui_imports_and_settings(self):
        import chimera1b.trainer_gui as gui
        settings = gui.GuiSettings()
        self.assertTrue(settings.validate())  # no data anywhere
        settings = gui.GuiSettings(use_base_dataset=True,
                                   base_dataset_available=True)
        self.assertEqual(settings.validate(), [])
        cfg = settings.to_train_config()
        self.assertTrue(cfg.use_base_dataset)
        with tempfile.TemporaryDirectory() as td:
            extra = Path(td) / "extra.jsonl"
            extra.write_text('{"text": "hi"}\n', encoding="utf-8")
            settings = gui.GuiSettings(
                use_base_dataset=False,
                extra_dataset_paths=[str(extra)])
            self.assertEqual(settings.validate(), [])
            self.assertEqual(settings.to_train_config()
                             .extra_dataset_paths, [str(extra)])

    def test_download_controller_threaded_with_mock(self):
        import chimera1b.trainer_gui as gui
        controller = gui.ManifestDownloadController()

        def fetch(url):
            if "/splits?" in url:
                return json.dumps({"splits": [
                    {"config": "default", "split": "train"}]}).encode()
            return json.dumps({"rows": [{"row": {"text": "hi"}}],
                               "num_rows_total": 1}).encode()

        with tempfile.TemporaryDirectory() as td:
            problems = controller.start("x/y", cache_dir=td, fetch=fetch)
            self.assertEqual(problems, [])
            controller._thread.join(timeout=10)
            self.assertFalse(controller.running)
            self.assertIsNone(controller.error)
            self.assertTrue(os.path.isfile(controller.downloaded_path))
            self.assertIn("Downloaded 1 rows", controller.status)

    def test_format_dataset_events(self):
        import chimera1b.trainer_gui as gui
        line = gui.format_metrics(
            {"event": "dataset_source", "label": "base",
             "rows_after_weight": 10, "rows_loaded": 10, "weight": 1.0,
             "path": "dataset/base/train.jsonl.gz"})
        self.assertIn("base", line)
        self.assertIn("10 rows", line)



class TestNonCommercial(unittest.TestCase):
    def test_license_detection(self):
        for lic in ("CC-BY-NC-4.0", "cc-by-nc-sa-4.0", "CC BY-NC-ND 4.0",
                    "NonCommercial", "non-commercial", "by-nc"):
            self.assertTrue(is_noncommercial_license(lic), lic)
        for lic in ("MIT", "Apache-2.0", "CC-BY-4.0", "CC0-1.0",
                    "BSD-3-Clause", "", None):
            self.assertFalse(is_noncommercial_license(lic), lic)

    def test_manifest_nc_sources(self):
        manifest = {"sources": [
            {"id": "a/nc", "license": "CC-BY-NC-4.0", "bundled": True},
            {"id": "a/mit", "license": "MIT", "bundled": True},
            {"id": "a/nc-out", "license": "CC-BY-NC-4.0",
             "bundled": False}]}
        self.assertTrue(dataset_has_noncommercial(manifest))
        self.assertEqual([s["id"] for s in
                          noncommercial_sources(manifest)], ["a/nc"])
        self.assertIn("NOT", NC_NOTICE)
        self.assertIn("Exclude NonCommercial", NC_NOTICE)

    def test_exclude_noncommercial_at_load(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = make_dataset(tmp / "cwd", rows=4)
            # rewrite base train: 2 MIT rows + 2 NC rows
            rows = [{"text": "mit1", "license": "MIT"},
                    {"text": "mit2", "license": "Apache-2.0"},
                    {"text": "nc1", "license": "CC-BY-NC-4.0"},
                    {"text": "nc2", "license": "cc-by-nc-sa-4.0"}]
            with gzip.open(ds / "base" / "train.jsonl.gz", "wt") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            discovery = discover(**isolated_kwargs(tmp))
            records, _ = load_training_records(TrainConfig(),
                                               discovery=discovery)
            self.assertEqual(len(records), 4)  # default: include NC
            cfg = TrainConfig(exclude_noncommercial=True)
            records, report = load_training_records(
                cfg, discovery=discovery)
            self.assertEqual(sorted(r["text"] for r in records),
                             ["mit1", "mit2"])
            self.assertEqual(report["sources"][0]
                             ["rows_skipped_noncommercial"], 2)

    def test_gui_notice_and_checkbox(self):
        import chimera1b.trainer_gui as gui
        from chimera1b.dataset_discovery import DatasetDiscovery
        self.assertEqual(gui.base_dataset_notice(
            DatasetDiscovery(found=True)), NC_NOTICE)
        self.assertEqual(gui.base_dataset_notice(
            DatasetDiscovery(found=False)), "")
        settings = gui.GuiSettings(exclude_noncommercial=True)
        self.assertTrue(settings.to_train_config()
                        .exclude_noncommercial)
        self.assertFalse(gui.GuiSettings().to_train_config()
                         .exclude_noncommercial)


class TestLocalCompletion(unittest.TestCase):
    SOURCES = [
        {"id": "fixture/bundled", "bucket": "code", "license": "MIT",
         "bundled": True, "pulled": 4, "kept": 4,
         "refusal_removed": 0, "notes": ""},
        {"id": "gated/complete-me", "bucket": "code", "license": "none",
         "bundled": False, "local_completion": True, "pulled": 0,
         "kept": 0, "refusal_removed": 0, "notes": "no license"},
        {"id": "gated/unreachable", "bucket": "code", "license": "none",
         "bundled": False, "local_completion": True, "pulled": 0,
         "kept": 0, "refusal_removed": 0, "notes": "gated"},
        {"id": "optional/download-only", "bucket": "math",
         "license": "Apache-2.0", "bundled": False, "pulled": 0,
         "kept": 0, "refusal_removed": 0, "notes": "not completion"}]

    def _fetch(self, url):
        if "unreachable" in url:
            raise OSError("403 gated")
        if "/splits?" in url:
            return json.dumps({"splits": [
                {"config": "default", "split": "train"}]}).encode()
        rows = [{"prompt": "q0", "completion": "a0"},   # dup of base
                {"text": "brand new row"}]
        return json.dumps({"rows": [{"row": r} for r in rows],
                           "num_rows_total": len(rows)}).encode()

    def test_completion_sources_selection(self):
        manifest = {"sources": self.SOURCES}
        ids = [s["id"] for s in list_local_completion_sources(manifest)]
        self.assertEqual(ids, ["gated/complete-me", "gated/unreachable"])
        self.assertEqual(len(list_local_completion_sources(None)), 4)

    def test_complete_merges_dedupes_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", rows=4, sources=self.SOURCES)
            discovery = discover(**isolated_kwargs(tmp))
            out = tmp / "complete" / "train.jsonl.gz"
            result = complete_local_dataset(
                discovery, output_path=str(out),
                cache_dir=str(tmp / "cache"), fetch=self._fetch)
            self.assertEqual(result["rows_base"], 4)
            self.assertEqual(result["rows_added"], 1)   # dup removed
            self.assertEqual(result["rows_deduped"], 1)
            self.assertEqual(result["rows_total"], 5)
            self.assertFalse(result["complete"])  # unreachable failed
            by_id = {s["id"]: s for s in result["sources"]}
            self.assertIsNone(by_id["gated/complete-me"]["error"])
            self.assertIn("403", by_id["gated/unreachable"]["error"])
            self.assertNotIn("optional/download-only", by_id)
            records = load_records(str(out))
            self.assertEqual(len(records), 5)
            self.assertIn("brand new row",
                          [r.get("text") for r in records])
            self.assertTrue((out.parent / "completion_receipt.json")
                            .is_file())

    def test_complete_requires_base_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            discovery = discover(**isolated_kwargs(Path(td)))
            with self.assertRaisesRegex(ValueError,
                                        "no bundled base dataset"):
                complete_local_dataset(discovery, fetch=self._fetch)

    def test_completion_controller_threaded(self):
        import chimera1b.trainer_gui as gui
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            make_dataset(tmp / "cwd", rows=2, sources=self.SOURCES[:2])
            discovery = discover(**isolated_kwargs(tmp))
            controller = gui.CompletionController()
            out = tmp / "complete" / "train.jsonl.gz"
            problems = controller.start(
                discovery, output_path=str(out),
                cache_dir=str(tmp / "cache"), fetch=self._fetch)
            self.assertEqual(problems, [])
            controller._thread.join(timeout=10)
            self.assertFalse(controller.running)
            self.assertIsNone(controller.error)
            self.assertEqual(controller.completed_path, str(out))
            self.assertIn("Local unified dataset ready",
                          controller.status)


if __name__ == "__main__":
    unittest.main()
