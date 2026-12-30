import os
import struct
import tempfile
import unittest

from chimera1b.api_server import Engine, handle_request
from chimera1b.config import ChimeraConfig, tiny_test_fixture
from chimera1b.decoding import (contrastive_scores, mezo_update,
                                speculative_accept)
from chimera1b.gguf_exporter import (ExportError, export_unrolled,
                                     quantize_gguf, unroll_mapping)
from chimera1b.trainer import TrainConfig, chunk_ranges, lr_at_step, \
    pack_sequences
from chimera1b.trainer_gui import GuiSettings, format_metrics
from chimera1b.tokenizer import ByteHexTokenizer


class TestSpeculative(unittest.TestCase):
    def test_accept_when_verify_agrees(self):
        accepted, _ = speculative_accept(0, [0.5, 0.5], [0.9, 0.1],
                                         uniform=0.5)
        self.assertTrue(accepted)

    def test_reject_and_resample(self):
        accepted, token = speculative_accept(0, [0.9, 0.1], [0.1, 0.9],
                                             uniform=0.99)
        self.assertFalse(accepted)
        self.assertEqual(token, 1)


class TestContrastive(unittest.TestCase):
    def test_head_restriction_and_boost(self):
        deep = [-0.1, -1.0, -5.0]
        shallow = [-0.1, -3.0, -0.2]
        scores = contrastive_scores(deep, shallow, alpha=0.5, head_top_k=2)
        self.assertEqual(scores[2], float("-inf"))
        # token 1 is much more likely deep than shallow -> boosted
        self.assertGreater(scores[1], deep[1])


class TestMeZO(unittest.TestCase):
    def test_update_direction(self):
        # loss increases along +z, so step should move against z
        updated = mezo_update([1.0, 1.0], [1.0, -1.0], loss_plus=2.0,
                              loss_minus=0.0, lr=0.1, eps=1.0)
        self.assertLess(updated[0], 1.0)
        self.assertGreater(updated[1], 1.0)


class TestGGUF(unittest.TestCase):
    def test_unroll_mapping_counts(self):
        cfg = ChimeraConfig()
        names = [f"blocks.{b}.norm1.weight" for b in range(6)] + \
                ["embedding.weight", "attention.q_proj.weight"]
        mapping8 = unroll_mapping(names, cfg, passes=8)
        self.assertEqual(len(mapping8), 48 + 2)
        self.assertIn("blk.47.attn_norm.weight", mapping8)
        mapping24 = unroll_mapping(names, cfg, passes=24)
        self.assertEqual(len(mapping24), 144 + 2)
        self.assertEqual(mapping24["blk.143.attn_norm.weight"],
                         "blocks.5.norm1.weight")
        self.assertEqual(mapping8["token_embd.weight"], "embedding.weight")
        self.assertEqual(mapping8["sparse_attn.q_proj.weight"],
                         "attention.q_proj.weight")

    def test_write_and_read_header(self):
        cfg = tiny_test_fixture()
        state = {
            "embedding.weight": [[0.0] * cfg.d_model
                                 for _ in range(cfg.vocab_size)],
            "blocks.0.norm1.weight": [1.0] * cfg.d_model,
            "blocks.1.norm1.weight": [1.0] * cfg.d_model,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.gguf")
            info = export_unrolled(state, cfg, path, passes=8)
            self.assertEqual(info["layers"], 16)  # 8 passes x 2 tiny blocks
            with open(path, "rb") as fh:
                magic, version, n_tensors, n_meta = struct.unpack(
                    "<4sIQQ", fh.read(24))
            self.assertEqual(magic, b"GGUF")
            self.assertEqual(version, 3)
            self.assertEqual(n_tensors, info["tensors"])
            self.assertGreater(n_meta, 5)
            self.assertIn("cannot run", info["note"])

    def test_quantize_missing_tool_clear_error(self):
        with self.assertRaises(ExportError) as ctx:
            quantize_gguf("in.gguf", "out.gguf", "Q4_K_M",
                          llama_quantize="/nonexistent/llama-quantize-xyz") \
                if False else self._quantize_without_tool()
        self.assertIn("llama-quantize", str(ctx.exception))

    def _quantize_without_tool(self):
        # Force the not-found path regardless of host tooling.
        import chimera1b.gguf_exporter as exporter
        original = exporter.shutil.which
        exporter.shutil.which = lambda name: None
        old_env = os.environ.pop("LLAMA_QUANTIZE", None)
        try:
            return quantize_gguf("in.gguf", "out.gguf", "IQ3_M")
        finally:
            exporter.shutil.which = original
            if old_env is not None:
                os.environ["LLAMA_QUANTIZE"] = old_env


class TestAPI(unittest.TestCase):
    def test_models_endpoint(self):
        status, payload = handle_request(Engine(), "GET", "/v1/models", None)
        self.assertEqual(status, 200)
        self.assertEqual(payload["data"][0]["id"],
                         "stanbeyond-looped-chimera-1b")
        self.assertFalse(payload["data"][0]["ready"])

    def test_no_weights_honest_503(self):
        status, payload = handle_request(
            Engine(), "POST", "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertIn("no trained weights", payload["error"]["message"])

    def test_chat_with_injected_engine_and_tools(self):
        engine = Engine(generate_fn=lambda prompt, n:
                        "The answer is <calc>6 * 7</calc>.")
        status, payload = handle_request(
            engine, "POST", "/v1/chat/completions",
            {"messages": [{"role": "user",
                           "content": "calculate 6*7"}]})
        self.assertEqual(status, 200)
        content = payload["choices"][0]["message"]["content"]
        self.assertIn("<tool_result>42</tool_result>", content)
        self.assertTrue(payload["chimera"]["verification"]["verified"])

    def test_bad_request(self):
        status, _ = handle_request(Engine(), "POST",
                                   "/v1/chat/completions", {})
        self.assertEqual(status, 400)


class TestTrainerHelpers(unittest.TestCase):
    def test_chunk_ranges_cover(self):
        ranges = chunk_ranges(2048, 512)
        self.assertEqual(ranges, [(0, 512), (512, 1024), (1024, 1536),
                                  (1536, 2048)])
        self.assertEqual(chunk_ranges(1000, 512)[-1], (512, 1000))

    def test_lr_schedule(self):
        cfg = TrainConfig(learning_rate=3e-4, warmup_steps=100,
                          max_steps=1000)
        self.assertLess(lr_at_step(0, cfg), lr_at_step(99, cfg))
        self.assertAlmostEqual(lr_at_step(99, cfg), 3e-4)
        self.assertLess(lr_at_step(999, cfg), 3e-4)
        self.assertGreater(lr_at_step(999, cfg), 0)

    def test_pack_sequences_masks_prompt(self):
        tok = ByteHexTokenizer()
        records = [{"prompt": "Q?", "completion": "A."},
                   {"text": "hello world", "verified": True}]
        sequences = pack_sequences(records, tok, seq_len=64)
        self.assertTrue(all(len(ids) == 64 for ids, _ in sequences))
        all_labels = [label for _, labels in sequences for label in labels]
        self.assertIn(-100, all_labels)


class TestGuiLogic(unittest.TestCase):
    def test_validation(self):
        settings = GuiSettings()
        self.assertTrue(settings.validate())
        with tempfile.NamedTemporaryFile(suffix=".jsonl",
                                         delete=False) as fh:
            fh.write(b'{"text": "hi"}\n')
            path = fh.name
        try:
            settings = GuiSettings(dataset_path=path, loop_passes=12,
                                   seq_len=2048)
            self.assertEqual(settings.validate(), [])
            cfg = settings.to_train_config()
            self.assertEqual(cfg.loop_passes, 12)
        finally:
            os.unlink(path)

    def test_format_metrics(self):
        line = format_metrics({"step": 5, "loss": 2.5, "lm_loss": 2.4,
                               "jepa_loss": 0.1, "lr": 3e-4,
                               "vram_gb": 6.5})
        self.assertIn("step 5", line)
        self.assertIn("VRAM 6.50 GB", line)

    def test_gui_import_headless(self):
        # Importing trainer_gui must not require a display / tkinter.
        import chimera1b.trainer_gui as gui
        self.assertTrue(hasattr(gui, "main"))


if __name__ == "__main__":
    unittest.main()
