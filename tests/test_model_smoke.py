"""Torch smoke tests on the tiny TEST FIXTURE (not a model size).

Skipped cleanly when torch is absent; CI installs CPU torch and runs them.
They verify: exact parameter accounting vs constructed model, forward /
backward, ACT adaptive looping, state carry across chunks, multimodal
embedding shapes, ring-buffer cache constancy, and generation helpers.
"""

import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestModelSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from chimera1b.config import tiny_test_fixture
        from chimera1b.model import LoopedChimera
        torch.manual_seed(0)
        cls.cfg = tiny_test_fixture()
        cls.model = LoopedChimera(cls.cfg)

    def test_parameter_accounting_exact(self):
        from chimera1b.config import parameter_accounting
        acct = parameter_accounting(self.cfg)
        counts = self.model.count_parameters()
        self.assertEqual(counts["trainable"], acct["trainable_total"])
        self.assertEqual(counts["stored"], acct["stored_total"])

    def test_forward_backward(self):
        ids = torch.randint(0, self.cfg.vocab_size, (2, 16))
        out = self.model(ids, n_passes=2, labels=ids, return_aux=True)
        self.assertEqual(out["logits"].shape,
                         (2, 16, self.cfg.vocab_size))
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        grads = [p.grad for p in self.model.parameters()
                 if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0
                            for g in grads))
        self.model.zero_grad()

    def test_adaptive_act_looping(self):
        ids = torch.randint(0, self.cfg.vocab_size, (1, 8))
        out = self.model(ids, adaptive=True)
        self.assertGreaterEqual(out["passes_used"], self.cfg.loop_min)
        self.assertLessEqual(out["passes_used"], self.cfg.loop_max)

    def test_state_carry_across_chunks(self):
        ids = torch.randint(0, self.cfg.vocab_size, (1, 24))
        first = self.model(ids[:, :12], n_passes=2)
        second = self.model(ids[:, 12:], n_passes=2,
                            states=first["states"])
        self.assertEqual(second["logits"].shape[1], 12)
        self.assertTrue(torch.isfinite(second["logits"]).all())

    def test_multimodal_embedding_shapes(self):
        image = torch.rand(2, 16, 12, 3)  # patch=4 in tiny fixture
        tokens = self.model.embed_image(image)
        self.assertEqual(tokens.shape, (2, 12, self.cfg.d_model))
        audio = torch.randn(2, 400)       # frame=40 in tiny fixture
        tokens = self.model.embed_audio(audio)
        self.assertEqual(tokens.shape, (2, 10, self.cfg.d_model))

    def test_ring_buffer_cache_constant(self):
        attn = self.model.attention
        cache = attn.new_cache(batch=1)
        slots_before = cache["k"].shape[2]
        x = torch.randn(1, 1, self.cfg.d_model)
        for _ in range(200):
            x, cache = attn.step(x, cache)
        self.assertEqual(cache["k"].shape[2], slots_before)
        self.assertEqual(slots_before, self.cfg.ring_slots)
        self.assertEqual(cache["position"], 200)

    def test_no_positional_encoding_in_attention(self):
        # NoPE: attention module must not own any positional embedding.
        names = [n for n, _ in self.model.attention.named_parameters()]
        self.assertFalse(any("pos" in n or "rope" in n.lower()
                             for n in names))

    def test_generate_and_speculative(self):
        from chimera1b.decoding import generate, self_speculative_generate
        ids = torch.tensor([[512, 104, 105]])
        out = generate(self.model, ids, max_new_tokens=5, n_passes=2,
                       adaptive=False, temperature=0.0)
        self.assertEqual(len(out), 5)
        out, stats = self_speculative_generate(
            self.model, ids, max_new_tokens=6, draft_passes=2,
            verify_passes=4, draft_len=3, temperature=0.0, seed=0)
        self.assertGreaterEqual(len(out), 1)
        self.assertGreater(stats["verify_forwards"], 0)


if __name__ == "__main__":
    unittest.main()
