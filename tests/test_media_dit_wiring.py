import unittest
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

@unittest.skipUnless(HAS_TORCH, "torch required (CI)")
class TestMediaDiT(unittest.TestCase):
    def test_forward_and_loss(self):
        from chimera1b.media_dit import MediaDiT
        model = MediaDiT(dim=64, depth=2, latent_channels=8,
                         cond_dim=32)
        latent = torch.randn(1, 8, 2, 8, 8)
        cond = torch.randn(1, 4, 32)
        velocity = model(latent, torch.tensor([0.5]), cond)
        self.assertEqual(velocity.shape, latent.shape)
        loss = model.rectified_flow_loss(latent, cond)
        loss.backward()
        frames = model.vae.decode(latent)
        self.assertEqual(frames.shape[1], 3)
    def test_mtp_loss_in_model(self):
        from chimera1b.config import tiny_test_fixture
        from chimera1b.model import LoopedChimera
        cfg = tiny_test_fixture()
        model = LoopedChimera(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, 16))
        out = model(ids, labels=ids, return_aux=True)
        self.assertIn("mtp_loss", out)
        out["loss"].backward()

if __name__ == "__main__":
    unittest.main()

class TestMediaAdditions(unittest.TestCase):
    def test_masked_and_prepass_and_critique(self):
        import numpy as np
        from chimera1b.media_dit import (masked_conditioning,
                                        deterministic_3d_prepass,
                                        self_critique_loop)
        out = masked_conditioning(np.zeros((1,4,2,8,8)),
                                  np.ones((1,1,2,8,8)),
                                  np.zeros((1,4,2,8,8)))
        self.assertEqual(out.shape[1], 9)
        depth = deterministic_3d_prepass(
            [{"x":0.5,"y":0.5,"vx":0.1,"vy":0,"z":2}], frames=4)
        self.assertEqual(depth.shape, (4,64,64))
        result = self_critique_loop(lambda a: a, lambda p: p/2,
                                    max_retries=3, threshold=0.5)
        self.assertTrue(result["accepted"])
    @unittest.skipUnless(HAS_TORCH, "torch")
    def test_audio_refiner_freq(self):
        from chimera1b.media_dit import (AudioLatentBranch, MicroRefiner,
                                        spatial_frequency_loss)
        audio = AudioLatentBranch(dim=64, depth=1)
        self.assertEqual(audio(torch.randn(1,8,32)).shape, (1,8,32))
        img = torch.randn(1,3,16,16)
        self.assertEqual(MicroRefiner(16)(img).shape, img.shape)
        self.assertGreaterEqual(
            float(spatial_frequency_loss(img, img)), 0.0)

class TestIntegratedEfficiency(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch")
    def test_tome_cache_repa_stream(self):
        import tempfile
        from chimera1b.media_dit import MediaDiT
        from chimera1b.media_efficiency import FeatureCache
        model = MediaDiT(dim=64, depth=2, latent_channels=8, cond_dim=64)
        latent = torch.randn(1, 8, 2, 8, 8)
        cond = torch.randn(1, 4, 64)
        out = model(latent, torch.tensor([0.5]), cond, tome_ratio=0.4,
                    feature_cache=FeatureCache())
        self.assertEqual(out.shape, latent.shape)
        loss = model.rectified_flow_loss(latent, cond)
        loss.backward()
        with tempfile.TemporaryDirectory() as d:
            frames = model.sample(cond, frames=2, height=8, width=8,
                                  steps=2, latent_channels=8,
                                  stream_dir=d)
            import os
            self.assertTrue(os.path.exists(os.path.join(d, "manifest.txt")))
