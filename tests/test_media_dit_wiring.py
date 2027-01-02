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
