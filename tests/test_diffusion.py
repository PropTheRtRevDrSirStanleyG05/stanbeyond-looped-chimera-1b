import unittest
import numpy as np
from chimera1b.diffusion import (BlockDiffusionDecoder, DiffusionConfig,
    masked_diffusion_loss, random_mask_span, GENERATION_MODES)

def fake_model(ids, mode="causal"):
    logits = np.full((len(ids), 10), -5.0)
    logits[:, 7] = 5.0
    return logits

class TestDiffusion(unittest.TestCase):
    def test_block_generate(self):
        dec = BlockDiffusionDecoder(fake_model, mask_id=9,
            config=DiffusionConfig(block_size=8, denoise_passes=4))
        block = dec.generate_block([1, 2, 3])
        self.assertEqual(block, [7]*8)
    def test_repair_span(self):
        dec = BlockDiffusionDecoder(fake_model, mask_id=9)
        out = dec.repair_span([1, 2, 3, 4], (1, 3), hint_ids=[7])
        self.assertEqual(out, [1, 7, 7, 4])
    def test_masked_loss_and_span(self):
        logits = np.zeros((4, 5)); targets = np.zeros(4, dtype=int)
        mask = random_mask_span(4, 2, np.random.default_rng(0))
        self.assertEqual(mask.sum(), 2)
        self.assertGreater(masked_diffusion_loss(logits, targets, mask), 0)
        self.assertIn("block_diffusion", GENERATION_MODES)

if __name__ == "__main__":
    unittest.main()
