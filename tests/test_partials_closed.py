import unittest
import numpy as np
from chimera1b.trainer import quantize_moments_int8, apply_training_optimizations, TrainConfig
from chimera1b.api_server import Engine

class TestPartials(unittest.TestCase):
    def test_int8_moments(self):
        q, scale = quantize_moments_int8(np.array([0.0, 1.27, -2.54]))
        self.assertEqual(q.dtype, np.int8)
        self.assertAlmostEqual(float(q[1]) * scale, 1.27, places=1)
    def test_apply_opts_report(self):
        model, report = apply_training_optimizations(object(), TrainConfig())
        self.assertIn("int8_moments", report)
    def test_engine_modes_reported(self):
        e = Engine(generate_fn=lambda p, n: "hi",
                   generation_mode="block_diffusion",
                   live_consolidation=True)
        out = e.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(out["generation_mode"], "block_diffusion")
        self.assertIn("consolidation", out)

if __name__ == "__main__":
    unittest.main()
