import tempfile
import unittest
import numpy as np
from chimera1b.media_efficiency import (DiskFrameStreamer, FeatureCache,
                                        aspect_bucket, repa_loss,
                                        rope_camera_scale, tome_merge,
                                        tome_unmerge)

class TestEfficiency(unittest.TestCase):
    def test_tome(self):
        tokens = np.random.default_rng(0).normal(size=(100, 8))
        merged, restore, counts = tome_merge(tokens, 0.4)
        self.assertEqual(len(merged), 60)
        self.assertEqual(tome_unmerge(merged, restore).shape, (100, 8))
    def test_cache(self):
        cache = FeatureCache(threshold=0.1)
        calls = []
        fn = lambda x: calls.append(1) or x * 2
        cache.get_or_compute(np.zeros(4), fn)
        _, hit = cache.get_or_compute(np.full(4, 0.01), fn)
        self.assertTrue(hit); self.assertEqual(len(calls), 1)
    def test_rope_camera(self):
        out = rope_camera_scale(np.zeros((4, 4)), pan=1.0, zoom=2.0)
        self.assertEqual(out.shape, (4, 4))
    def test_repa(self):
        x = np.eye(4)
        self.assertAlmostEqual(repa_loss(x, x), 0.0, places=6)
    def test_bucket(self):
        self.assertEqual(aspect_bucket(1920, 1080)[2], "16:9")
        self.assertEqual(aspect_bucket(512, 512, 1)[:2], (256, 256))
    def test_streamer(self):
        with tempfile.TemporaryDirectory() as d:
            streamer = DiskFrameStreamer(d)
            streamer.write_frame(np.zeros((4, 4)))
            self.assertEqual(streamer.finish()["frames"], 1)

if __name__ == "__main__":
    unittest.main()
