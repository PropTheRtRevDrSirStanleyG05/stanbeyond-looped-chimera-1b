import unittest
from chimera1b.auto_config import (solve, GpuTelemetry, DatasetStats,
    pack_sequences, modality_buckets)

class TestAutoConfig(unittest.TestCase):
    def test_3070_profile(self):
        gpu = GpuTelemetry(8.0, 6.5, (8, 6), "RTX 3070")
        cfg = solve(gpu=gpu, dataset=DatasetStats(
            rows=188180, total_tokens=50_000_000, median_len=1024,
            supervision_density=0.3))
        self.assertEqual(cfg.low_rank_rank, 128)
        self.assertEqual(cfg.checkpoint_mode, "gpu")
        self.assertTrue(cfg.lossslice)
        self.assertTrue(cfg.sequence_packing)
        self.assertGreater(cfg.grad_accum, 0)
    def test_low_vram_fallback(self):
        gpu = GpuTelemetry(8.0, 1.0, (8, 6), "RTX 3070 busy")
        cfg = solve(gpu=gpu)
        self.assertEqual(cfg.checkpoint_mode, "cpu_offload")
    def test_packing(self):
        packed, bounds = pack_sequences([[1,2],[3],[4,5,6]], 6, eos_id=0)
        self.assertTrue(all(len(p) <= 6 for p in packed))
        self.assertEqual(sum(p.count(0) for p in packed), 3)
    def test_buckets(self):
        b = modality_buckets([{"text":"a"},{"image":"x"},{"text":"b"}])
        self.assertEqual(len(b["text"]), 2)
        self.assertEqual(len(b["multimodal"]), 1)

if __name__ == "__main__":
    unittest.main()
