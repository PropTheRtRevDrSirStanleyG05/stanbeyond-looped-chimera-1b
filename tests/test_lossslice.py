import unittest
import numpy as np
from chimera1b.lossslice import (decide, slice_indices,
    supervision_density, verified_span_indices, gather_rows, scatter_rows)

class TestLossSlice(unittest.TestCase):
    def test_density_gate(self):
        dense = np.arange(100)
        sparse = np.full(100, -100); sparse[-10:] = 1
        self.assertFalse(decide(dense).enabled)
        d = decide(sparse, replay=5)
        self.assertTrue(d.enabled)
        self.assertEqual(len(d.indices), 15)
    def test_replay_window(self):
        labels = np.full(50, -100); labels[40:45] = 2
        idx = slice_indices(labels, replay=8)
        self.assertEqual(idx[0], 32); self.assertEqual(idx[-1], 44)
    def test_gather_scatter(self):
        x = np.zeros((1, 10, 3)); upd = np.ones((1, 2, 3))
        out = scatter_rows(x, upd, np.array([3, 4]))
        self.assertEqual(out[0, 3, 0], 1); self.assertEqual(out[0, 0, 0], 0)
        self.assertEqual(gather_rows(x, [3, 4]).shape, (1, 2, 3))
    def test_verified_span(self):
        idx = verified_span_indices(1000, 900, 950, replay=128)
        self.assertEqual((idx[0], idx[-1], len(idx)), (772, 949, 178))
    def test_density(self):
        self.assertAlmostEqual(supervision_density([1, -100, 2, -100]), 0.5)

if __name__ == "__main__":
    unittest.main()
