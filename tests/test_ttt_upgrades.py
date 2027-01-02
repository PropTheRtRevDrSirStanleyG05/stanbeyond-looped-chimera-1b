import unittest
import numpy as np
from chimera1b.ttt_upgrades import *
class TestUpgrades(unittest.TestCase):
    def test_tnt(self):
        s = TNTSchedule(1000)
        self.assertEqual(s.chunk_at(0), 2048)
        self.assertEqual(s.chunk_at(950), 64)
    def test_lact(self):
        self.assertEqual(lact_chunk_size(500000), 500000)
    def test_inplace(self):
        w = inplace_ttt_update(np.eye(4), np.eye(4), np.eye(4))
        self.assertEqual(w.shape, (4, 4))
    def test_rezero(self):
        self.assertTrue(np.allclose(ReZeroGate().apply(np.ones(3), np.ones(3)), 1))
    def test_mor(self):
        depths = mor_route([0.0, 1.0])
        self.assertEqual(list(depths), [8, 32])
    def test_galore2(self):
        u, s, vt = galore2_subspace(np.random.default_rng(0).normal(size=(20, 20)), rank=4)
        self.assertEqual(u.shape, (20, 4))
    def test_apollo_mini(self):
        p, m, v = apollo_mini_update(np.ones((4, 4)), np.ones((4, 4)), 0.0, 0.0)
        self.assertEqual(p.shape, (4, 4))
if __name__ == "__main__":
    unittest.main()
