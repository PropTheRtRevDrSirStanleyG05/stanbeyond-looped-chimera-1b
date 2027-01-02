import unittest
import numpy as np
from chimera1b.world_model import LatentWorldModel, tree_sim

class TestWorldModel(unittest.TestCase):
    def test_rollout(self):
        wm = LatentWorldModel(16)
        states = wm.rollout(np.zeros(16), [np.ones(16)]*5)
        self.assertEqual(len(states), 5)
        self.assertTrue(all(np.isfinite(s).all() for s in states))
    def test_train_step_reduces(self):
        wm = LatentWorldModel(8)
        s, a = np.random.default_rng(0).normal(size=8), np.zeros(8)
        target = wm.step(s, a) + 0.1
        losses = [wm.train_step(s, a, target, lr=0.05) for _ in range(20)]
        self.assertLess(losses[-1], losses[0])
    def test_tree_sim(self):
        best, stats = tree_sim(["2+2=4", "2+2=5", "2+2=3"],
            lambda a: 1.0 if a.endswith("=4") else 0.0, simulations=60)
        self.assertEqual(best, "2+2=4")

if __name__ == "__main__":
    unittest.main()
