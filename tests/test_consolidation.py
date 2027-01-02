import unittest
import numpy as np
from chimera1b.consolidation import ConsolidationBridge, ConsolidationConfig

class TestConsolidation(unittest.TestCase):
    def setUp(self):
        self.bridge = ConsolidationBridge(
            ConsolidationConfig(enabled=True, eta=1e-3))
        self.w = np.eye(4)
        self.bridge.register_anchor("blocks.0.moe.experts.1.down", self.w)
    def test_fold_verified_only(self):
        a = np.ones((2,4)); b = np.ones((4,2))
        out, rep = self.bridge.fold_sulora(
            "blocks.0.moe.experts.1.down", self.w, a, b, verified=False)
        self.assertFalse(rep["applied"]); self.assertTrue(np.allclose(out, self.w))
        out, rep = self.bridge.fold_sulora(
            "blocks.0.moe.experts.1.down", self.w, a, b, verified=True)
        self.assertTrue(rep["applied"]); self.assertFalse(np.allclose(out, self.w))
    def test_frozen_shared(self):
        out, rep = self.bridge.fold_sulora(
            "blocks.0.moe.shared_expert.down", self.w,
            np.ones((2,4)), np.ones((4,2)), verified=True)
        self.assertFalse(rep["applied"])
    def test_trust_region_and_rollback(self):
        bridge = ConsolidationBridge(ConsolidationConfig(
            enabled=True, eta=1e-2, trust_epsilon=1e-6))
        bridge.register_anchor("x", self.w)
        out, rep = bridge.fold_sulora("x", self.w, np.ones((2,4))*10,
                                      np.ones((4,2))*10, verified=True)
        self.assertFalse(rep["applied"])
        self.assertTrue(np.allclose(bridge.rollback("x"), self.w))
    def test_surprise_trigger(self):
        self.assertTrue(self.bridge.surprise_trigger(3.0, True))
        self.assertFalse(self.bridge.surprise_trigger(3.0, False))

if __name__ == "__main__":
    unittest.main()
