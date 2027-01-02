import unittest
import numpy as np
from chimera1b.dropout_forcing import historical_value_dropout, drop_history_kv
from chimera1b.dataset_distillation import distill_coreset, consistency_report
class TestDF(unittest.TestCase):
    def test_dropout_unbiased_shape(self):
        v = np.ones((10, 4))
        out = historical_value_dropout(v, 8, p=0.5, rng=np.random.default_rng(0))
        self.assertEqual(out.shape, v.shape)
        self.assertTrue(np.all(out[8:] == 1.0))
    def test_drop_kv(self):
        k, v, idx = drop_history_kv(np.zeros((10,2)), np.zeros((10,2)))
        self.assertEqual(len(k), 7)
    def test_distill(self):
        rows = [{"bucket": "a", "prompt": str(i), "verified": i % 2 == 0}
                for i in range(100)]
        kept = distill_coreset(rows, 0.1)
        self.assertEqual(len(kept), 10)
        self.assertEqual(consistency_report(rows, kept)["distilled_rows"], 10)
if __name__ == "__main__":
    unittest.main()
