import random
import unittest
import chimera1b.dataset_builder as db

class TestCoverage(unittest.TestCase):
    def test_every_component_taught(self):
        rng = random.Random(0)
        for component, maker_name in db.COMPONENT_COVERAGE.items():
            maker = getattr(db, maker_name)
            row = maker(rng)
            self.assertTrue(row["prompt"] and row["completion"], component)
    def test_synthetic_mix_includes_new(self):
        rows = list(db.fetch_synthetic(None, 3000, print))
        text = " ".join(r["completion"] for r in rows)
        for key in ("MoE routing", "ACT halting", "ring buffer",
                    "annealing", "GRPO", "LossSlice", "Soul"):
            self.assertIn(key, text)

if __name__ == "__main__":
    unittest.main()
