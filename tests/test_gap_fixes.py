import unittest
from chimera1b.config import ChimeraConfig
from chimera1b.tokenizer import MASK, SIM, TREE_SIM, EOS
from chimera1b.pseudo_runtime import verify_with_simulators
from chimera1b.trainer import run_self_play_round
from chimera1b.dataset_builder import fetch_synthetic

class TestGapFixes(unittest.TestCase):
    def test_mask_token_distinct(self):
        self.assertNotEqual(MASK, EOS)
        self.assertLess(max(MASK, SIM, TREE_SIM), 640)
    def test_config_validation(self):
        with self.assertRaises(AssertionError):
            ChimeraConfig(generation_mode="bogus")
    def test_simulator_wiring(self):
        out = verify_with_simulators("```python\nx=1\n``` <sim>ok</sim>")
        self.assertIn("code_stepper", out["simulators_run"])
    def test_self_play_hook(self):
        self.assertEqual(run_self_play_round(
            lambda r: r, lambda c: True, rounds=3)["pass_rate"], 1.0)
    def test_synthetic_unique(self):
        rows = list(fetch_synthetic(None, 500, print))
        prompts = [r["prompt"] for r in rows]
        self.assertEqual(len(prompts), len(set(prompts)))

if __name__ == "__main__":
    unittest.main()
