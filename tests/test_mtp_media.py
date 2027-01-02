import math
import unittest
import numpy as np
from chimera1b.mtp_grammar import (BranchDropoutSchedule, GrammarFSM,
                                   mtp_loss_weights, regex_mask)
from chimera1b.media_diffusion import (LazyMediaDiffusion,
                                      MediaDiffusionConfig,
                                      ProgressiveTraining,
                                      rectified_flow_loss)

class TestMTPGrammar(unittest.TestCase):
    def test_schedule(self):
        s = BranchDropoutSchedule()
        self.assertEqual(s.aux_scale(0, 100), 0.0)
        self.assertEqual(s.aux_scale(50, 100), 1.0)
        self.assertGreater(s.branch_dropout_p(0, 100), 0)
    def test_fsm(self):
        fsm = GrammarFSM(); fsm.feed('{"a": "x')
        self.assertIn(ord("y"), fsm.allowed_next())
        fsm2 = GrammarFSM(); fsm2.feed('{"a": 1')
        self.assertIn(ord("}"), fsm2.allowed_next())
        masked = fsm2.mask_logits([0.0]*640)
        self.assertEqual(masked[0], -math.inf)
    def test_mtp_weights(self):
        self.assertEqual(mtp_loss_weights(3), [1.0, 0.5, 0.25])

class TestMedia(unittest.TestCase):
    def test_lazy_render(self):
        model = LazyMediaDiffusion()
        self.assertFalse(model.loaded)
        out = model.render(np.zeros((4, 64)), frames=16)
        self.assertFalse(model.loaded)  # dropped after decode
        self.assertLessEqual(out["vram_gb_estimate"], 3.0)
        self.assertEqual(out["conditioning"], "chimera_hidden_states")
    def test_config_bounds(self):
        with self.assertRaises(AssertionError):
            MediaDiffusionConfig(params_millions=900)
    def test_progressive(self):
        p = ProgressiveTraining()
        self.assertEqual(p.stage(0, 100)["frames"], 1)
        self.assertEqual(p.stage(90, 100)["stage"], 2)
    def test_flow_loss(self):
        self.assertEqual(rectified_flow_loss([1,1],[0,0],[1,1],0.5), 0.0)

if __name__ == "__main__":
    unittest.main()

class TestMediaTraining(unittest.TestCase):
    def test_budget(self):
        from chimera1b.media_diffusion import MediaTrainingPlan
        budget = MediaTrainingPlan().vram_budget_gb(16, 1)
        self.assertTrue(budget["fits_8gb"])
        self.assertEqual(budget["moments_gpu_gb"], 0.0)
        self.assertGreater(budget["moments_cpu_ram_gb"], 0)
