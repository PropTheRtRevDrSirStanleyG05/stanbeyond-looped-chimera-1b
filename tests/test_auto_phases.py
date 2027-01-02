import unittest
import numpy as np
from chimera1b.auto_phases import (annealing_plan, verifier_reward,
    grpo_advantages, rloo_advantages, RLPlan, grpo_loss)

class TestAnnealing(unittest.TestCase):
    def test_final_ten_percent(self):
        plan = annealing_plan(10000)
        self.assertEqual(plan.start_step, 9000)
        self.assertFalse(plan.active(8999)); self.assertTrue(plan.active(9000))
        self.assertAlmostEqual(plan.lr_at(9000), 1e-5)
        self.assertAlmostEqual(plan.lr_at(10000), 1e-6, places=9)
        self.assertEqual(plan.stream_length_at(9000), 8192)
        self.assertEqual(plan.stream_length_at(10000), 32768)
        chunks = plan.chunks(32768)
        self.assertEqual(len(chunks), 64)
        self.assertEqual(chunks[-1], (32256, 32768))

class TestRL(unittest.TestCase):
    def test_rewards(self):
        r = verifier_reward("x = (1+2) answer 3", expected_answer="3")
        self.assertEqual(r.components["verify_syntax"], 1.0)
        self.assertEqual(r.components["calc_exact"], 1.0)
        r2 = verifier_reward("the offset is 4096")
        self.assertEqual(r2.components["ungrounded_number"], -0.2)
    def test_grpo_skip_std0(self):
        self.assertTrue(grpo_advantages([1,1,1,1]).skip_backward)
        g = grpo_advantages([1,0,1,0])
        self.assertFalse(g.skip_backward)
        self.assertAlmostEqual(float(g.advantages.mean()), 0.0, places=6)
    def test_rloo(self):
        g = rloo_advantages([1,0,0,0])
        self.assertGreater(g.advantages[0], 0)
        self.assertLess(g.advantages[1], 0)
    def test_loss_and_plan(self):
        plan = RLPlan(group_size=4)
        loss = grpo_loss([-1,-2],[-1,-2],[1,-1],plan)
        self.assertAlmostEqual(loss, 0.0, places=6)
        with self.assertRaises(AssertionError):
            RLPlan(group_size=8)

if __name__ == "__main__":
    unittest.main()
