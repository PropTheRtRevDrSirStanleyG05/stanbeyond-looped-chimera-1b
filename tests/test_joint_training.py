import unittest
from chimera1b.joint_training import JointBudget
class TestJoint(unittest.TestCase):
    def test_budget_fits_8gb(self):
        budget = JointBudget()
        self.assertTrue(budget.fits)
        self.assertLess(budget.total_gb, 8.0)
if __name__ == "__main__":
    unittest.main()
