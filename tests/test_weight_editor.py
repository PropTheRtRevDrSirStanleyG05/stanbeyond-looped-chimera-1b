import unittest, numpy as np
from chimera1b.weight_editor import *
class T(unittest.TestCase):
    def test_all(self):
        base={"w":np.eye(4)}; tuned={"w":np.eye(4)*2}
        vec=task_vector(base,tuned)
        self.assertTrue(np.allclose(apply_task_arithmetic(base,[vec],[1])["w"],tuned["w"]))
        self.assertTrue(np.allclose(merge_models([base,tuned])["w"],np.eye(4)*1.5))
        d=discover_directions(np.ones((3,4)),np.zeros((3,4)))
        self.assertAlmostEqual(np.linalg.norm(d),1,places=5)
        abl=abliterate(base,d); self.assertTrue(np.allclose(abl["w"]@d,0,atol=1e-6))
        self.assertLessEqual(np.count_nonzero(prune(base,0.5)["w"]),16)
        self.assertTrue(np.allclose(quantize(base,8)["w"],base["w"],atol=0.01))
        A,B=extract_lora(np.eye(4),2); self.assertEqual(A.shape,(4,2))
        res=auto_optimize(base,[tuned],lambda w:-abs(w["w"].sum()-8),
                          np.ones((3,4)),np.zeros((3,4)))
        self.assertIn("weights",res)
if __name__=="__main__": unittest.main()
