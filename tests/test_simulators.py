import math
import unittest
from chimera1b import simulators as sim

class TestSimulators(unittest.TestCase):
    def test_code_stepper(self):
        s = sim.CodeBytecodeStepper()
        self.assertGreater(s.trace("x = 1 + 2")["count"], 0)
        self.assertEqual(s.run("x = 6 * 7")["x"], 42)
    def test_physics_state_machine(self):
        p = sim.StateMachinePhysicsStepper()
        out = p.step({"x": 0, "y": 10, "vx": 1, "vy": 0}, 1.0)
        self.assertLess(out["y"], 10)
        self.assertEqual(p.transition({("a","go"):"b"}, "a", "go"), "b")
    def test_cpu_emulator(self):
        cpu = sim.CPURegisterStackEmulator()
        out = cpu.run(["mov rax, 5", "add rax, 3", "push rax",
                       "pop rbx", "ret"])
        self.assertEqual(out["regs"]["rbx"], 8)
    def test_stack_vm(self):
        self.assertEqual(sim.StackVM().run(
            [("push", 3), ("push", 4), ("mul",)]), [12])
    def test_bitwise(self):
        self.assertTrue(sim.bitwise_memory_verifier(255, 8)["unsigned_fits"])
        self.assertFalse(sim.bitwise_memory_verifier(256, 8)["unsigned_fits"])
    def test_mesh(self):
        verts = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
        faces = [(0,2,1),(0,1,3),(1,2,3),(2,0,3)]
        report = sim.mesh_topology_validator(verts, faces)
        self.assertTrue(report["valid"]); self.assertEqual(report["euler"], 2)
    def test_kinematics_collision(self):
        out = sim.KinematicsCollisionStepper().step(
            [{"x":0,"y":0,"vx":1,"vy":0,"r":1},
             {"x":1.5,"y":0,"vx":-1,"vy":0,"r":1}], 0.1)
        self.assertTrue(out[0].get("collided"))
    def test_sdf(self):
        hit = sim.sdf_raymarch(
            lambda p: math.dist(p, (0,0,5)) - 1, (0,0,0), (0,0,1))
        self.assertTrue(hit["hit"]); self.assertAlmostEqual(
            hit["distance"], 4, delta=0.01)
    def test_sat(self):
        self.assertIsNotNone(sim.sat_solve([[1,2],[-1,2]]))
        self.assertIsNone(sim.sat_solve([[1],[-1]]))
    def test_regex_fuzz(self):
        self.assertIn("match_rate", sim.regex_grammar_fuzz(r"\d+"))
    def test_monte_carlo(self):
        best, _ = sim.monte_carlo_rollout(
            lambda s,a: (s, 1.0 if a=="good" else 0.0, True),
            None, ["good","bad"], simulations=64)
        self.assertEqual(best, "good")
    def test_self_play(self):
        out = sim.self_play_verifier_loop(lambda r: r, lambda c: c % 2 == 0,
                                          rounds=4)
        self.assertEqual(out["pass_rate"], 0.5)
    def test_counterfactual(self):
        class Exec:
            def iterate(self, q, rounds=2):
                class R: hits = [1] if "known" in q else []
                return R()
        out = sim.counterfactual_branches(Exec(), "q", ["known x", "mystery"])
        self.assertTrue(out[0]["grounded"]); self.assertFalse(out[1]["grounded"])

if __name__ == "__main__":
    unittest.main()
