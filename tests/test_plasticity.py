"""Plasticity tests: Forward-Forward, three-factor Hebbian, controller.

NumPy only, no torch, no network.  The base model is frozen by design;
these tests prove the local rules move goodness / readout weights in the
intended direction and that the controller's guards hold.
"""
import unittest

import numpy as np

from chimera1b.plasticity import (
    PlasticityController, adaln_gain_from_residual, clamp_modulator,
    ff_update, goodness, hash_weights, hebbian_update,
    modulator_from_reward)


def _adapter(rng, d_in=16, rank=4, d_out=16, scale=0.3):
    A = rng.normal(0, scale, (rank, d_in))
    B = rng.normal(0, scale, (d_out, rank))
    return A, B


class TestGoodness(unittest.TestCase):
    def test_mean_squared_norm(self):
        self.assertAlmostEqual(goodness(np.array([3.0, 4.0])), 25.0)
        batch = np.array([[3.0, 4.0], [0.0, 0.0]])
        self.assertAlmostEqual(goodness(batch), 12.5)

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            goodness(np.zeros((2, 2, 2)))


class TestForwardForward(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.A, self.B = _adapter(self.rng)
        # Positives live near a prototype direction; negatives are noise
        # from a different distribution.
        proto = self.rng.normal(0, 1, 16)
        self.pos = proto + self.rng.normal(0, 0.1, (32, 16))
        self.neg = self.rng.normal(0, 1, (32, 16))

    def test_goodness_direction_single_step(self):
        _, _, stats = ff_update(self.A, self.B, self.pos, self.neg, lr=0.05)
        self.assertGreater(stats["goodness_pos_after"],
                           stats["goodness_pos_before"])
        self.assertLess(stats["goodness_neg_after"],
                        stats["goodness_neg_before"])

    def test_repeated_steps_separate_goodness(self):
        A, B = self.A, self.B
        first = None
        for _ in range(60):
            A, B, stats = ff_update(A, B, self.pos, self.neg, lr=0.05)
            if first is None:
                first = stats
        gap_before = (first["goodness_pos_before"]
                      - first["goodness_neg_before"])
        gap_after = (stats["goodness_pos_after"]
                     - stats["goodness_neg_after"])
        self.assertGreater(gap_after, gap_before)

    def test_inputs_not_mutated_and_lr_zero_noop(self):
        A0, B0 = self.A.copy(), self.B.copy()
        A_new, B_new, stats = ff_update(self.A, self.B, self.pos, self.neg,
                                        lr=0.0)
        np.testing.assert_array_equal(self.A, A0)
        np.testing.assert_array_equal(self.B, B0)
        np.testing.assert_array_equal(A_new, A0)
        np.testing.assert_array_equal(B_new, B0)
        self.assertEqual(stats["update_norm"], 0.0)

    def test_update_norm_clipping(self):
        _, _, stats = ff_update(self.A, self.B, self.pos, self.neg, lr=10.0,
                                max_update_norm=0.01)
        self.assertLessEqual(stats["update_norm"], 0.01 + 1e-12)

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            ff_update(self.A, self.B, np.zeros((4, 8)), self.neg, lr=0.1)
        with self.assertRaises(ValueError):
            ff_update(self.A, np.zeros((16, 3)), self.pos, self.neg, lr=0.1)


class TestHebbian(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)
        self.W = self.rng.normal(0, 0.1, (8, 12))
        self.pre = self.rng.normal(0, 1, (16, 12))
        self.post = self.rng.normal(0, 1, (16, 8))

    def test_positive_modulator_strengthens_coactive(self):
        W_new, stats = hebbian_update(self.W, self.pre, self.post,
                                      modulator=1.0, lr=0.1)
        expected_delta = 0.1 * (self.post.T @ self.pre) / 16
        np.testing.assert_allclose(W_new - self.W, expected_delta)
        self.assertGreater(stats["update_norm"], 0.0)

    def test_negative_modulator_reverses_sign(self):
        W_pos, _ = hebbian_update(self.W, self.pre, self.post, 1.0, 0.1)
        W_neg, _ = hebbian_update(self.W, self.pre, self.post, -1.0, 0.1)
        np.testing.assert_allclose(W_pos - self.W, -(W_neg - self.W))

    def test_zero_modulator_is_decay_only(self):
        W_new, stats = hebbian_update(self.W, self.pre, self.post, 0.0, 0.1,
                                      decay=0.05)
        np.testing.assert_allclose(W_new, self.W * 0.95)
        self.assertEqual(stats["update_norm"], 0.0)

    def test_modulator_clamped_and_decay_shrinks(self):
        self.assertEqual(clamp_modulator(5.0), 1.0)
        self.assertEqual(clamp_modulator(-5.0), -1.0)
        W_new, _ = hebbian_update(self.W, self.pre, self.post, 0.0, 0.1,
                                  decay=0.5)
        self.assertLess(np.linalg.norm(W_new), np.linalg.norm(self.W))

    def test_update_norm_clipping_and_no_mutation(self):
        W0 = self.W.copy()
        _, stats = hebbian_update(self.W, self.pre, self.post, 1.0, 100.0,
                                  max_update_norm=0.05)
        np.testing.assert_array_equal(self.W, W0)
        self.assertLessEqual(stats["update_norm"], 0.05 + 1e-12)

    def test_modulator_from_reward(self):
        self.assertEqual(modulator_from_reward(0.5), 0.5)
        self.assertGreater(modulator_from_reward(0.5, surprise=2.0), 0.5)
        self.assertLess(modulator_from_reward(-0.5, surprise=2.0), -0.5)
        self.assertEqual(modulator_from_reward(1.0, surprise=10.0), 1.0)

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            hebbian_update(self.W, np.zeros((4, 3)), self.post[:4], 1.0, 0.1)


class TestController(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.base = {"layer0": self.rng.normal(0, 1, (10, 10)),
                     "layer1": self.rng.normal(0, 1, (5, 10))}
        self.A, self.B = _adapter(self.rng)
        proto = self.rng.normal(0, 1, 16)
        self.pos = proto + self.rng.normal(0, 0.1, (16, 16))
        self.neg = self.rng.normal(0, 1, (16, 16))

    def test_frozen_base_guard(self):
        ctl = PlasticityController()
        ctl.register_base("base", self.base)
        self.assertTrue(ctl.verify_base_unchanged("base", self.base))
        # Plasticity steps never touch the base.
        ctl.ff_step("adapter", self.A, self.B, self.pos, self.neg, lr=0.05)
        ctl.assert_base_unchanged("base", self.base)
        # A mutated copy is detected.
        mutated = {k: v.copy() for k, v in self.base.items()}
        mutated["layer0"][0, 0] += 1e-9
        self.assertFalse(ctl.verify_base_unchanged("base", mutated))
        with self.assertRaises(RuntimeError):
            ctl.assert_base_unchanged("base", mutated)
        with self.assertRaises(KeyError):
            ctl.verify_base_unchanged("unregistered", self.base)

    def test_hash_stable_and_sensitive(self):
        self.assertEqual(hash_weights(self.base), hash_weights(self.base))
        other = {k: v.copy() for k, v in self.base.items()}
        other["layer1"][0, 0] += 1.0
        self.assertNotEqual(hash_weights(self.base), hash_weights(other))

    def test_disabled_is_noop(self):
        ctl = PlasticityController(enabled=False)
        A_new, B_new, stats = ctl.ff_step("adapter", self.A, self.B,
                                          self.pos, self.neg, lr=1.0)
        np.testing.assert_array_equal(A_new, self.A)
        np.testing.assert_array_equal(B_new, self.B)
        self.assertFalse(stats["applied"])
        W = self.rng.normal(0, 0.1, (8, 12))
        W_new, stats = ctl.hebbian_step(
            "readout", W, self.rng.normal(0, 1, (4, 12)),
            self.rng.normal(0, 1, (4, 8)), modulator=1.0, lr=1.0)
        np.testing.assert_array_equal(W_new, W)
        self.assertFalse(stats["applied"])
        self.assertEqual(ctl.rollbacks, 0)

    def test_drift_guard_rolls_back(self):
        ctl = PlasticityController(max_cumulative_norm=0.05)
        W = np.zeros((4, 4))
        ctl.snapshot("readout", W)
        pre = np.ones((1, 4))
        post = np.ones((1, 4))
        applied = 0
        current = W
        for _ in range(50):
            current, stats = ctl.hebbian_step("readout", current, pre, post,
                                              modulator=1.0, lr=0.01)
            if stats["applied"]:
                applied += 1
            else:
                break
        self.assertGreater(applied, 0)
        self.assertFalse(stats["applied"])
        self.assertEqual(stats["reason"], "drift_rollback")
        # Rolled back exactly to the snapshot, budget reset.
        np.testing.assert_array_equal(current, W)
        self.assertEqual(ctl.cumulative_norm("readout"), 0.0)
        self.assertEqual(ctl.rollbacks, 1)
        # After rollback, adaptation can proceed again within budget.
        current, stats = ctl.hebbian_step("readout", current, pre, post,
                                          modulator=1.0, lr=0.01)
        self.assertTrue(stats["applied"])

    def test_ff_drift_guard_rolls_back_pair(self):
        ctl = PlasticityController(max_cumulative_norm=1e-9)
        A_new, B_new, stats = ctl.ff_step("adapter", self.A, self.B,
                                          self.pos, self.neg, lr=0.05)
        self.assertFalse(stats["applied"])
        np.testing.assert_allclose(A_new, self.A)
        np.testing.assert_allclose(B_new, self.B)


class TestAdaLNGain(unittest.TestCase):
    def test_zero_residual_keeps_base_gain(self):
        gain = adaln_gain_from_residual(np.zeros(8), base_gain=1.5)
        np.testing.assert_allclose(gain, np.full(8, 1.5))

    def test_large_residual_damps_gain_bounded(self):
        gain = adaln_gain_from_residual(np.array([0.0, 10.0, 1000.0]),
                                        base_gain=1.0, alpha=0.1)
        self.assertAlmostEqual(gain[0], 1.0)
        self.assertLess(gain[1], gain[0])
        self.assertGreaterEqual(gain[2], 0.25)  # min_gain floor

    def test_batch_residual_averaged(self):
        gain = adaln_gain_from_residual(np.ones((4, 3)), base_gain=2.0)
        self.assertEqual(gain.shape, (3,))
        self.assertTrue(np.all(gain < 2.0))


if __name__ == "__main__":
    unittest.main()
