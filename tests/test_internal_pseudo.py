"""Internal Pseudo-AI organ tests.

NumPy reference-semantics tests always run; torch organ tests skip
cleanly when torch is absent (CI installs CPU torch and runs them).
"""

import unittest

import numpy as np

from chimera1b.internal_pseudo import (
    OPS, apply_arithmetic_numpy, arithmetic_results_numpy,
    internal_pseudo_param_count, interval_numpy, uncertainty_numpy,
)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _one_hot(index):
    w = np.zeros(len(OPS))
    w[index] = 1.0
    return w


class TestArithmeticSemanticsNumpy(unittest.TestCase):
    def test_each_op_exact(self):
        a, b = 6.0, 3.0
        expected = {"add": 9.0, "sub": 3.0, "mul": 18.0,
                    "div": 6.0 * 3.0 / (9.0 + 1e-6),
                    "min": 3.0, "max": 6.0}
        for i, op in enumerate(OPS):
            got = apply_arithmetic_numpy(a, b, _one_hot(i))
            self.assertAlmostEqual(float(got), expected[op], places=9,
                                   msg=op)

    def test_division_near_zero_is_safe(self):
        got = apply_arithmetic_numpy(5.0, 0.0, _one_hot(OPS.index("div")))
        self.assertTrue(np.isfinite(got))
        self.assertAlmostEqual(float(got), 0.0, places=9)

    def test_soft_mix_is_weighted_sum(self):
        a = np.array([2.0, -4.0])
        b = np.array([1.0, 0.5])
        w = np.full((2, len(OPS)), 1.0 / len(OPS))
        got = apply_arithmetic_numpy(a, b, w)
        expected = arithmetic_results_numpy(a, b).mean(axis=-1)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_results_shape(self):
        results = arithmetic_results_numpy(
            np.zeros((3, 4)), np.ones((3, 4)))
        self.assertEqual(results.shape, (3, 4, len(OPS)))


class TestIntervalAndUncertaintyNumpy(unittest.TestCase):
    def test_interval_ordering_and_width(self):
        center = np.array([-2.0, 0.0, 3.0])
        raw = np.array([-5.0, 0.0, 4.0])
        lo, hi, width = interval_numpy(center, raw)
        self.assertTrue(np.all(hi >= lo))
        self.assertTrue(np.all(width >= 0))
        np.testing.assert_allclose(hi - lo, width, rtol=1e-12)
        np.testing.assert_allclose(0.5 * (lo + hi), center, rtol=1e-12)

    def test_uncertainty_nonnegative(self):
        rng = np.random.default_rng(0)
        unc = uncertainty_numpy(rng.normal(size=(5, 7)) * 3)
        self.assertEqual(unc.shape, (5,))
        self.assertTrue(np.all(unc >= 0))


class TestParamBudget(unittest.TestCase):
    def test_param_count_under_6m_at_d1536(self):
        count = internal_pseudo_param_count(d_model=1536, rank=128)
        print(f"\nInternalPseudoOrgans params at d=1536, rank=128: "
              f"{count:,}")
        self.assertLess(count, 6_000_000)
        self.assertGreater(count, 0)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestOrgansTorch(unittest.TestCase):
    D = 64  # small fixture dim; budget is asserted at 1536 separately

    def setUp(self):
        torch.manual_seed(0)
        from chimera1b.internal_pseudo import InternalPseudoOrgans
        self.organs = InternalPseudoOrgans(self.D, rank=16, channels=8)
        self.organs.eval()
        self.h = torch.randn(2, 5, self.D)

    def test_shape_preservation_and_aux(self):
        h_out, aux = self.organs(self.h)
        self.assertEqual(h_out.shape, self.h.shape)
        self.assertEqual(aux["uncertainty"].shape, (2, 5))
        self.assertEqual(aux["halt_bias"].shape, (2, 5))
        self.assertEqual(aux["organ_gates"].shape, (2, 5, 4))
        self.assertEqual(aux["logit_bias"].shape, (2, 5, 640))
        self.assertEqual(aux["interval_lo"].shape, (2, 5, 8))
        self.assertTrue(torch.isfinite(h_out).all())

    def test_gates_in_unit_interval(self):
        _, aux = self.organs(self.h)
        gates = aux["organ_gates"]
        self.assertTrue(torch.all(gates >= 0))
        self.assertTrue(torch.all(gates <= 1))
        torch.testing.assert_close(
            gates.sum(-1), torch.ones(2, 5), atol=1e-6, rtol=0)
        for name, gate in aux["write_gates"].items():
            self.assertTrue(torch.all(gate >= 0), name)
            self.assertTrue(torch.all(gate <= 1), name)

    def test_uncertainty_nonnegative_and_interval_ordered(self):
        _, aux = self.organs(self.h)
        self.assertTrue(torch.all(aux["uncertainty"] >= 0))
        self.assertTrue(torch.all(aux["halt_bias"] <= 0))
        self.assertTrue(torch.all(aux["interval_hi"] >= aux["interval_lo"]))
        self.assertTrue(torch.all(aux["interval_width"] >= 0))

    def test_arithmetic_op_results_match_numpy(self):
        from chimera1b.internal_pseudo import ArithmeticOrgan
        a = torch.tensor([[6.0, -2.0]])
        b = torch.tensor([[3.0, 0.5]])
        got = ArithmeticOrgan.op_results(a, b).numpy()
        expected = arithmetic_results_numpy(a.numpy(), b.numpy())
        np.testing.assert_allclose(got, expected, rtol=1e-6)

    def test_bracket_features_accepted(self):
        feats = torch.randn(2, 5, 16)
        h_out, aux = self.organs(self.h, bracket_features=feats)
        self.assertEqual(h_out.shape, self.h.shape)
        self.assertTrue(torch.isfinite(aux["logit_bias"]).all())

    def test_backward_reaches_organs(self):
        self.organs.train()
        h_out, aux = self.organs(self.h)
        loss = h_out.square().mean() + aux["uncertainty"].mean()
        loss.backward()
        grads = [p.grad for p in self.organs.parameters()
                 if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_param_count_exact_at_d1536(self):
        from chimera1b.internal_pseudo import InternalPseudoOrgans
        organs = InternalPseudoOrgans(1536, rank=128)
        count = organs.count_parameters()
        print(f"\nInternalPseudoOrgans torch params at d=1536: {count:,}")
        self.assertLess(count, 6_000_000)
        self.assertEqual(count, internal_pseudo_param_count(1536, 128))


if __name__ == "__main__":
    unittest.main()
