"""Chunkwise kernel equivalence: chunkwise vs sequential, outputs AND
final states, across chunk sizes (including non-dividing lengths),
batch > 1, state carry across sequence splits, and (torch, CI) gradient
flow.  NumPy tests prove the formulas here; torch tests prove the
PyTorch mirror and branch-level integration on the tiny test fixture."""

import unittest
from dataclasses import replace

import numpy as np

from chimera1b import kernels as K
from chimera1b.config import ChimeraConfig, parameter_accounting, \
    tiny_test_fixture

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

rng = np.random.default_rng(1234)


def _randn(*shape, scale=0.5):
    return rng.standard_normal(shape) * scale


def _normalized(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class TestNumpyEquivalence(unittest.TestCase):
    def assertClose(self, a, b, tol=1e-10):
        err = float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) \
            if np.size(a) else 0.0
        self.assertLess(err, tol, f"max abs err {err:g} >= {tol:g}")

    def test_delta_rule_all_chunk_sizes(self):
        for T in (1, 5, 37, 64, 65, 130):
            B, H, D = 2, 3, 8
            q = _normalized(_randn(B, T, H, D))
            k = _normalized(_randn(B, T, H, D))
            v = _randn(B, T, H, D)
            beta = rng.random((B, T, H)) * 0.9
            decay = 0.99 + 0.01 * rng.random((B, T, H))
            S = _randn(B, H, D, D, scale=0.1)
            ref_out, ref_S = K.sequential_delta_rule_np(
                q, k, v, beta, decay, S)
            for cs in (1, 4, 16, 64, 200):
                with self.subTest(T=T, chunk_size=cs):
                    out, S_final = K.chunkwise_delta_rule_np(
                        q, k, v, beta, decay, S, chunk_size=cs)
                    self.assertClose(out, ref_out)
                    self.assertClose(S_final, ref_S)

    def test_delta_rule_strong_decay_and_beta(self):
        # decay far from the branch's [0.99, 1] range: ratios must stay
        # stable where a naive 1/D formulation would blow up.
        B, T, H, D = 2, 70, 2, 6
        q, k, v = (_randn(B, T, H, D) for _ in range(3))
        beta = rng.random((B, T, H))
        decay = np.full((B, T, H), 0.5)
        S = np.zeros((B, H, D, D))
        ref = K.sequential_delta_rule_np(q, k, v, beta, decay, S)
        out = K.chunkwise_delta_rule_np(q, k, v, beta, decay, S,
                                        chunk_size=64)
        self.assertClose(out[0], ref[0], tol=1e-9)
        self.assertClose(out[1], ref[1], tol=1e-9)

    def test_ttt_orientation_decay_one(self):
        # TTT-E2E is the delta rule on S = W^T with decay 1, eta <= 0.1.
        B, T, H, D = 2, 41, 4, 8
        q = _randn(B, T, H, D)
        k = _normalized(_randn(B, T, H, D))
        v = _randn(B, T, H, D)
        eta = rng.random((B, T, H)) * 0.1
        W = _randn(B, H, D, D, scale=0.1)
        # Sequential TTT in W layout (independent oracle).
        W_ref, outs = W.copy(), []
        for t in range(T):
            err = v[:, t] - np.einsum("bhij,bhj->bhi", W_ref, k[:, t])
            W_ref = W_ref + eta[:, t][:, :, None, None] * np.einsum(
                "bhi,bhj->bhij", err, k[:, t])
            outs.append(np.einsum("bhij,bhj->bhi", W_ref, q[:, t]))
        out, S = K.chunkwise_delta_rule_np(
            q, k, v, eta, np.ones_like(eta), W.transpose(0, 1, 3, 2),
            chunk_size=16)
        self.assertClose(out, np.stack(outs, 1))
        self.assertClose(S.transpose(0, 1, 3, 2), W_ref)

    def test_linear_attention_rma(self):
        for T in (1, 37, 65, 130):
            B, H, D = 2, 3, 8
            q = _normalized(_randn(B, T, H, D))
            k = _normalized(_randn(B, T, H, D))
            v = _randn(B, T, H, D)
            S = _randn(B, H, D, D, scale=0.1)
            ref = K.sequential_linear_attention_np(q, k, v, 0.995, S)
            for cs in (4, 16, 64):
                with self.subTest(T=T, chunk_size=cs):
                    out = K.chunkwise_linear_attention_np(
                        q, k, v, 0.995, S, chunk_size=cs)
                    self.assertClose(out[0], ref[0])
                    self.assertClose(out[1], ref[1])

    def test_diagonal_recurrence_liv(self):
        for T in (1, 37, 65, 130):
            B, D = 3, 16
            u = _randn(B, T, D)
            h0 = _randn(B, D)
            decays = {
                "scalar": 0.9,
                "per_channel": rng.random(D),
                "per_token_scalar": 0.5 + 0.5 * rng.random((B, T, 1)),
                "per_token_channel": 0.5 + 0.5 * rng.random((B, T, D)),
            }
            for name, decay in decays.items():
                ref = K.sequential_diagonal_recurrence_np(u, decay, h0)
                for cs in (4, 16, 64):
                    with self.subTest(T=T, decay=name, chunk_size=cs):
                        out = K.chunkwise_diagonal_recurrence_np(
                            u, decay, h0, chunk_size=cs)
                        self.assertClose(out[0], ref[0])
                        self.assertClose(out[1], ref[1])

    def test_state_carry_across_split(self):
        # Chunkwise on [0:50] then [50:130] with carried state must equal
        # sequential on the whole sequence (TBPTT contract).
        B, T, H, D = 2, 130, 2, 8
        q = _normalized(_randn(B, T, H, D))
        k = _normalized(_randn(B, T, H, D))
        v = _randn(B, T, H, D)
        beta = rng.random((B, T, H))
        decay = 0.99 + 0.01 * rng.random((B, T, H))
        S = _randn(B, H, D, D, scale=0.1)
        ref_out, ref_S = K.sequential_delta_rule_np(q, k, v, beta, decay, S)
        out1, S1 = K.chunkwise_delta_rule_np(
            q[:, :50], k[:, :50], v[:, :50], beta[:, :50], decay[:, :50],
            S, chunk_size=64)
        out2, S2 = K.chunkwise_delta_rule_np(
            q[:, 50:], k[:, 50:], v[:, 50:], beta[:, 50:], decay[:, 50:],
            S1, chunk_size=64)
        self.assertClose(np.concatenate([out1, out2], 1), ref_out)
        self.assertClose(S2, ref_S)

    def test_empty_sequence(self):
        q = np.zeros((2, 0, 2, 4))
        S = _randn(2, 2, 4, 4)
        out, S_final = K.chunkwise_delta_rule_np(
            q, q, q, np.zeros((2, 0, 2)), np.ones((2, 0, 2)), S)
        self.assertEqual(out.shape, q.shape)
        self.assertClose(S_final, S)
        u = np.zeros((2, 0, 4))
        out, h = K.chunkwise_diagonal_recurrence_np(u, 0.9, np.ones((2, 4)))
        self.assertEqual(out.shape, u.shape)
        self.assertClose(h, np.ones((2, 4)))

    def test_invalid_inputs_raise(self):
        q = _randn(1, 4, 1, 4)
        with self.assertRaises(ValueError):
            K.chunkwise_delta_rule_np(q, q, q, np.ones((1, 4, 1)),
                                      np.zeros((1, 4, 1)),
                                      np.zeros((1, 1, 4, 4)))
        with self.assertRaises(ValueError):
            K.chunkwise_diagonal_recurrence_np(
                np.zeros((1, 4, 4)), -np.ones((1, 4, 4)), np.zeros((1, 4)))
        with self.assertRaises(ValueError):
            K.chunkwise_linear_attention_np(q, q, q, 0.99,
                                            np.zeros((1, 1, 4, 4)),
                                            chunk_size=0)

    def test_config_defaults_and_accounting_unchanged(self):
        cfg = ChimeraConfig()
        self.assertTrue(cfg.use_chunkwise)
        self.assertEqual(cfg.chunk_size, 64)
        acct = parameter_accounting(cfg)
        # Chunkwise is compute, not parameters.
        self.assertEqual(acct["stored_total"], 1_096_801_241)
        self.assertEqual(acct["active_per_text_sweep"], 477_519_833)
        with self.assertRaises(AssertionError):
            replace(cfg, chunk_size=0)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTorchEquivalence(unittest.TestCase):
    def assertClose(self, a, b, tol=1e-5):
        err = (a - b).abs().max().item() if a.numel() else 0.0
        self.assertLess(err, tol, f"max abs err {err:g} >= {tol:g}")

    def _delta_inputs(self, B=2, T=37, H=3, D=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(B, T, H, D, generator=g)
        k = torch.nn.functional.normalize(
            torch.randn(B, T, H, D, generator=g), dim=-1)
        v = torch.randn(B, T, H, D, generator=g) * 0.5
        beta = torch.rand(B, T, H, generator=g) * 0.9
        decay = 0.99 + 0.01 * torch.rand(B, T, H, generator=g)
        S = torch.randn(B, H, D, D, generator=g) * 0.1
        return q, k, v, beta, decay, S

    def test_delta_forward_equivalence(self):
        for T in (1, 5, 37, 65, 130):
            inputs = self._delta_inputs(T=T)
            ref_out, ref_S = K.sequential_delta_rule(*inputs)
            for cs in (4, 16, 64, 200):
                with self.subTest(T=T, chunk_size=cs):
                    out, S = K.chunkwise_delta_rule(
                        *inputs, chunk_size=cs)
                    self.assertClose(out, ref_out)
                    self.assertClose(S, ref_S)

    def test_delta_matches_numpy_reference(self):
        inputs = self._delta_inputs(T=65)
        out, S = K.chunkwise_delta_rule(*inputs, chunk_size=16)
        ref_out, ref_S = K.chunkwise_delta_rule_np(
            *[x.numpy() for x in inputs], chunk_size=16)
        self.assertClose(out, torch.tensor(ref_out, dtype=out.dtype))
        self.assertClose(S, torch.tensor(ref_S, dtype=S.dtype))

    def test_diagonal_and_linear_forward_equivalence(self):
        g = torch.Generator().manual_seed(1)
        u = torch.randn(3, 65, 16, generator=g)
        h0 = torch.randn(3, 16, generator=g)
        for decay in (torch.rand(16, generator=g),
                      0.5 + 0.5 * torch.rand(3, 65, 16, generator=g)):
            ref = K.sequential_diagonal_recurrence(u, decay, h0)
            for cs in (4, 16, 64):
                out = K.chunkwise_diagonal_recurrence(
                    u, decay, h0, chunk_size=cs)
                self.assertClose(out[0], ref[0])
                self.assertClose(out[1], ref[1])
        q, k, v, _, _, S = self._delta_inputs(T=65)
        ref = K.sequential_linear_attention(q, k, v, 0.995, S)
        for cs in (4, 16, 64):
            out = K.chunkwise_linear_attention(q, k, v, 0.995, S,
                                               chunk_size=cs)
            self.assertClose(out[0], ref[0])
            self.assertClose(out[1], ref[1])

    def test_gradient_equivalence_delta(self):
        base = self._delta_inputs(T=37)

        def run(chunkwise):
            inputs = [x.clone().requires_grad_(True) for x in base]
            if chunkwise:
                out, S = K.chunkwise_delta_rule(*inputs, chunk_size=16)
            else:
                out, S = K.sequential_delta_rule(*inputs)
            loss = (out * torch.linspace(0.5, 1.5, out.shape[1])
                    .view(1, -1, 1, 1)).sum() + 0.3 * S.square().sum()
            loss.backward()
            return loss.item(), [x.grad.clone() for x in inputs]

        loss_c, grads_c = run(True)
        loss_s, grads_s = run(False)
        # fp32 summation-order difference on a ~29.5-magnitude loss;
        # observed 1.1e-5 in CI. Relative tolerance ~1.7e-5.
        self.assertAlmostEqual(loss_c, loss_s, delta=5e-4)
        for gc, gs in zip(grads_c, grads_s):
            self.assertClose(gc, gs, tol=1e-4)

    def test_gradient_equivalence_diagonal_and_linear(self):
        g = torch.Generator().manual_seed(2)
        u0 = torch.randn(2, 37, 16, generator=g)
        a0 = torch.rand(16, generator=g) * 0.9
        h00 = torch.randn(2, 16, generator=g)

        def run_diag(chunkwise):
            u, a, h0 = (x.clone().requires_grad_(True)
                        for x in (u0, a0, h00))
            fn = K.chunkwise_diagonal_recurrence if chunkwise \
                else K.sequential_diagonal_recurrence
            kwargs = {"chunk_size": 16} if chunkwise else {}
            out, h = fn(u, a, h0, **kwargs)
            loss = out.square().mean() + h.square().sum()
            loss.backward()
            return [x.grad.clone() for x in (u, a, h0)]

        for gc, gs in zip(run_diag(True), run_diag(False)):
            self.assertClose(gc, gs, tol=1e-4)

        base = self._delta_inputs(T=37)
        q0, k0, v0, S0 = base[0], base[1], base[2], base[5]

        def run_lin(chunkwise):
            q, k, v, S = (x.clone().requires_grad_(True)
                          for x in (q0, k0, v0, S0))
            fn = K.chunkwise_linear_attention if chunkwise \
                else K.sequential_linear_attention
            kwargs = {"chunk_size": 16} if chunkwise else {}
            out, S_final = fn(q, k, v, 0.995, S, **kwargs)
            loss = out.square().mean() + 0.3 * S_final.square().sum()
            loss.backward()
            return [x.grad.clone() for x in (q, k, v, S)]

        for gc, gs in zip(run_lin(True), run_lin(False)):
            self.assertClose(gc, gs, tol=1e-4)

    def test_branch_level_equivalence(self):
        """Each chunkwise branch vs its sequential scan, same weights,
        same input/state: outputs, final states, and parameter grads."""
        from chimera1b.model import (GatedDeltaNetBranch, LIVBranch,
                                     RMABranch, TTTE2EBranch)
        cfg_seq = replace(tiny_test_fixture(), blended_chimera=False, use_chunkwise=False)
        for cls in (LIVBranch, TTTE2EBranch, GatedDeltaNetBranch,
                    RMABranch):
            for cs in (4, 7, 64):
                with self.subTest(branch=cls.__name__, chunk_size=cs):
                    cfg_cw = replace(tiny_test_fixture(),
                                     use_chunkwise=True, chunk_size=cs)
                    torch.manual_seed(3)
                    branch_cw = cls(cfg_cw)
                    branch_seq = cls(cfg_seq)
                    branch_seq.load_state_dict(branch_cw.state_dict())
                    x0 = torch.randn(2, 37, cfg_cw.d_model)
                    results = []
                    for branch in (branch_cw, branch_seq):
                        x = x0.clone().requires_grad_(True)
                        out, state, _ = branch(x, None, {})
                        loss = out.square().mean()
                        if isinstance(state, tuple):
                            loss = loss + sum(
                                s.square().sum() for s in state
                                if s.numel())
                        else:
                            loss = loss + 0.1 * state.square().sum()
                        loss.backward()
                        grads = [p.grad.clone() if p.grad is not None
                                 else None
                                 for p in branch.parameters()]
                        results.append((out.detach(), state,
                                        x.grad.clone(), grads))
                    (out_c, state_c, xg_c, grads_c), \
                        (out_s, state_s, xg_s, grads_s) = results
                    self.assertClose(out_c, out_s, tol=1e-4)
                    states_c = state_c if isinstance(state_c, tuple) \
                        else (state_c,)
                    states_s = state_s if isinstance(state_s, tuple) \
                        else (state_s,)
                    for sc, ss in zip(states_c, states_s):
                        self.assertEqual(sc.shape, ss.shape)
                        self.assertClose(sc, ss, tol=1e-4)
                    self.assertClose(xg_c, xg_s, tol=1e-4)
                    for gc, gs in zip(grads_c, grads_s):
                        if gc is None:
                            self.assertIsNone(gs)
                        else:
                            self.assertClose(gc, gs, tol=1e-4)

    def test_full_model_chunkwise_vs_sequential(self):
        from chimera1b.model import LoopedChimera
        cfg_cw = replace(tiny_test_fixture(), blended_chimera=False, use_chunkwise=True,
                         chunk_size=16)
        cfg_seq = replace(tiny_test_fixture(), blended_chimera=False, use_chunkwise=False)
        torch.manual_seed(4)
        model_cw = LoopedChimera(cfg_cw)
        model_seq = LoopedChimera(cfg_seq)
        model_seq.load_state_dict(model_cw.state_dict())
        model_cw.eval()
        model_seq.eval()
        ids = torch.randint(0, cfg_cw.vocab_size, (2, 37))
        with torch.no_grad():
            out_c = model_cw(ids, n_passes=2, labels=ids)
            out_s = model_seq(ids, n_passes=2, labels=ids)
        self.assertClose(out_c["logits"], out_s["logits"], tol=1e-4)
        self.assertAlmostEqual(out_c["loss"].item(), out_s["loss"].item(),
                               places=4)
        for block_c, block_s in zip(out_c["states"], out_s["states"]):
            for name in ("liv", "ttt_e2e", "gated_deltanet", "rma"):
                sc, ss = block_c[name], block_s[name]
                if isinstance(sc, tuple):
                    for a, b in zip(sc, ss):
                        self.assertClose(a, b, tol=1e-4)
                else:
                    self.assertClose(sc, ss, tol=1e-4)


if __name__ == "__main__":
    unittest.main()
