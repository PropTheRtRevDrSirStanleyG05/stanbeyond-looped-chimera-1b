"""8GB training optimizations: GaLore/APOLLO/LOMO (orthogonal update-rule
x execution axes), CPU-offloaded activation checkpoints, fused chunked
cross-entropy.  Pure-Python accounting/config tests run anywhere; torch
tests skip cleanly without torch and run in CI."""

import copy
import math
import unittest

from chimera1b.config import ChimeraConfig, parameter_accounting, \
    tiny_test_fixture
from chimera1b.optimizers import (low_rank_eligible, parameter_shapes,
                                  vram_accounting)
from chimera1b.trainer import TrainConfig
from chimera1b.trainer_gui import GuiSettings

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestVramAccounting(unittest.TestCase):
    def test_parameter_shapes_sum_exact(self):
        cfg = ChimeraConfig()
        shapes = parameter_shapes(cfg)
        accounting = parameter_accounting(cfg)
        self.assertEqual(
            sum(math.prod(s) for _n, s, t in shapes if t),
            accounting["trainable_total"])
        self.assertEqual(
            sum(math.prod(s) for _n, s, _t in shapes),
            accounting["stored_total"])
        self.assertEqual(accounting["stored_total"], 1_096_801_433)
        self.assertEqual(accounting["active_per_text_sweep"], 477_520_025)

    def test_components_sum_to_total(self):
        for optimizer in ("adamw8bit", "galore", "apollo", "lomo"):
            for fused in (False, True):
                row = vram_accounting(optimizer=optimizer, rank=128,
                                      fused_backward=fused)
                self.assertEqual(
                    row["total_resident_bytes"],
                    row["weights_bytes"] + row["gradients_bytes"]
                    + row["optimizer_state_bytes"]
                    + row["projection_matrix_bytes"]
                    + row["activations_estimate_bytes"]
                    + row["cuda_allowance_bytes"])

    def test_exact_weight_and_grad_bytes(self):
        row = vram_accounting(optimizer="galore", rank=128)
        self.assertEqual(row["weights_bytes"], 1_096_801_433 * 2)
        self.assertEqual(row["gradients_bytes"], 1_087_364_201 * 2)
        fused = vram_accounting(optimizer="galore", rank=128,
                                fused_backward=True)
        # Largest single parameter: vision projection 1536 x 6912.
        self.assertEqual(fused["gradients_bytes"], 1536 * 6912 * 2)
        self.assertEqual(fused["optimizer_state_bytes"],
                         row["optimizer_state_bytes"])

    def test_galore_state_exact_from_shapes(self):
        cfg = ChimeraConfig()
        rank = 128
        expected_state = expected_proj = 0
        for name, shape, trainable in parameter_shapes(cfg):
            if not trainable:
                continue
            if low_rank_eligible(name, shape, rank):
                expected_state += rank * max(shape) * 8
                expected_proj += rank * min(shape) * 2
            else:
                expected_state += math.prod(shape) * 8
        row = vram_accounting(cfg, optimizer="galore", rank=rank)
        self.assertEqual(row["optimizer_state_bytes"], expected_state)
        self.assertEqual(row["projection_matrix_bytes"], expected_proj)
        # Low-rank state is far below full fp32 Adam (8 bytes/param).
        self.assertLess(expected_state + expected_proj,
                        1_087_364_201 * 8 // 4)

    def test_recommended_and_combo_totals_well_below_8gb(self):
        default = TrainConfig().vram_estimate()
        self.assertEqual(default["optimizer"], "galore")
        self.assertLess(default["total_resident_gb"], 6.0)
        combo = vram_accounting(optimizer="galore", rank=128,
                                fused_backward=True)
        self.assertLess(combo["total_resident_gb"], 4.0)
        combo_apollo = vram_accounting(optimizer="apollo", rank=128,
                                       fused_backward=True)
        self.assertEqual(combo["total_resident_bytes"],
                         combo_apollo["total_resident_bytes"])
        lomo = vram_accounting(optimizer="lomo")
        self.assertLess(lomo["total_resident_gb"], 3.0)
        # Rank 256 still fits, with less headroom.
        rank256 = vram_accounting(optimizer="galore", rank=256)
        self.assertLess(rank256["total_resident_gb"], 8.0)
        self.assertGreater(rank256["total_resident_gb"],
                           default["total_resident_gb"])

    def test_activation_modes_ordering(self):
        totals = {mode: vram_accounting(
            optimizer="galore", rank=128,
            activation_checkpoint=mode)["activations_estimate_bytes"]
            for mode in ("none", "gpu", "cpu_offload")}
        self.assertGreater(totals["none"], totals["gpu"])
        self.assertGreater(totals["gpu"], totals["cpu_offload"])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            vram_accounting(optimizer="nope")
        with self.assertRaises(ValueError):
            vram_accounting(activation_checkpoint="nope")


class TestTrainConfigAxes(unittest.TestCase):
    def test_defaults_are_recommended_combo(self):
        cfg = TrainConfig()
        self.assertEqual(cfg.optimizer, "apollo_mini+lomo")
        self.assertFalse(cfg.fused)
        self.assertEqual(cfg.activation_checkpoint, "cpu_offload")
        self.assertTrue(cfg.use_chunked_ce)
        self.assertFalse(cfg.use_liger)

    def test_fused_combos_are_first_class(self):
        for rule in ("galore", "apollo", "adamw8bit"):
            cfg = TrainConfig(optimizer=rule, fused_backward=True)
            self.assertTrue(cfg.fused)
        self.assertTrue(TrainConfig(optimizer="lomo").fused)

    def test_conflicts_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            TrainConfig(optimizer="galore", eight_bit_adam=True)
        with self.assertRaises(ValueError):
            TrainConfig(optimizer="adamw8bit", eight_bit_adam=False)
        with self.assertRaises(ValueError):
            TrainConfig(optimizer="nope")
        with self.assertRaises(ValueError):
            TrainConfig(activation_checkpoint="nope")
        with self.assertRaises(ValueError):
            TrainConfig(low_rank_rank=0)
        with self.assertRaises(ValueError):
            TrainConfig(gradient_checkpointing=False,
                        activation_checkpoint="cpu_offload")

    def test_legacy_gradient_checkpointing_mapping(self):
        cfg = TrainConfig(gradient_checkpointing=True,
                          activation_checkpoint="gpu")
        self.assertEqual(cfg.activation_checkpoint, "gpu")
        cfg = TrainConfig(gradient_checkpointing=False,
                          activation_checkpoint="none")
        self.assertEqual(cfg.activation_checkpoint, "none")

    def test_gui_settings_round_trip_and_vram_text(self):
        settings = GuiSettings(optimizer="apollo", fused_backward=True,
                               low_rank_rank=256)
        cfg = settings.to_train_config()
        self.assertEqual(cfg.optimizer, "apollo")
        self.assertTrue(cfg.fused)
        self.assertEqual(cfg.low_rank_rank, 256)
        text = settings.vram_estimate_text()
        self.assertIn("apollo+lomo", text)
        self.assertIn("GB of 8 GB", text)
        self.assertEqual(
            [p for p in settings.validate()
             if "dataset" not in p.lower()], [])


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestLowRankOptimizers(unittest.TestCase):
    def _toy(self):
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(64, 128), nn.SiLU(),
                             nn.Linear(128, 64))

    def _train_steps(self, optimizer_factory, steps=30):
        model = self._toy()
        x = torch.randn(32, 64)
        y = torch.randn(32, 64)
        opt = optimizer_factory(model)
        first = None
        for _ in range(steps):
            opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            if first is None:
                first = float(loss)
            loss.backward()
            opt.step()
        return first, float(F.mse_loss(model(x), y)), opt

    def test_galore_reduces_loss_and_state_is_low_rank(self):
        from chimera1b.optimizers import GaLoreOptimizer
        first, last, _opt = self._train_steps(
            lambda m: GaLoreOptimizer(m.named_parameters(), lr=5e-3,
                                      rank=16, update_proj_gap=10,
                                      weight_decay=0.0))
        self.assertLess(last, first)
        # State-memory check needs matrices above the eligibility
        # threshold (numel >= 65536, min dim > rank).
        torch.manual_seed(0)
        big = nn.Sequential(nn.Linear(256, 512), nn.Linear(512, 256))
        opt = GaLoreOptimizer(big.named_parameters(), lr=1e-3, rank=16,
                              weight_decay=0.0)
        big(torch.randn(4, 256)).sum().backward()
        opt.step()
        full_adam_bytes = sum(p.numel() for p in big.parameters()) * 8
        self.assertLess(opt.state_memory_bytes(), full_adam_bytes // 2)

    def test_apollo_reduces_loss(self):
        from chimera1b.optimizers import ApolloOptimizer
        first, last, _opt = self._train_steps(
            lambda m: ApolloOptimizer(m.named_parameters(), lr=5e-3,
                                      rank=16, update_proj_gap=10,
                                      weight_decay=0.0))
        self.assertLess(last, first)

    def test_projection_shapes(self):
        from chimera1b.optimizers import GaLoreOptimizer
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(256, 512), nn.Linear(512, 256))
        opt = GaLoreOptimizer(model.named_parameters(), lr=1e-3, rank=16)
        loss = model(torch.randn(4, 256)).sum()
        loss.backward()
        opt.step()
        bases = [s for s in opt.core._states.values() if "basis" in s]
        self.assertEqual(len(bases), 2)
        for state in bases:
                self.assertEqual(state["basis"].shape[1], 16)
                self.assertEqual(state["exp_avg"].shape[0]
                                 if state["side"] == "left"
                                 else state["exp_avg"].shape[1], 16)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestFusedBackward(unittest.TestCase):
    def _toy(self):
        torch.manual_seed(1)
        return nn.Sequential(nn.Linear(64, 128), nn.SiLU(),
                             nn.Linear(128, 64))

    def _run(self, rule, fused, steps=3):
        from chimera1b.optimizers import (ApolloOptimizer,
                                          FusedBackwardOptimizer,
                                          GaLoreOptimizer)
        model = self._toy()
        x = torch.randn(16, 64)
        y = torch.randn(16, 64)
        kwargs = dict(lr=5e-3, rank=16, update_proj_gap=2,
                      weight_decay=0.01)
        if fused:
            opt = FusedBackwardOptimizer(
                model.named_parameters(), rule=rule,
                per_layer_clip=0.0, **kwargs)
            for _ in range(steps):
                opt.begin_step(expected_backwards=1)
                opt.set_lr(5e-3)
                loss = F.mse_loss(model(x), y)
                loss.backward()
                # Gradients freed by hooks, before finish_step.
                for p in model.parameters():
                    self.assertIsNone(p.grad)
                opt.finish_step()
            opt.close()
        else:
            cls = GaLoreOptimizer if rule == "galore" else ApolloOptimizer
            opt = cls(model.named_parameters(), **kwargs)
            for _ in range(steps):
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                loss.backward()
                opt.step()
        return [p.detach().clone() for p in model.parameters()]

    def test_galore_lomo_matches_galore_standard(self):
        standard = self._run("galore", fused=False)
        fused = self._run("galore", fused=True)
        for a, b in zip(standard, fused):
            self.assertTrue(torch.allclose(a, b, atol=1e-6),
                            f"max diff {(a - b).abs().max()}")

    def test_apollo_lomo_matches_apollo_standard(self):
        standard = self._run("apollo", fused=False)
        fused = self._run("apollo", fused=True)
        for a, b in zip(standard, fused):
            self.assertTrue(torch.allclose(a, b, atol=1e-6),
                            f"max diff {(a - b).abs().max()}")

    def test_lomo_sgd_and_adam8bit_fused_reduce_loss(self):
        from chimera1b.optimizers import FusedBackwardOptimizer
        for rule in ("lomo", "adamw8bit"):
            model = self._toy()
            x, y = torch.randn(16, 64), torch.randn(16, 64)
            opt = FusedBackwardOptimizer(
                model.named_parameters(), rule=rule, lr=5e-3,
                weight_decay=0.0, per_layer_clip=0.0)
            first = float(F.mse_loss(model(x), y))
            for _ in range(30):
                opt.begin_step(1)
                F.mse_loss(model(x), y).backward()
                opt.finish_step()
            opt.close()
            self.assertLess(float(F.mse_loss(model(x), y)), first, rule)

    def test_fused_accumulation_updates_once(self):
        from chimera1b.optimizers import FusedBackwardOptimizer
        model = self._toy()
        before = [p.detach().clone() for p in model.parameters()]
        x, y = torch.randn(8, 64), torch.randn(8, 64)
        opt = FusedBackwardOptimizer(
            model.named_parameters(), rule="galore", lr=5e-3, rank=16,
            weight_decay=0.0, per_layer_clip=0.0)
        opt.begin_step(expected_backwards=2)
        (F.mse_loss(model(x), y) / 2).backward()
        # Nothing applied yet: gradients are in CPU accumulation buffers.
        for a, b in zip(before, model.parameters()):
            self.assertTrue(torch.equal(a, b.detach()))
        (F.mse_loss(model(x), y) / 2).backward()
        stats = opt.finish_step()
        opt.close()
        self.assertGreater(stats["updated"], 0)
        changed = any(not torch.equal(a, b.detach())
                      for a, b in zip(before, model.parameters()))
        self.assertTrue(changed)
        for p in model.parameters():
            self.assertIsNone(p.grad)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestCpuOffloadCheckpoint(unittest.TestCase):
    def _run_model(self, mode):
        from chimera1b.model import LoopedChimera
        torch.manual_seed(7)
        model = LoopedChimera(tiny_test_fixture())
        model.train()
        model.activation_checkpoint = mode
        ids = torch.randint(0, 640, (2, 24))
        labels = ids.clone()
        labels[:, :4] = -100
        out = model(ids, n_passes=2, labels=labels, return_aux=True,
                    return_logits=False)
        out["loss"].backward()
        grads = {n: (p.grad.clone() if p.grad is not None else None)
                 for n, p in model.named_parameters()}
        return float(out["loss"]), float(out["lm_loss"]), grads

    def test_cpu_offload_matches_no_checkpoint(self):
        loss_none, lm_none, grads_none = self._run_model("none")
        loss_off, lm_off, grads_off = self._run_model("cpu_offload")
        self.assertAlmostEqual(loss_none, loss_off, places=5)
        self.assertAlmostEqual(lm_none, lm_off, places=5)
        for name in grads_none:
            a, b = grads_none[name], grads_off[name]
            self.assertEqual(a is None, b is None, name)
            if a is not None:
                self.assertTrue(
                    torch.allclose(a, b, atol=1e-5, rtol=1e-4),
                    f"{name} max diff {(a - b).abs().max()}")

    def test_gpu_mode_matches_no_checkpoint(self):
        loss_none, _lm, grads_none = self._run_model("none")
        loss_gpu, _lm2, grads_gpu = self._run_model("gpu")
        self.assertAlmostEqual(loss_none, loss_gpu, places=5)
        for name in grads_none:
            a, b = grads_none[name], grads_gpu[name]
            if a is not None and b is not None:
                self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-4),
                                name)

    def test_generic_checkpoint_rng_and_structure(self):
        from chimera1b.checkpointing import cpu_offload_checkpoint
        torch.manual_seed(3)
        layer = nn.Linear(16, 16)
        x = torch.randn(4, 16, requires_grad=True)

        def fn(inp, state):
            return {"y": layer(inp) + state["s"]
                    + torch.randn_like(inp) * 0.0,
                    "state": {"s": state["s"] * 2, "hist": [1, 2]}}

        state = {"s": torch.randn(4, 16, requires_grad=True)}
        out = cpu_offload_checkpoint(fn, x, state)
        out["y"].sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(state["s"].grad)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestChunkedCrossEntropy(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(5)
        hidden = torch.randn(3, 37, 32, requires_grad=True)
        weight = torch.randn(50, 32, requires_grad=True)
        labels = torch.randint(0, 50, (3, 37))
        labels[:, :5] = -100
        labels[0, 10] = -100
        return hidden, weight, labels

    def test_equivalence_forward_and_grad(self):
        from chimera1b.losses import chunked_cross_entropy
        hidden, weight, labels = self._inputs()
        hidden2 = hidden.detach().clone().requires_grad_(True)
        weight2 = weight.detach().clone().requires_grad_(True)
        # chunk 16 does not divide 111 positions
        loss = chunked_cross_entropy(hidden, weight, labels, chunk_size=16)
        logits = hidden2 @ weight2.T
        ref = F.cross_entropy(logits.reshape(-1, 50), labels.reshape(-1),
                              ignore_index=-100)
        self.assertAlmostEqual(float(loss), float(ref), delta=1e-5)
        loss.backward()
        ref.backward()
        self.assertTrue(torch.allclose(hidden.grad, hidden2.grad,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(weight.grad, weight2.grad,
                                       atol=1e-6))

    def test_z_loss_and_softcap_equivalence(self):
        from chimera1b.losses import chunked_cross_entropy
        hidden, weight, labels = self._inputs()
        hidden2 = hidden.detach().clone().requires_grad_(True)
        weight2 = weight.detach().clone().requires_grad_(True)
        loss = chunked_cross_entropy(
            hidden, weight, labels, chunk_size=10,
            z_loss_weight=1e-4, softcap=30.0)
        logits = 30.0 * torch.tanh((hidden2 @ weight2.T) / 30.0)
        flat_labels = labels.reshape(-1)
        mask = flat_labels != -100
        ref = F.cross_entropy(logits.reshape(-1, 50), flat_labels,
                              ignore_index=-100) \
            + 1e-4 * (torch.logsumexp(
                logits.reshape(-1, 50), dim=-1)[mask] ** 2).mean()
        self.assertAlmostEqual(float(loss), float(ref), delta=1e-5)
        loss.backward()
        ref.backward()
        self.assertTrue(torch.allclose(hidden.grad, hidden2.grad,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(weight.grad, weight2.grad,
                                       atol=1e-6))

    def test_all_ignored_is_zero_with_zero_grads(self):
        from chimera1b.losses import chunked_cross_entropy
        hidden, weight, _labels = self._inputs()
        labels = torch.full((3, 37), -100)
        loss = chunked_cross_entropy(hidden, weight, labels, chunk_size=16)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(hidden.grad, torch.zeros_like(hidden)))

    def test_liger_flag_falls_back_cleanly_on_cpu(self):
        from chimera1b.losses import chunked_cross_entropy
        hidden, weight, labels = self._inputs()
        loss = chunked_cross_entropy(hidden, weight, labels, chunk_size=16,
                                     use_liger=True)
        ref = F.cross_entropy(
            (hidden.detach() @ weight.detach().T).reshape(-1, 50),
            labels.reshape(-1), ignore_index=-100)
        self.assertAlmostEqual(float(loss), float(ref), delta=1e-5)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTrainerIntegration(unittest.TestCase):
    def test_trainer_combos_smoke(self):
        import json
        import os
        import tempfile
        from chimera1b.trainer import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            dataset = os.path.join(tmp, "data.jsonl")
            with open(dataset, "w") as fh:
                for i in range(8):
                    fh.write(json.dumps(
                        {"text": f"hello chimera {i} " * 8}) + "\n")
            for optimizer, fused in (("galore", False), ("galore", True),
                                     ("apollo", True), ("lomo", False),
                                     ("adamw8bit", True)):
                cfg = TrainConfig(
                    dataset_path=dataset,
                    output_dir=os.path.join(tmp, "ckpt"),
                    seq_len=64, tbptt_chunk=32, grad_accum=1,
                    loop_passes=2, max_steps=1, warmup_steps=1,
                    optimizer=optimizer, fused_backward=fused,
                    low_rank_rank=16, activation_checkpoint="cpu_offload",
                    save_every=100, log_every=1)
                trainer = Trainer(model_cfg=tiny_test_fixture(),
                                  train_cfg=cfg,
                                  on_log=lambda m: None)
                result = trainer.train()
                self.assertEqual(result["steps"], 1, optimizer)
                self.assertTrue(
                    math.isfinite(result["final"]["loss"]), optimizer)
                self.assertIn("estimated_resident_gb", result["final"])


if __name__ == "__main__":
    unittest.main()
