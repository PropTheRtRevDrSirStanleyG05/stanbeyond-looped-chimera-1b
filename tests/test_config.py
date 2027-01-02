import unittest

from chimera1b.config import (ChimeraConfig, EXPERT_DOMAINS,
                              parameter_accounting, tiny_test_fixture)


class TestParameterAccounting(unittest.TestCase):
    def setUp(self):
        self.cfg = ChimeraConfig()
        self.acct = parameter_accounting(self.cfg)

    def test_total_in_bounds(self):
        # Stanley: slightly over 1B is fine, definitively under 2B.
        self.assertGreater(self.acct["stored_total"], 1.0e9)
        self.assertLessEqual(self.acct["stored_total"], 1.3e9)
        self.assertLess(self.acct["stored_total"], 2.0e9)
        self.assertGreater(self.acct["trainable_total"], 1.0e9)
        self.assertLess(self.acct["trainable_total"], 2.0e9)

    def test_active_in_bounds(self):
        self.assertGreaterEqual(self.acct["active_per_text_sweep"], 400e6)
        self.assertLessEqual(self.acct["active_per_text_sweep"], 580e6)

    def test_geometry(self):
        self.assertEqual(self.cfg.d_model, 1536)
        self.assertEqual(self.cfg.n_blocks, 6)
        self.assertEqual(self.cfg.loop_min, 8)
        self.assertEqual(self.cfg.loop_max, 32)
        self.assertEqual(self.cfg.ring_slots, 512)
        self.assertEqual(self.cfg.ring_sink_slots, 4)
        self.assertEqual(self.cfg.ring_sliding_slots, 252)  # 4+252+256=512
        self.assertEqual(self.cfg.ring_landmark_slots, 256)
        self.assertEqual((self.cfg.attn_q_heads, self.cfg.attn_kv_heads,
                          self.cfg.attn_head_dim), (8, 2, 64))

    def test_blended_pathways_present(self):
        # All 9 components, blended into 3 pathways + JEPA separate.
        branches = self.acct["mixer_branches_per_block"]
        for name in ("unified_delta_recurrence", "liv_state_series",
                     "rosa_titans_bus", "jepa_predictor"):
            self.assertIn(name, branches)
            self.assertGreater(branches[name], 0)
        unblended = parameter_accounting(
            ChimeraConfig(blended_chimera=False))
        for name in ("state_matrix", "liv", "ttt_e2e", "sulora", "rosa",
                     "gated_deltanet", "titans", "rma", "jepa_predictor"):
            self.assertIn(name, unblended["mixer_branches_per_block"])

    def test_accounting_arithmetic_consistent(self):
        a = self.acct
        self.assertEqual(a["mixer_per_block"],
                         sum(a["mixer_branches_per_block"].values()))
        self.assertEqual(a["moe_per_block"], 9 * a["expert_params"])
        self.assertEqual(a["per_block_total"], a["mixer_per_block"]
                         + a["moe_per_block"] + a["router_per_block"])
        self.assertEqual(a["blocks_total"], 6 * a["per_block_total"])
        # active = stored - 36 inactive experts - mm projections - EMA
        self.assertEqual(
            a["active_per_text_sweep"],
            a["stored_total"] - a["inactive_routed_expert_params"]
            - a["vision_projection"] - a["audio_projection"]
            - a["jepa_ema_targets_stored"] - a["mtp_heads"])
        self.assertEqual(a["inactive_routed_expert_params"],
                         36 * a["expert_params"])

    def test_expert_domains_documented(self):
        self.assertIn("shared", EXPERT_DOMAINS)
        for i in range(8):
            self.assertIn(i, EXPERT_DOMAINS)

    def test_tiny_fixture_is_test_only_sized(self):
        tiny = tiny_test_fixture()
        acct = parameter_accounting(tiny)
        self.assertLess(acct["stored_total"], 5_000_000)
        self.assertEqual(tiny.vocab_size, self.cfg.vocab_size)

    def test_config_roundtrip(self):
        cfg = ChimeraConfig.from_dict(self.cfg.to_dict())
        self.assertEqual(cfg, self.cfg)


if __name__ == "__main__":
    unittest.main()
