from __future__ import annotations

import json
import unittest

import run_step2_4_audit as drill


class TestStep24AuditDrill(unittest.TestCase):
    def test_all_nine_drill_scenarios_pass_and_baselines_intact(self) -> None:
        report = drill.run_audit()
        self.assertTrue(report["all_scenarios_passed"])
        self.assertEqual(report["passed_count"], 9)
        self.assertEqual(report["total_scenarios"], 9)
        self.assertFalse(report["real_wxpusher_called"])
        self.assertTrue(report["no_trading_permissions"])

        baselines = report["frozen_and_active_baselines"]
        self.assertEqual(baselines["scoring_2_1_2_2"]["hash"], "3f4d8502e825f6b0")
        self.assertEqual(baselines["wash_2_3_a"]["hash"], "86dec1d9e11811fe")
        self.assertEqual(baselines["concentration_2_3_b"]["hash"], "715e195859b48556")
        self.assertEqual(baselines["rug_2_3_c"]["hash"], "e66e4cef45029580")

        md = drill.render_markdown(report)
        self.assertIn("9 / 9", md)
        self.assertNotIn("MOCK_WXPUSHER_TOKEN_DO_NOT_LEAK", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
