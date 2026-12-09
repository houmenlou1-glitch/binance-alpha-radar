#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar.backtest import BacktestSpecConfig, run_walk_forward_backtest
from radar.sensitivity import _extract_oos_observations, compute_outlier_dependence, run_interval_sensitivity


class TestStep25CSensitivity(unittest.TestCase):
    def _make_candles(self, interval_ms: int, count: int = 80) -> list:
        base = 1765000000000
        rows = []
        price = 1.0
        for i in range(count):
            ot = base + i * interval_ms
            price = price * (1.02 if i % 3 != 0 else 0.97)
            vol = 50000.0 if i != 35 else 400000.0
            rows.append([
                str(ot),
                f"{price * 0.99:.6f}",
                f"{price * 1.03:.6f}",
                f"{price * 0.98:.6f}",
                f"{price:.6f}",
                f"{vol:.2f}",
                str(ot + interval_ms - 1),
                f"{vol:.2f}",
            ])
        return rows

    def test_sensitivity_separates_intervals_and_preserves_exploratory_label(self):
        now_ms = 1765000000000 + 100 * 3_600_000
        series_1h = [
            {"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "candles": self._make_candles(3_600_000, 90)},
            {"alpha_id": "A2", "symbol": "T2", "chain_family": "Solana", "candles": self._make_candles(3_600_000, 90)},
        ]
        res = run_interval_sensitivity(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms)
        self.assertEqual(res["analysis_type"], "EXPLORATORY_SENSITIVITY_ONLY")
        self.assertFalse(res["is_independent_validation"])
        self.assertEqual(res["momentum_window_bars"], 24)
        self.assertEqual(len(res["cost_sensitivity"]), 3)
        self.assertEqual(len(res["wash_threshold_sensitivity"]), 3)
        self.assertEqual(len(res["momentum_filter_and_outlier_sensitivity"]), 3)
        # Higher cost must yield lower or equal net mean return than lower cost
        self.assertGreaterEqual(
            res["cost_sensitivity"][0]["net_mean_return_pct"],
            res["cost_sensitivity"][2]["net_mean_return_pct"],
        )
        # Frozen baseline spec untouched
        self.assertEqual(BacktestSpecConfig().fee_bps_per_side, 30.0)
        self.assertEqual(BacktestSpecConfig().slippage_bps_per_side, 50.0)
        self.assertEqual(BacktestSpecConfig().config_version, "2.5A-1.0")

    def test_momentum_baseline_matches_frozen_walk_forward_backtest(self):
        now_ms = 1765000000000 + 100 * 3_600_000
        series_1h = [
            {"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "candles": self._make_candles(3_600_000, 90)},
            {"alpha_id": "A2", "symbol": "T2", "chain_family": "Solana", "candles": self._make_candles(3_600_000, 90)},
        ]
        res = run_interval_sensitivity(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms)
        wf = run_walk_forward_backtest(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms)
        mom_all = res["momentum_filter_and_outlier_sensitivity"][0]
        self.assertEqual(mom_all["momentum_definition"], "frozen_baseline_24bar_close_return")
        self.assertEqual(mom_all["oos_count"], wf.oos_metrics["count"])
        self.assertEqual(mom_all["net_mean_return_pct"], wf.oos_metrics["net_mean_return_pct"])
        self.assertEqual(mom_all["non_overlapping_net_cum_return_pct"], wf.oos_metrics["non_overlapping_net_cum_return_pct"])

        oos_obs = _extract_oos_observations(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms, spec_cfg=BacktestSpecConfig())
        self.assertEqual(len(oos_obs), wf.oos_metrics["count"])
        self.assertTrue(all(o.momentum_score is not None for o in oos_obs))

    def test_outlier_dependence_handles_empty_and_extreme_winner(self):
        empty = compute_outlier_dependence([])
        self.assertEqual(empty["top1_share_of_positive_pnl_pct"], "NOT_EVALUABLE")

        skewed = compute_outlier_dependence([100.0, 1.0, 1.0, -2.0, -1.0, -1.0, 0.5, -0.5, 0.2, -0.3])
        self.assertGreater(skewed["top1_share_of_positive_pnl_pct"], 90.0)
        self.assertLess(skewed["top5pct_trimmed_net_mean_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
