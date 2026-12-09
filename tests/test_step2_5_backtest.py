from __future__ import annotations

import unittest

from radar.backtest import (
    POINT_IN_TIME_EXCLUDED_FIELDS,
    BacktestObservation,
    _compute_history_features,
    compute_roundtrip_net_return,
    run_walk_forward_backtest,
    summarize_returns,
    validate_and_clean_candles,
)
from radar.backtest_spec import BacktestSpecConfig, slice_klines_no_lookahead
from radar.risk_wash import WashTradingConfig


def _gen_candles(count: int, interval_ms: int = 3_600_000, start_ms: int = 1_700_000_000_000):
    rows = []
    for i in range(count):
        open_ms = start_ms + i * interval_ms
        close_ms = open_ms + interval_ms - 1
        p = 1.0 + 0.005 * i
        rows.append([str(open_ms), f"{p:.6f}", f"{p * 1.01:.6f}", f"{p * 0.99:.6f}", f"{p:.6f}", "1000", str(close_ms), "1000.0"])
    return rows


class TestStep25Backtest(unittest.TestCase):
    def test_future_candles_never_enter_features_and_unclosed_excluded(self) -> None:
        interval_ms = 3_600_000
        candles = _gen_candles(40, interval_ms=interval_ms)
        candles[35][7] = "999999999.0"
        decision_ts = int(candles[30][6])
        sliced = slice_klines_no_lookahead(candles, decision_ts)
        self.assertEqual(len(sliced), 31)
        _, _, spike, _ = _compute_history_features(sliced, WashTradingConfig())
        self.assertEqual(spike, 1.0)

        now_ms = int(candles[-1][0]) + 100
        ok, closed, _ = validate_and_clean_candles(candles, "1h", now_ms=now_ms)
        self.assertTrue(ok)
        self.assertEqual(len(closed), 39)

    def test_out_of_order_duplicate_gap_and_interval_mismatch_rejected(self) -> None:
        c = _gen_candles(10, interval_ms=3_600_000)
        dup = list(c)
        dup[5] = list(dup[4])
        ok, _, err = validate_and_clean_candles(dup, "1h", now_ms=9_999_999_999_999)
        self.assertFalse(ok)
        self.assertEqual(err, "duplicate_or_out_of_order_timestamp")

        gap = c[:4] + c[5:]
        ok2, _, err2 = validate_and_clean_candles(gap, "1h", now_ms=9_999_999_999_999)
        self.assertFalse(ok2)
        self.assertEqual(err2, "missing_candle_gap")

        c4h = _gen_candles(10, interval_ms=4 * 3_600_000)
        ok3, _, err3 = validate_and_clean_candles(c4h, "1h", now_ms=9_999_999_999_999)
        self.assertFalse(ok3)
        self.assertEqual(err3, "close_time_alignment_mismatch")

    def test_roundtrip_cost_math_no_double_counting(self) -> None:
        gross, net = compute_roundtrip_net_return(100.0, 100.0, fee_bps_per_side=30.0, slippage_bps_per_side=50.0)
        self.assertEqual(gross, 0.0)
        self.assertAlmostEqual(net, -1.5936, places=4)

    def test_overlapping_trades_do_not_produce_artificial_100pct_drawdown(self) -> None:
        # 72 hourly overlapping observations with -5% return each; naive compounding would yield ~97.5% DD,
        # whereas 24h non-overlapping equal-weight portfolio only has 3 steps (5% per step => ~9.75% DD).
        obs = []
        base_ms = 1_700_000_000_000
        for h in range(72):
            obs.append(BacktestObservation(
                alpha_id="A1",
                symbol="T1",
                chain_family="BSC",
                interval="1h",
                decision_ts_ms=base_ms + h * 3_600_000,
                decision_utc="2026-12-01 00:00:00 UTC",
                horizon_hours=24,
                entry_price=1.0,
                exit_price=0.95,
                momentum_score=50.0,
                continuity_score=50.0,
                wash_1h_spike_ratio=1.0,
                wash_1h_flagged=False,
                gross_return_pct=-5.0,
                net_return_pct=-5.0,
                split="OOS",
            ))
        summary = summarize_returns(obs)
        self.assertTrue(summary["overlapping_observations"])
        self.assertEqual(summary["non_overlapping_rebalance_steps"], 3)
        self.assertLess(summary["non_overlapping_net_max_drawdown_pct"], 15.0)
        self.assertEqual(summary["token_clustered_net_mean_pct"], -5.0)

        # Fewer than 2 non-overlapping steps => NOT_EVALUABLE
        single_step = summarize_returns(obs[:10])
        self.assertEqual(single_step["non_overlapping_rebalance_steps"], 1)
        self.assertEqual(single_step["non_overlapping_net_max_drawdown_pct"], "NOT_EVALUABLE")

    def test_chronological_split_reproducibility_insufficient_data_and_pit_exclusion(self) -> None:
        self.assertIn("goplus_security", POINT_IN_TIME_EXCLUDED_FIELDS)
        self.assertIn("dexscreener_pool", POINT_IN_TIME_EXCLUDED_FIELDS)

        short_series = [{"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "candles": _gen_candles(10)}]
        res_short = run_walk_forward_backtest(short_series, interval="1h", horizon_hours=24, now_ms=9_999_999_999_999)
        self.assertEqual(res_short.status, "INSUFFICIENT_DATA")
        self.assertEqual(res_short.excluded_tokens, 1)

        long_series = [
            {"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "candles": _gen_candles(150)},
            {"alpha_id": "A2", "symbol": "T2", "chain_family": "Solana", "candles": _gen_candles(150)},
        ]
        cfg = BacktestSpecConfig(min_train_samples=10, min_oos_samples=10)
        r1 = run_walk_forward_backtest(long_series, interval="1h", horizon_hours=24, now_ms=9_999_999_999_999, spec_cfg=cfg)
        r2 = run_walk_forward_backtest(long_series, interval="1h", horizon_hours=24, now_ms=9_999_999_999_999, spec_cfg=cfg)
        self.assertEqual(r1.status, "OK")
        self.assertEqual(r1, r2)
        self.assertEqual(r1.false_positive_rate, "NOT_EVALUABLE")
        self.assertEqual(r1.miss_rate, "NOT_EVALUABLE")
        self.assertIsNotNone(r1.train_window_utc)
        self.assertIsNotNone(r1.oos_window_utc)
        self.assertLessEqual(r1.train_window_utc[1], r1.oos_window_utc[0])


if __name__ == "__main__":
    unittest.main()
