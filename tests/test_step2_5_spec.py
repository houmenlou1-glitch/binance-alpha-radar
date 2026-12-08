from __future__ import annotations

import unittest

import run_step2_5_data_audit as data_audit
from radar.backtest_spec import (
    BacktestSpecConfig,
    HistoricalObservationSpec,
    slice_klines_no_lookahead,
    validate_no_lookahead,
)
from radar.ingestion import INTERVAL_MS


class TestStep25Spec(unittest.TestCase):
    def test_no_lookahead_rejects_future_features_and_point_in_time_sources(self) -> None:
        obs = HistoricalObservationSpec(
            alpha_id="A1",
            symbol="TOK",
            chain_family="Solana",
            decision_ts_ms=1_700_000_000_000,
            feature_cutoff_ms=1_700_000_000_000,
            available_sources={"alpha_klines_1h": "TRUE_HISTORICAL_SERIES"},
            outcome_start_ms=1_700_000_000_000,
            outcome_end_ms=1_700_086_400_000,
            forward_return_net_pct=12.5,
            max_drawdown_pct=-8.0,
        )
        ok, v = validate_no_lookahead(obs, source_timestamps_ms={"alpha_klines_1h": 1_699_999_999_999})
        self.assertTrue(ok)
        self.assertEqual(v, [])

        ok2, v2 = validate_no_lookahead(
            obs,
            source_timestamps_ms={"alpha_klines_1h": 1_699_999_999_999, "goplus_security": 1_699_999_999_999},
        )
        self.assertFalse(ok2)
        self.assertIn("point_in_time_source_prohibited_in_history:goplus_security", v2)

        bad_obs = HistoricalObservationSpec(
            alpha_id="A1",
            symbol="TOK",
            chain_family="BSC",
            decision_ts_ms=1_700_000_000_000,
            feature_cutoff_ms=1_700_000_001_000,
            available_sources={},
            outcome_start_ms=1_699_999_000_000,
            outcome_end_ms=1_700_086_400_000,
        )
        ok3, v3 = validate_no_lookahead(bad_obs, source_timestamps_ms={})
        self.assertFalse(ok3)
        self.assertIn("lookahead_feature_cutoff_after_decision", v3)
        self.assertIn("lookahead_outcome_starts_before_decision", v3)

    def test_slice_klines_no_lookahead_excludes_unclosed_future_candles(self) -> None:
        candles = [
            [1000, "1", "1", "1", "1", "10", 1999, "10"],
            [2000, "1", "1", "1", "1", "10", 2999, "10"],
            [3000, "1", "1", "1", "1", "10", 3999, "10"],
        ]
        sliced = slice_klines_no_lookahead(candles, decision_ts_ms=2999)
        self.assertEqual(len(sliced), 2)
        self.assertEqual(sliced[-1][6], 2999)

    def test_audit_intervals_are_supported_by_frozen_ingestion(self) -> None:
        for interval in data_audit.AUDIT_INTERVALS:
            self.assertIn(interval, INTERVAL_MS)
        candles = [
            [0, "1", "1", "1", "1", "10", 3_599_999, "10"],
            [3_600_000, "1", "1", "1", "1", "10", 7_199_999, "10"],
        ]
        depth = data_audit.summarize_kline_depth(candles, now_ms=7_200_000)
        self.assertEqual(depth["closed_count"], 2)
        self.assertEqual(depth["span_hours"], 2.0)

    def test_invalid_backtest_spec_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BacktestSpecConfig(train_ratio=0.95)
        with self.assertRaises(ValueError):
            BacktestSpecConfig(min_tradable_liquidity_usd=0.0)


if __name__ == "__main__":
    unittest.main()
