import math
import unittest
from datetime import datetime, timezone

from radar.ingestion import (
    apply_dexscreener_pool_to_snapshot,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    validate_klines,
)
from radar.models import FieldProvenance, KlineFetchMeta
from radar.quality import assess_data_quality
from radar.risk_wash import WashTradingConfig, assess_wash_trading


def _make_candles(interval_ms: int, count: int, base_open_ts: int, qvols=None, closes=None):
    rows = []
    for i in range(count):
        ts = base_open_ts - (count - 1 - i) * interval_ms
        c = closes[i] if closes else 1.0 + 0.02 * i
        qv = qvols[i] if qvols else 1000.0
        rows.append([str(ts), str(c * 0.99), str(c * 1.02), str(c * 0.98), str(c), "1000", str(ts + interval_ms - 1), str(qv)])
    return rows


def _base_raw(chain_id: str = "56", vol24: str = "100000", liq: str = "500000"):
    return {
        "alphaId": "ALPHA_487",
        "symbol": "POWER",
        "chainId": chain_id,
        "contractAddress": "0x9dc44ae5be187eca9e2a67e33f27a4c91cea1223",
        "price": "0.14",
        "volume24h": vol24,
        "liquidity": liq,
        "holders": "12000",
        "marketCap": "5000000",
    }


def _attach_healthy_1h(snap, qvols=None, closes=None, kline_now_ms=None):
    snap_dt = datetime.strptime(snap.fetched_at_utc, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
    now_ms = kline_now_ms if kline_now_ms is not None else int(snap_dt.timestamp() * 1000)
    interval_ms = 3_600_000
    last_open = ((now_ms // interval_ms) - 1) * interval_ms
    candles = _make_candles(interval_ms, 6, last_open, qvols=qvols, closes=closes)
    q = validate_klines(candles, interval_ms, now_ms=now_ms, min_candles=6)
    if not q.get("fresh") or not q.get("closed_candles_only"):
        raise AssertionError(f"Test fixture 1h klines failed freshness/closed check: {q}")
    snap.klines["1h"] = candles
    snap.kline_meta["1h"] = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q)


class TestStep23AWashTrading(unittest.TestCase):
    def test_partial_low_risk_with_missing_evidence_returns_unknown(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        res = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res.overall_level, "UNKNOWN")
        self.assertIn("kline_1h_churning", res.missing_evidence)

    def test_all_three_verified_healthy_returns_low_risk(self):
        snap = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 12, "sells": 12}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap)
        self.assertTrue(snap.kline_meta["1h"].quality_passed)
        self.assertTrue(snap.kline_meta["1h"].quality_detail["fresh"])

        res = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res.overall_level, "LOW_RISK")
        self.assertEqual(res.check_coverage_pct, 100.0)
        self.assertEqual(res.missing_evidence, [])

    def test_explicit_zero_m5_volume_ok_vs_zero_activity_distinct(self):
        # 1. Explicit volume.m5=0.0 with txns=(0,0) -> status="OK" -> m5 LOW_RISK, overall LOW_RISK
        snap_ok = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap_ok, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap_ok.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 0.0},
            "txns": {"m5": {"buys": 0, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap_ok)
        self.assertEqual(snap_ok.ds_volume_m5.status, "OK")
        res_ok = assess_wash_trading(snap_ok, WashTradingConfig())
        m5_ok = [s for s in res_ok.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_ok.level, "LOW_RISK")
        self.assertEqual(res_ok.overall_level, "LOW_RISK")

        # 2. Omitted volume.m5 with txns=(0,0) -> status="ZERO_ACTIVITY" -> m5 UNKNOWN, overall UNKNOWN
        snap_za = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap_za, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap_za.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {},
            "txns": {"m5": {"buys": 0, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap_za)
        self.assertEqual(snap_za.ds_volume_m5.status, "ZERO_ACTIVITY")
        res_za = assess_wash_trading(snap_za, WashTradingConfig())
        m5_za = [s for s in res_za.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_za.level, "UNKNOWN")
        self.assertEqual(res_za.overall_level, "UNKNOWN")

    def test_fetch_klines_rejects_invalid_now_ms_before_http_request(self):
        http_calls = []

        def spy_http_get(url, headers, params=None):
            http_calls.append((url, params))
            return 200, {"code": "000000", "data": []}

        for bad_now in (True, False, 0, -1000, "1765004400000", 1765004400000.5):
            with self.assertRaises(ValueError):
                fetch_alpha_klines_with_fallback("ALPHA_487", "1h", http_get=spy_http_get, now_ms=bad_now)
        self.assertEqual(len(http_calls), 0)

    def test_multiple_trailing_unclosed_candles_rejected_by_gate(self):
        snap = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")

        interval_ms = 3_600_000
        # 12:00:00 UTC -> set now_ms to 10:30:00 UTC so candles at 10:00 and 11:00 are BOTH unclosed
        snap_dt = datetime.strptime("2026-12-08 12:00:00 UTC", "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
        now_ms = int(snap_dt.timestamp() * 1000) - 5_400_000  # 10:30:00 UTC
        last_open = (int(snap_dt.timestamp() * 1000) // interval_ms - 1) * interval_ms  # 11:00:00 UTC
        candles_with_2_unclosed = _make_candles(interval_ms, 6, last_open)

        def mock_http_get(url, headers, params=None):
            return 200, {"code": "000000", "data": candles_with_2_unclosed}

        closed_candles, meta = fetch_alpha_klines_with_fallback("ALPHA_487", "1h", http_get=mock_http_get, now_ms=now_ms)
        self.assertEqual(len(closed_candles), 5)
        self.assertFalse(meta.quality_passed)
        self.assertFalse(meta.quality_detail["closed_candles_only"])

        snap.klines["1h"] = closed_candles
        snap.kline_meta["1h"] = meta
        res = assess_wash_trading(snap, WashTradingConfig())
        k_sig = [s for s in res.signals if s.check_name == "kline_1h_churning"][0]
        self.assertEqual(k_sig.level, "UNKNOWN")
        self.assertEqual(res.overall_level, "UNKNOWN")

    def test_extreme_liquidity_ratio_overflow_does_not_leak_inf_or_nan(self):
        snap = build_base_snapshot(_base_raw(vol24="500000", liq="1e-10"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 1e308},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap)

        self.assertIsNone(snap.ds_vs_alpha_liq_ratio)
        dq = assess_data_quality(snap)
        self.assertTrue(math.isfinite(dq.data_confidence))
        res = assess_wash_trading(snap, WashTradingConfig())
        self.assertIn(res.overall_level, ("LOW_RISK", "MEDIUM_RISK", "HIGH_RISK", "UNKNOWN"))

    def test_ds_status_ok_with_partial_missing_fields_consistent_quality_and_wash(self):
        snap = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {},  # missing volume.m5 while txns.m5=(10, 10) -> MISSING_NA
            "txns": {"m5": {"buys": 10, "sells": 10}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap)

        self.assertEqual(snap.ds_status, "OK")
        self.assertEqual(snap.ds_volume_m5.status, "MISSING_NA")
        dq = assess_data_quality(snap)
        self.assertEqual(dq.ds_activity_5m_status, "MISSING_NA")
        self.assertIn("dexscreener.volume_m5", dq.missing_fields)

        res = assess_wash_trading(snap, WashTradingConfig())
        m5_sig = [s for s in res.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_sig.level, "UNKNOWN")
        self.assertEqual(res.overall_level, "UNKNOWN")

    def test_1h_kline_snapshot_time_alignment_bounds(self):
        def _make_snap_with_kline_time(kline_ts_str: str):
            s = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
            apply_dexscreener_pool_to_snapshot(s, {
                "chainId": "bsc",
                "pairAddress": "0xpool",
                "baseToken": {"address": s.contract_address},
                "liquidity": {"usd": 500000.0},
                "volume": {"m5": 100.0},
                "txns": {"m5": {"buys": 5, "sells": 5}},
            }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
            k_ms = int(datetime.strptime(kline_ts_str, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp() * 1000)
            _attach_healthy_1h(s, kline_now_ms=k_ms)
            return s

        # 1. Kline closed at 09:59:59.999 (~2h behind 12:00:00 snapshot, within 3h) -> LOW_RISK
        res_within_3h = assess_wash_trading(_make_snap_with_kline_time("2026-12-08 10:00:00 UTC"), WashTradingConfig())
        self.assertEqual(res_within_3h.overall_level, "LOW_RISK")

        # 2. Kline closed at 07:59:59.999 (~4h behind 12:00:00 snapshot, > 3h) -> UNKNOWN
        res_stale = assess_wash_trading(_make_snap_with_kline_time("2026-12-08 08:00:00 UTC"), WashTradingConfig())
        k_stale = [s for s in res_stale.signals if s.check_name == "kline_1h_churning"][0]
        self.assertEqual(k_stale.level, "UNKNOWN")
        self.assertEqual(k_stale.reason, "stale_1h_kline_vs_snapshot")
        self.assertEqual(res_stale.overall_level, "UNKNOWN")

        # 3. Kline closed > 60s ahead of snapshot (e.g. close at 12:59:59.999 vs 12:00:00) -> UNKNOWN
        res_future = assess_wash_trading(_make_snap_with_kline_time("2026-12-08 13:00:00 UTC"), WashTradingConfig())
        k_future = [s for s in res_future.signals if s.check_name == "kline_1h_churning"][0]
        self.assertEqual(k_future.level, "UNKNOWN")
        self.assertEqual(k_future.reason, "future_1h_kline_close_time")
        self.assertEqual(res_future.overall_level, "UNKNOWN")

    def test_ds_asymmetric_timestamps_skew_and_stale_bounds(self):
        def _make_ds_snap(ds_ts: str):
            s = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
            apply_dexscreener_pool_to_snapshot(s, {
                "chainId": "bsc",
                "pairAddress": "0xpool",
                "baseToken": {"address": s.contract_address},
                "liquidity": {"usd": 500000.0},
                "volume": {"m5": 100.0},
                "txns": {"m5": {"buys": 5, "sells": 5}},
            }, batch_ok=True, fetched_at=ds_ts)
            _attach_healthy_1h(s)
            return s

        # +30s ahead -> allowed (LOW_RISK)
        res_plus_30 = assess_wash_trading(_make_ds_snap("2026-12-08 12:00:30 UTC"), WashTradingConfig())
        self.assertEqual(res_plus_30.overall_level, "LOW_RISK")

        # +61s ahead -> UNKNOWN (future_ds_timestamp)
        res_plus_61 = assess_wash_trading(_make_ds_snap("2026-12-08 12:01:01 UTC"), WashTradingConfig())
        m5_61 = [s for s in res_plus_61.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_61.level, "UNKNOWN")
        self.assertEqual(m5_61.reason, "future_ds_timestamp")
        self.assertEqual(res_plus_61.overall_level, "UNKNOWN")

        # +20min ahead -> UNKNOWN (future_ds_timestamp)
        res_plus_20m = assess_wash_trading(_make_ds_snap("2026-12-08 12:20:00 UTC"), WashTradingConfig())
        m5_20m = [s for s in res_plus_20m.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_20m.level, "UNKNOWN")
        self.assertEqual(m5_20m.reason, "future_ds_timestamp")
        self.assertEqual(res_plus_20m.overall_level, "UNKNOWN")

        # >900s stale (20min behind) -> UNKNOWN (stale_ds_timestamp)
        res_stale = assess_wash_trading(_make_ds_snap("2026-12-08 11:40:00 UTC"), WashTradingConfig())
        m5_stale = [s for s in res_stale.signals if s.check_name == "ds_m5_imbalance"][0]
        self.assertEqual(m5_stale.level, "UNKNOWN")
        self.assertEqual(m5_stale.reason, "stale_ds_timestamp")
        self.assertEqual(res_stale.overall_level, "UNKNOWN")

        # Missing ds_fetched_at_utc -> UNKNOWN
        snap_missing = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        snap_missing.ds_status = "OK"
        snap_missing.ds_txns_m5_buys = 5
        snap_missing.ds_txns_m5_sells = 5
        snap_missing.ds_fetched_at_utc = None
        snap_missing.ds_volume_m5 = FieldProvenance(100.0, "dexscreener.volume.m5", "OK", "2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap_missing)
        self.assertEqual(assess_wash_trading(snap_missing, WashTradingConfig()).overall_level, "UNKNOWN")

        # Mismatched ds_volume_m5 timestamp vs ds_fetched_at_utc -> UNKNOWN
        snap_mismatch = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        snap_mismatch.ds_status = "OK"
        snap_mismatch.ds_txns_m5_buys = 5
        snap_mismatch.ds_txns_m5_sells = 5
        snap_mismatch.ds_fetched_at_utc = "2026-12-08 12:00:00 UTC"
        snap_mismatch.ds_volume_m5 = FieldProvenance(100.0, "dexscreener.volume.m5", "OK", "2026-12-08 11:58:00 UTC")
        _attach_healthy_1h(snap_mismatch)
        self.assertEqual(assess_wash_trading(snap_mismatch, WashTradingConfig()).overall_level, "UNKNOWN")

    def test_ds_volume_m5_strict_validation_and_inf_nan_return_unknown(self):
        def _m5_sig(snap):
            res = assess_wash_trading(snap, WashTradingConfig())
            return [s for s in res.signals if s.check_name == "ds_m5_imbalance"][0]

        def _base_ds_snap():
            s = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
            s.ds_status = "OK"
            s.ds_txns_m5_buys = 5
            s.ds_txns_m5_sells = 5
            s.ds_fetched_at_utc = "2026-12-08 12:00:00 UTC"
            _attach_healthy_1h(s)
            return s

        # 1. ds_volume_m5=None -> m5 UNKNOWN
        s1 = _base_ds_snap()
        s1.ds_volume_m5 = None
        self.assertEqual(_m5_sig(s1).level, "UNKNOWN")

        # 2. ds_volume_m5.status != OK (ZERO_ACTIVITY remains conservative UNKNOWN) -> m5 UNKNOWN
        s2 = _base_ds_snap()
        s2.ds_txns_m5_buys = 0
        s2.ds_txns_m5_sells = 0
        s2.ds_volume_m5 = FieldProvenance(0.0, "dexscreener.volume.m5", "ZERO_ACTIVITY", "2026-12-08 12:00:00 UTC")
        self.assertEqual(_m5_sig(s2).level, "UNKNOWN")

        # 3. negative m5 volume -> m5 UNKNOWN
        s3 = _base_ds_snap()
        s3.ds_volume_m5 = FieldProvenance(-10.0, "dexscreener.volume.m5", "OK", "2026-12-08 12:00:00 UTC")
        self.assertEqual(_m5_sig(s3).level, "UNKNOWN")

        # 4. float("inf") m5 volume -> m5 UNKNOWN
        s4 = _base_ds_snap()
        s4.ds_volume_m5 = FieldProvenance(float("inf"), "dexscreener.volume.m5", "OK", "2026-12-08 12:00:00 UTC")
        self.assertEqual(_m5_sig(s4).level, "UNKNOWN")

        # 5. float("nan") m5 volume -> m5 UNKNOWN
        s5 = _base_ds_snap()
        s5.ds_volume_m5 = FieldProvenance(float("nan"), "dexscreener.volume.m5", "OK", "2026-12-08 12:00:00 UTC")
        self.assertEqual(_m5_sig(s5).level, "UNKNOWN")

    def test_huge_integer_and_long_digit_str_txns_do_not_crash(self):
        for huge_buys, huge_sells in ((10**400, 10**399), ("9" * 400, "1" * 400)):
            snap = build_base_snapshot(_base_raw(vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
            snap.ds_status = "OK"
            snap.ds_txns_m5_buys = huge_buys
            snap.ds_txns_m5_sells = huge_sells
            snap.ds_fetched_at_utc = "2026-12-08 12:00:00 UTC"
            snap.ds_volume_m5 = FieldProvenance(100.0, "dexscreener.volume.m5", "OK", "2026-12-08 12:00:00 UTC")
            _attach_healthy_1h(snap)

            res = assess_wash_trading(snap, WashTradingConfig())
            m5_sig = [s for s in res.signals if s.check_name == "ds_m5_imbalance"][0]
            self.assertEqual(m5_sig.level, "UNKNOWN")
            self.assertEqual(m5_sig.reason, "non_finite_tx_imbalance")
            self.assertEqual(res.overall_level, "UNKNOWN")

    def test_zero_baseline_kline_volumes_and_isolated_ignition_semantics(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")

        # All 6 candles zero vol -> UNKNOWN
        _attach_healthy_1h(snap, qvols=[0, 0, 0, 0, 0, 0])
        res_all_zero = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res_all_zero.overall_level, "UNKNOWN")

        # Prior 5 candles zero, last candle non-zero with flat price, other checks healthy LOW_RISK:
        # overall_level remains LOW_RISK while signal keeps MEDIUM_RISK + LOW confidence + risk_flag
        _attach_healthy_1h(snap, qvols=[0, 0, 0, 0, 0, 5000], closes=[1.0, 1.0, 1.0, 1.0, 1.0, 1.005])
        res_ignition = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res_ignition.overall_level, "LOW_RISK")
        self.assertIn("LOW_CONFIDENCE_IGNITION", res_ignition.risk_flags)
        self.assertEqual(res_ignition.low_confidence_signals, ["kline_1h_churning:LOW_CONFIDENCE_IGNITION"])
        k_sig = [s for s in res_ignition.signals if s.check_name == "kline_1h_churning"][0]
        self.assertEqual(k_sig.level, "MEDIUM_RISK")
        self.assertEqual(k_sig.confidence, "LOW")
        self.assertEqual(k_sig.signal_tag, "LOW_CONFIDENCE_IGNITION")

        # Prior 5 candles zero, last candle non-zero, price rose sharply (10%) -> UNKNOWN, NO flat ignition signal
        _attach_healthy_1h(snap, qvols=[0, 0, 0, 0, 0, 5000], closes=[1.0, 1.0, 1.0, 1.0, 1.0, 1.10])
        res_rally = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res_rally.overall_level, "UNKNOWN")
        self.assertNotIn("LOW_CONFIDENCE_IGNITION", res_rally.risk_flags)
        self.assertEqual(res_rally.low_confidence_signals, [])

        # Low-confidence ignition + another UNKNOWN check -> overall_level MUST be UNKNOWN (never mask missing evidence)
        snap_mixed = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        snap_mixed.ds_status = "OK"
        snap_mixed.ds_txns_m5_buys = 5
        snap_mixed.ds_txns_m5_sells = 5
        snap_mixed.ds_fetched_at_utc = "2026-12-08 12:00:00 UTC"
        snap_mixed.ds_volume_m5 = None  # forces ds_m5_imbalance to UNKNOWN
        _attach_healthy_1h(snap_mixed, qvols=[0, 0, 0, 0, 0, 5000], closes=[1.0, 1.0, 1.0, 1.0, 1.0, 1.005])
        res_mixed = assess_wash_trading(snap_mixed, WashTradingConfig())
        self.assertEqual(res_mixed.overall_level, "UNKNOWN")
        self.assertIn("LOW_CONFIDENCE_IGNITION", res_mixed.risk_flags)
        self.assertIn("ds_m5_imbalance", res_mixed.missing_evidence)

    def test_non_finite_inputs_and_overflow_guards_return_unknown(self):
        # 1. Effective liquidity = inf -> turnover UNKNOWN (must NOT yield 0.0 LOW_RISK)
        snap_inf_liq = build_base_snapshot(_base_raw(vol24="100000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap_inf_liq, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap_inf_liq.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        snap_inf_liq.effective_liquidity = FieldProvenance(float("inf"), "binance_alpha.liquidity", "OK", "2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap_inf_liq)
        res_inf_liq = assess_wash_trading(snap_inf_liq, WashTradingConfig())
        t_sig_liq = [s for s in res_inf_liq.signals if s.check_name == "turnover_24h"][0]
        self.assertEqual(t_sig_liq.level, "UNKNOWN")
        self.assertEqual(res_inf_liq.overall_level, "UNKNOWN")

        # 2. Volume24h = inf -> turnover UNKNOWN
        snap_inf_vol = build_base_snapshot(_base_raw(vol24="100000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap_inf_vol, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap_inf_vol.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        snap_inf_vol.volume24h = FieldProvenance(float("inf"), "binance_alpha.volume24h", "OK", "2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap_inf_vol)
        res_inf_vol = assess_wash_trading(snap_inf_vol, WashTradingConfig())
        t_sig_vol = [s for s in res_inf_vol.signals if s.check_name == "turnover_24h"][0]
        self.assertEqual(t_sig_vol.level, "UNKNOWN")
        self.assertEqual(res_inf_vol.overall_level, "UNKNOWN")

        # 3. Turnover overflow: 1e308 / 1e-10 -> inf -> UNKNOWN
        snap1 = build_base_snapshot(_base_raw(vol24="1e308", liq="1e-10"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap1, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap1.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap1)
        res1 = assess_wash_trading(snap1, WashTradingConfig())
        t_sig = [s for s in res1.signals if s.check_name == "turnover_24h"][0]
        self.assertEqual(t_sig.level, "UNKNOWN")
        self.assertEqual(t_sig.reason, "non_finite_turnover_overflow")
        self.assertEqual(res1.overall_level, "UNKNOWN")

        # 4. Kline spike_ratio overflow: 1e308 / 1e-10 -> inf -> UNKNOWN
        snap2 = build_base_snapshot(_base_raw(vol24="100000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap2, {
            "chainId": "bsc",
            "pairAddress": "0xpool",
            "baseToken": {"address": snap2.contract_address},
            "liquidity": {"usd": 500000.0},
            "volume": {"m5": 100.0},
            "txns": {"m5": {"buys": 5, "sells": 5}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap2, qvols=[1e-10, 1e-10, 1e-10, 1e-10, 1e-10, 1e308], closes=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        res2 = assess_wash_trading(snap2, WashTradingConfig())
        k_sig = [s for s in res2.signals if s.check_name == "kline_1h_churning"][0]
        self.assertEqual(k_sig.level, "UNKNOWN")
        self.assertEqual(k_sig.reason, "non_finite_spike_ratio_overflow")
        self.assertEqual(res2.overall_level, "UNKNOWN")

    def test_extreme_turnover_and_flat_churning_spike_high_risk(self):
        snap = build_base_snapshot(_base_raw(vol24="12000000", liq="500000"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_1h(snap, qvols=[1000, 1000, 1000, 1000, 1000, 10000], closes=[1.0, 1.01, 1.02, 1.03, 1.04, 1.042])
        res = assess_wash_trading(snap, WashTradingConfig())
        self.assertEqual(res.overall_level, "HIGH_RISK")
        self.assertIn("WASH_EXTREME_TURNOVER_24H", res.risk_flags)
        self.assertIn("WASH_CHURNING_SPIKE_FLAT_PRICE", res.risk_flags)

    def test_m5_extreme_imbalance_flagged_and_bsc_small_pool_protected(self):
        snap = build_base_snapshot(_base_raw(chain_id="56", vol24="500000", liq="500000"), "2026-12-08 12:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xsmallpool",
            "baseToken": {"address": snap.contract_address},
            "liquidity": {"usd": 6538.0},
            "volume": {"m5": 5000.0},
            "txns": {"m5": {"buys": 40, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 12:00:00 UTC")

        res = assess_wash_trading(snap, WashTradingConfig())
        self.assertTrue(snap.bsc_small_pool_anomalous)
        turnover_sig = [s for s in res.signals if s.check_name == "turnover_24h"][0]
        self.assertEqual(turnover_sig.level, "LOW_RISK")
        self.assertEqual(res.overall_level, "HIGH_RISK")
        self.assertIn("WASH_M5_EXTREME_IMBALANCE", res.risk_flags)

    def test_invalid_wash_config_rejected(self):
        with self.assertRaises(ValueError):
            WashTradingConfig(high_turnover_24h=True)
        with self.assertRaises(ValueError):
            WashTradingConfig(config_version="")
        with self.assertRaises(ValueError):
            WashTradingConfig(config_version=" 2.3A-1.0 ")
        with self.assertRaises(ValueError):
            WashTradingConfig(config_status="  ")
        with self.assertRaises(ValueError):
            WashTradingConfig(config_status="UNVERIFIED_CUSTOM")
        with self.assertRaises(ValueError):
            WashTradingConfig(high_turnover_24h=5.0, medium_turnover_24h=8.0)
        with self.assertRaises(ValueError):
            WashTradingConfig(high_imbalance_ratio=0.80, medium_imbalance_ratio=0.85)
        with self.assertRaises(ValueError):
            WashTradingConfig(min_txns_m5_for_imbalance=0)
        with self.assertRaises(ValueError):
            WashTradingConfig(spike_vol_ratio_threshold=float("nan"))
        with self.assertRaises(ValueError):
            WashTradingConfig(flat_price_max_abs_ret_pct=-1.0)


if __name__ == "__main__":
    unittest.main()
