import unittest

from radar.ingestion import (
    INTERVAL_MS,
    _is_kline_quality_ok,
    apply_dexscreener_pool_to_snapshot,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    is_flag_true,
    validate_goplus_structure,
    validate_klines,
)
from radar.models import FieldProvenance, KlineFetchMeta
from radar.quality import assess_data_quality, is_kline_meta_and_data_valid
from radar.scoring import ScoringConfig, score_token


def _make_candles(interval_ms: int, count: int, base_open_ts: int, base_price: float = 1.0, vol: float = 1000.0):
    rows = []
    for i in range(count):
        ts = base_open_ts - (count - 1 - i) * interval_ms
        p = base_price * (1.0 + 0.01 * i)
        rows.append([str(ts), str(p * 0.99), str(p * 1.02), str(p * 0.98), str(p), str(vol), str(ts + interval_ms - 1), str(vol * p)])
    return rows


def _base_raw_token(chain_id: str = "8453", contract: str = "0x07b3d902783c3c12b077508c3b5c00113d1291d0"):
    return {
        "alphaId": "ALPHA_1214",
        "symbol": "XDP",
        "chainId": chain_id,
        "contractAddress": contract,
        "price": "0.015",
        "volume24h": "2500000",
        "liquidity": "720000",
        "holders": "8500",
        "marketCap": "12000000",
    }


class TestStep21And22FreezeGate(unittest.TestCase):
    def test_5m_complete_closed_no_gaps_passes(self):
        last_open = 1_765_000_200_000
        now_ms = last_open + 300_000 + 5_000
        candles = _make_candles(300_000, 6, last_open)
        q = validate_klines(candles, 300_000, now_ms=now_ms, min_candles=6)
        self.assertTrue(_is_kline_quality_ok(q))

    def test_unclosed_latest_candle_rejected(self):
        last_open = 1_765_008_000_000
        now_ms = last_open + 1_800_000
        candles = _make_candles(3_600_000, 6, last_open)
        q = validate_klines(candles, 3_600_000, now_ms=now_ms, min_candles=6)
        self.assertFalse(q["closed_candles_only"])
        self.assertFalse(_is_kline_quality_ok(q))

    def test_close_time_off_by_1ms_rejected(self):
        last_open = 1_765_000_200_000
        now_ms = last_open + 300_000 + 5_000
        candles = _make_candles(300_000, 6, last_open)
        candles[-1][6] = str(int(candles[-1][6]) - 1)
        q = validate_klines(candles, 300_000, now_ms=now_ms, min_candles=6)
        self.assertFalse(q["close_time_ok"])
        self.assertFalse(_is_kline_quality_ok(q))

    def test_duplicate_and_backward_timestamps_rejected(self):
        last_open = 1_765_000_200_000
        now_ms = last_open + 300_000 + 5_000
        dup = _make_candles(300_000, 6, last_open)
        dup[3][0] = dup[2][0]
        q_dup = validate_klines(dup, 300_000, now_ms=now_ms, min_candles=6)
        self.assertFalse(q_dup["monotonic_ok"])
        self.assertIsNone(q_dup["gap_rate"])

        back = _make_candles(300_000, 6, last_open)
        back[3][0] = str(int(back[2][0]) - 300_000)
        q_back = validate_klines(back, 300_000, now_ms=now_ms, min_candles=6)
        self.assertFalse(q_back["monotonic_ok"])
        self.assertIsNone(q_back["gap_rate"])

    def test_single_missing_candle_recorded_and_rejected_by_gate(self):
        t0 = 1_765_000_200_000
        iv = 300_000
        offsets = [0, 1, 2, 4, 5, 6]
        candles = [[str(t0 + k * iv), "1", "1.1", "0.9", "1", "10", str(t0 + k * iv + iv - 1), "10"] for k in offsets]
        now_ms = t0 + 7 * iv + 5_000
        q = validate_klines(candles, iv, now_ms=now_ms, min_candles=6)
        self.assertEqual(q["missing_candles"], 1)
        self.assertAlmostEqual(q["gap_rate"], 1 / 7, places=6)
        self.assertFalse(_is_kline_quality_ok(q))

    def test_metadata_count_mismatch_and_non_numeric_gap_rate_rejected(self):
        last_open = 1_765_004_400_000
        now_ms = last_open + 3_600_000 + 10_000
        candles = _make_candles(3_600_000, 6, last_open)
        q = validate_klines(candles, 3_600_000, now_ms=now_ms, min_candles=6)

        meta_mismatch = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 100, 6, q)
        self.assertFalse(is_kline_meta_and_data_valid(meta_mismatch, candles))

        q_bad_gr = {**q, "gap_rate": "not_a_number"}
        meta_bad_gr = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q_bad_gr)
        self.assertFalse(is_kline_meta_and_data_valid(meta_bad_gr, candles))

        q_neg_gr = {**q, "gap_rate": -0.1}
        meta_neg_gr = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q_neg_gr)
        self.assertFalse(is_kline_meta_and_data_valid(meta_neg_gr, candles))

    def test_usdt_fallback_rules_and_first_request_meta(self):
        last_open = 1_765_004_400_000
        now_ms = last_open + 3_600_000 + 10_000
        candles = _make_candles(3_600_000, 6, last_open)

        def fake_1121(url, headers, params=None):
            if params["symbol"].endswith("USDT"):
                return 200, {"code": "-1121", "message": "Invalid symbol.", "data": None}
            return 200, {"code": "000000", "data": candles}

        rows, meta = fetch_alpha_klines_with_fallback("ALPHA_100USDT", "1h", http_get=fake_1121, now_ms=now_ms)
        self.assertEqual(len(rows), 6)
        self.assertEqual(meta.final_quote, "USDC")
        self.assertEqual(meta.first_api_code, "-1121")

        _, m429 = fetch_alpha_klines_with_fallback("ALPHA_100", "1h", http_get=lambda u, h, p: (429, None), now_ms=now_ms)
        self.assertFalse(m429.fallback_triggered)
        _, m500 = fetch_alpha_klines_with_fallback("ALPHA_100", "1h", http_get=lambda u, h, p: (500, None), now_ms=now_ms)
        self.assertFalse(m500.fallback_triggered)

    def test_ds_strict_chain_id_and_solana_case_sensitive_address(self):
        snap_bsc = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")

        # Empty dict, missing chainId, non-string chainId, wrong chainId -> all INVALID_POOL
        for bad_pool in (
            {},
            {"pairAddress": "0x1", "baseToken": {"address": snap_bsc.contract_address}},
            {"chainId": 56, "pairAddress": "0x1", "baseToken": {"address": snap_bsc.contract_address}},
            {"chainId": "ethereum", "pairAddress": "0x1", "baseToken": {"address": snap_bsc.contract_address}},
        ):
            apply_dexscreener_pool_to_snapshot(snap_bsc, bad_pool, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
            self.assertEqual(snap_bsc.ds_status, "INVALID_POOL", f"should reject {bad_pool}")

        # Solana Base58 case-sensitive address match
        sol_addr = "DKu9kykSfbN5LBfFXtNNDPaX35o4Fv6vJ9FKk7pZpump"
        snap_sol = build_base_snapshot(_base_raw_token("CT_501", contract=sol_addr), "2026-12-08 04:00:00 UTC")
        apply_dexscreener_pool_to_snapshot(snap_sol, {
            "chainId": "solana",
            "pairAddress": "SolPool1",
            "baseToken": {"address": sol_addr.lower()},  # wrong case for Base58!
            "liquidity": {"usd": 500000.0},
        }, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
        self.assertEqual(snap_sol.ds_status, "INVALID_POOL")

        apply_dexscreener_pool_to_snapshot(snap_sol, {
            "chainId": "solana",
            "pairAddress": "SolPool1",
            "baseToken": {"address": sol_addr},  # exact case -> OK
            "liquidity": {"usd": 500000.0},
        }, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
        self.assertEqual(snap_sol.ds_status, "OK")

    def test_ds_m5_negative_missing_na_vs_true_missing_zero_activity_and_quote_token(self):
        snap = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")

        # Negative volume.m5 -> MISSING_NA
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xquotepool",
            "baseToken": {"address": "0xother"},
            "quoteToken": {"address": snap.contract_address},
            "liquidity": {"usd": 6538.0},
            "volume": {"m5": -10.0},
            "txns": {"m5": {"buys": 0, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
        self.assertEqual(snap.ds_status, "OK")
        self.assertEqual(snap.ds_volume_m5.status, "MISSING_NA")
        self.assertIsNone(snap.ds_volume_m5.value)

        # NaN volume.m5 -> MISSING_NA
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xquotepool",
            "baseToken": {"address": "0xother"},
            "quoteToken": {"address": snap.contract_address},
            "liquidity": {"usd": 6538.0},
            "volume": {"m5": "NaN"},
            "txns": {"m5": {"buys": 0, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
        self.assertEqual(snap.ds_volume_m5.status, "MISSING_NA")

        # Truly omitted volume.m5 + txns.m5=(0,0) -> ZERO_ACTIVITY
        apply_dexscreener_pool_to_snapshot(snap, {
            "chainId": "bsc",
            "pairAddress": "0xquotepool",
            "baseToken": {"address": "0xother"},
            "quoteToken": {"address": snap.contract_address},
            "liquidity": {"usd": 6538.0},
            "volume": {"h1": 100.0},
            "txns": {"m5": {"buys": 0, "sells": 0}},
        }, batch_ok=True, fetched_at="2026-12-08 04:00:00 UTC")
        self.assertEqual(snap.ds_volume_m5.status, "ZERO_ACTIVITY")
        self.assertEqual(snap.ds_volume_m5.value, 0.0)

    def test_quote_volume_complete_all_4_intervals_true_vs_partial_false(self):
        base_now = 1_765_008_000_000
        snap = build_base_snapshot(_base_raw_token("8453"), "2026-12-08 04:00:00 UTC")

        # Only 1h present -> False
        c_1h = _make_candles(INTERVAL_MS["1h"], 6, base_now - INTERVAL_MS["1h"])
        q_1h = validate_klines(c_1h, INTERVAL_MS["1h"], now_ms=base_now, min_candles=6)
        snap.klines["1h"] = c_1h
        snap.kline_meta["1h"] = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q_1h)
        self.assertFalse(assess_data_quality(snap).quote_volume_complete)

        # All 4 intervals passing with complete quote volume -> True
        for iv in ("5m", "15m", "4h"):
            iv_ms = INTERVAL_MS[iv]
            last_open = ((base_now // iv_ms) - 1) * iv_ms
            cs = _make_candles(iv_ms, 6, last_open)
            qr = validate_klines(cs, iv_ms, now_ms=base_now, min_candles=6)
            snap.klines[iv] = cs
            snap.kline_meta[iv] = KlineFetchMeta(iv, "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, qr)
        self.assertTrue(assess_data_quality(snap).quote_volume_complete)

    def test_goplus_incomplete_both_combinations_and_unsupported_chain(self):
        snap_bad = build_base_snapshot(_base_raw_token("99999"), "2026-12-08 04:00:00 UTC")
        # Even if raw_token wouldn't build 99999, mutate chain_id on valid snapshot:
        snap = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")
        snap.chain_id = "99999"
        snap.goplus_status = "OK"
        snap.goplus_raw = {"is_honeypot": "0"}
        q_unsup = assess_data_quality(snap)
        self.assertFalse(q_unsup.goplus_fields_complete)
        self.assertIn("goplus.unsupported_chain", q_unsup.required_missing_fields)

        # INCOMPLETE with complete fields -> 4 pts + anomaly
        snap2 = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")
        snap2.goplus_status = "INCOMPLETE"
        snap2.goplus_raw = {"is_honeypot": "0", "holder_count": "1200"}
        q_inc_full = assess_data_quality(snap2)
        self.assertFalse(q_inc_full.goplus_fields_complete)
        self.assertIn("goplus_status_incomplete_despite_complete_fields", q_inc_full.anomalies)

        # INCOMPLETE with missing fields -> 4 pts + missing field recorded
        snap3 = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")
        snap3.goplus_status = "INCOMPLETE"
        snap3.goplus_raw = {"holder_count": "1200"}
        q_inc_miss = assess_data_quality(snap3)
        self.assertFalse(q_inc_miss.goplus_fields_complete)
        self.assertIn("goplus.is_honeypot", q_inc_miss.required_missing_fields)

        # OK + invalid structure -> 0 GoPlus pts (equal to MISSING_NA)
        snap_ok_bad = build_base_snapshot(_base_raw_token("56"), "2026-12-08 04:00:00 UTC")
        q_missing = assess_data_quality(snap_ok_bad)
        snap_ok_bad.goplus_status = "OK"
        snap_ok_bad.goplus_raw = {"is_honeypot": "invalid"}
        q_ok_bad = assess_data_quality(snap_ok_bad)
        self.assertEqual(q_ok_bad.data_confidence, q_missing.data_confidence)
        self.assertIn("goplus_ok_status_with_invalid_structure", q_ok_bad.anomalies)

    def test_surge_continuity_recent_zero_label_and_weight_60_boundary(self):
        last_open = 1_765_004_400_000
        now_ms = last_open + 3_600_000 + 10_000

        def make_snap_with_1h_vols(prior_each: str, recent_each: str):
            candles = _make_candles(3_600_000, 6, last_open)
            for i in range(3):
                candles[i][7] = prior_each
            for i in range(3, 6):
                candles[i][7] = recent_each
            q_res = validate_klines(candles, 3_600_000, now_ms=now_ms, min_candles=6)
            snap = build_base_snapshot(_base_raw_token("8453"), "2026-12-08 04:00:00 UTC")
            snap.klines["1h"] = candles
            snap.kline_meta["1h"] = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q_res)
            return snap

        m_4999 = score_token(make_snap_with_1h_vols("0", str(4999.0 / 3.0)), ScoringConfig()).dimensions["volume_price_momentum"]
        m_5000 = score_token(make_snap_with_1h_vols("0", str(5000.0 / 3.0)), ScoringConfig()).dimensions["volume_price_momentum"]
        self.assertAlmostEqual(m_5000.raw_score - m_4999.raw_score, 0.0, delta=0.1)

        m_recent_zero = score_token(make_snap_with_1h_vols("1000", "0"), ScoringConfig()).dimensions["volume_price_momentum"]
        self.assertEqual(m_recent_zero.formula_inputs["accel_mode"], "zero_volume")

        # Weight boundary: 20 (liq) + 25 (mom) + 15 (holders) = 60.0 -> OK
        snap_60 = make_snap_with_1h_vols("1000", "2000")
        snap_60.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", "2026-12-08 04:00:00 UTC")
        res_60 = score_token(snap_60, ScoringConfig())
        self.assertEqual(res_60.active_weight_sum, 60.0)
        self.assertEqual(res_60.score_status, "OK")
        self.assertIsNotNone(res_60.opportunity_score)

        # Below 60: 20 (liq) + 15 (holders) + 15 (smartMoney) = 50.0 -> INSUFFICIENT_SCORE_COVERAGE
        snap_50 = build_base_snapshot(_base_raw_token("8453"), "2026-12-08 04:00:00 UTC")
        snap_50.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", "2026-12-08 04:00:00 UTC")
        snap_50.web3_smart_money_holders = FieldProvenance(10, "binance_web3.smartMoneyHolders", "OK", "2026-12-08 04:00:00 UTC")
        res_50 = score_token(snap_50, ScoringConfig())
        self.assertEqual(res_50.active_weight_sum, 50.0)
        self.assertEqual(res_50.score_status, "INSUFFICIENT_SCORE_COVERAGE")
        self.assertIsNone(res_50.opportunity_score)

        with self.assertRaises(ValueError):
            ScoringConfig(w_liquidity_expansion=10.0)  # sum != 100
        with self.assertRaises(ValueError):
            ScoringConfig(minimum_active_weight=105.0)

    def test_fractional_holders_and_nan_flag_rejected(self):
        snap = build_base_snapshot(_base_raw_token("8453"), "2026-12-08 04:00:00 UTC")
        snap.web3_holders = FieldProvenance(100.5, "binance_web3.holders", "OK", "2026-12-08 04:00:00 UTC")
        res = score_token(snap, ScoringConfig())
        self.assertFalse(res.dimensions["holder_structure"].included)
        self.assertFalse(is_flag_true(float("nan")))



    def test_live_trailing_unclosed_candle_trimmed_and_solana_scalar_non_transferable(self):
        last_open = 1_765_008_000_000
        now_ms = last_open + 600_000  # 7th candle is currently forming (close_time > now_ms)
        candles = _make_candles(3_600_000, 7, last_open)

        def fake_get(url, headers, params=None):
            return 200, {"code": "000000", "data": candles}

        rows, meta = fetch_alpha_klines_with_fallback("ALPHA_1", "1h", http_get=fake_get, now_ms=now_ms)
        self.assertEqual(len(rows), 6)
        self.assertTrue(meta.quality_passed)
        self.assertTrue(meta.quality_detail["trimmed_unclosed_tail"])
        self.assertTrue(meta.quality_detail["closed_candles_only"])

        ok_sol, miss_sol = validate_goplus_structure("CT_501", {
            "holder_count": "1200",
            "mintable": {"status": "0"},
            "freezable": {"status": "0"},
            "closable": {"status": "0"},
            "non_transferable": "0",
        })
        self.assertTrue(ok_sol)
        self.assertEqual(miss_sol, [])


if __name__ == "__main__":
    unittest.main()
