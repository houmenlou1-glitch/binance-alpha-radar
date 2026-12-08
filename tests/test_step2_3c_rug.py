import unittest
from datetime import datetime, timezone

from radar.ingestion import apply_dexscreener_pool_to_snapshot, build_base_snapshot, validate_klines
from radar.models import FieldProvenance, KlineFetchMeta
from radar.risk_rug import RugPullConfig, assess_rug_pull, assess_unified_risk


def _make_candles(interval_ms: int, count: int, base_open_ts: int):
    rows = []
    for i in range(count):
        ts = base_open_ts - (count - 1 - i) * interval_ms
        c = 1.0 + 0.02 * i
        rows.append([str(ts), str(c * 0.99), str(c * 1.02), str(c * 0.98), str(c), "1000", str(ts + interval_ms - 1), "1000.0"])
    return rows


def _healthy_snapshot(chain_id: str = "56", ts: str = "2026-12-08 12:00:00 UTC"):
    snap = build_base_snapshot({
        "alphaId": "ALPHA_487",
        "symbol": "POWER",
        "chainId": chain_id,
        "contractAddress": "0x9dc44ae5be187eca9e2a67e33f27a4c91cea1223" if chain_id != "CT_501" else "So11111111111111111111111111111111111111112",
        "price": "0.14",
        "volume24h": "500000",
        "liquidity": "500000",
        "holders": "5000",
        "marketCap": "5000000",
    }, ts)
    apply_dexscreener_pool_to_snapshot(snap, {
        "chainId": "solana" if chain_id == "CT_501" else "bsc",
        "pairAddress": "0xpool",
        "baseToken": {"address": snap.contract_address},
        "liquidity": {"usd": 500000.0},
        "volume": {"m5": 100.0},
        "txns": {"m5": {"buys": 12, "sells": 12}},
    }, batch_ok=True, fetched_at=ts)
    snap_dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc)
    now_ms = int(snap_dt.timestamp() * 1000)
    last_open = ((now_ms // 3_600_000) - 1) * 3_600_000
    candles = _make_candles(3_600_000, 6, last_open)
    q = validate_klines(candles, 3_600_000, now_ms=now_ms, min_candles=6)
    snap.klines["1h"] = candles
    snap.kline_meta["1h"] = KlineFetchMeta("1h", "USDT", False, None, "USDT", 0, True, 200, "000000", 200, "000000", 6, 6, q)

    snap.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", ts)
    snap.web3_dev_holding_pct = FieldProvenance(1.0, "binance_web3.devHoldingPercent", "OK", ts)
    snap.web3_audit_status = "OK"
    snap.web3_audit_has_result = True
    snap.web3_audit_risk_level = 1

    snap.goplus_status = "OK"
    snap.goplus_fetched_at_utc = ts
    if chain_id == "CT_501":
        snap.goplus_raw = {
            "holder_count": "5000",
            "mintable": {"status": "0"},
            "freezable": {"status": "0"},
            "closable": {"status": "0"},
            "non_transferable": "0",
            "holders": [{"account": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "percent": "0.05", "is_locked": 0}],
        }
    else:
        snap.goplus_raw = {
            "is_honeypot": "0",
            "holder_count": "5000",
            "is_open_source": "1",
            "is_mintable": "0",
            "hidden_owner": "0",
            "owner_change_balance": "0",
            "can_take_back_ownership": "0",
            "selfdestruct": "0",
            "cannot_sell_all": "0",
            "cannot_buy": "0",
            "transfer_pausable": "0",
            "is_blacklisted": "0",
            "buy_tax": "0.01",
            "sell_tax": "0.01",
            "lp_holders": [{"percent": "0.80", "is_locked": 1}],
            "holders": [{"address": "0x" + "1" * 40, "percent": "0.05", "is_locked": 0, "is_contract": 0}],
        }
    return snap


class TestStep23CRugPullAndUnifiedAggregator(unittest.TestCase):
    def test_healthy_evm_and_solana_return_low_risk_no_hard_reject(self):
        for cid in ("56", "CT_501"):
            snap = _healthy_snapshot(chain_id=cid)
            res = assess_rug_pull(snap, RugPullConfig())
            self.assertEqual(res.overall_level, "LOW_RISK")
            self.assertFalse(res.hard_reject)
            self.assertEqual(res.check_coverage_pct, 100.0)

            uni = assess_unified_risk(snap)
            self.assertEqual(uni.overall_level, "LOW_RISK")
            self.assertFalse(uni.hard_reject)
            self.assertEqual(uni.overall_check_coverage_pct, 100.0)

    def test_evm_honeypot_and_extreme_tax_trigger_high_risk_and_hard_reject(self):
        snap = _healthy_snapshot("56")
        snap.goplus_raw["is_honeypot"] = "1"
        res = assess_rug_pull(snap, RugPullConfig())
        self.assertEqual(res.overall_level, "HIGH_RISK")
        self.assertTrue(res.hard_reject)
        self.assertIn("RUG_HONEYPOT", res.risk_flags)

        snap2 = _healthy_snapshot("56")
        snap2.goplus_raw["sell_tax"] = "0.30"  # 30% >= 25%
        res2 = assess_rug_pull(snap2, RugPullConfig())
        self.assertEqual(res2.overall_level, "HIGH_RISK")
        self.assertTrue(res2.hard_reject)
        self.assertIn("RUG_EXTREME_TAX", res2.risk_flags)

    def test_solana_freezable_authority_triggers_high_risk_and_hard_reject(self):
        snap = _healthy_snapshot("CT_501")
        snap.goplus_raw["freezable"] = {"status": "1"}
        res = assess_rug_pull(snap, RugPullConfig())
        self.assertEqual(res.overall_level, "HIGH_RISK")
        self.assertTrue(res.hard_reject)
        self.assertIn("RUG_SOL_CRITICAL_AUTHORITY", res.risk_flags)

    def test_missing_or_stale_goplus_returns_unknown_and_never_hard_rejects(self):
        snap = _healthy_snapshot("56")
        snap.goplus_fetched_at_utc = None
        res = assess_rug_pull(snap, RugPullConfig())
        self.assertEqual(res.overall_level, "UNKNOWN")
        self.assertFalse(res.hard_reject)
        self.assertIn("contract_permission_risk", res.missing_evidence)
        self.assertIn("trading_restriction_risk", res.missing_evidence)

    def test_unified_aggregator_unknown_does_not_mask_confirmed_high_risk(self):
        snap = _healthy_snapshot("56")
        snap.web3_dev_holding_pct = None  # causes concentration UNKNOWN if creator_percent missing
        snap.goplus_raw["is_honeypot"] = "1"  # rug HIGH_RISK + hard_reject
        uni = assess_unified_risk(snap)
        self.assertEqual(uni.overall_level, "HIGH_RISK")
        self.assertTrue(uni.hard_reject)
        self.assertEqual(uni.concentration.overall_level, "UNKNOWN")
        self.assertEqual(uni.rug.overall_level, "HIGH_RISK")

    def test_invalid_rug_config_rejected(self):
        with self.assertRaises(ValueError):
            RugPullConfig(config_status="INVALID")
        with self.assertRaises(ValueError):
            RugPullConfig(high_tax_pct=5.0, medium_tax_pct=10.0)
        with self.assertRaises(ValueError):
            RugPullConfig(high_audit_risk_level=True)
        with self.assertRaises(ValueError):
            RugPullConfig(min_liquidity_usd_high_risk=float("nan"))


if __name__ == "__main__":
    unittest.main()
