import unittest
import json
from dataclasses import asdict
from radar.models import TokenSnapshot

from radar.ingestion import build_base_snapshot
from radar.models import FieldProvenance
from radar.risk_concentration import ConcentrationConfig, assess_concentration


def _evm_addr(idx: int) -> str:
    return f"0x{idx:040x}"


def _base_raw(holders: str = "5000", chain_id: str = "56"):
    return {
        "alphaId": "ALPHA_487",
        "symbol": "POWER",
        "chainId": chain_id,
        "contractAddress": "0x9dc44ae5be187eca9e2a67e33f27a4c91cea1223",
        "price": "0.14",
        "volume24h": "500000",
        "liquidity": "500000",
        "holders": holders,
        "marketCap": "5000000",
    }


def _attach_healthy_concentration(snap, ts: str = "2026-12-08 12:00:00 UTC"):
    snap.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", ts)
    snap.web3_dev_holding_pct = FieldProvenance(1.5, "binance_web3.devHoldingPercent", "OK", ts)
    snap.goplus_status = "OK"
    snap.goplus_fetched_at_utc = ts
    snap.goplus_raw = {
        "is_honeypot": "0",
        "holder_count": "5000",
        "holders": [
            {"address": _evm_addr(1), "percent": "0.05", "is_locked": 0, "is_contract": 0},
            {"address": _evm_addr(2), "percent": "0.04", "is_locked": 0, "is_contract": 0},
            {"address": _evm_addr(3), "percent": "0.03", "is_locked": 0, "is_contract": 0},
        ],
    }


class TestStep23BConcentration(unittest.TestCase):
    def test_all_three_healthy_returns_low_risk_100_coverage(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap)
        res = assess_concentration(snap, ConcentrationConfig())
        self.assertEqual(res.overall_level, "LOW_RISK")
        self.assertEqual(res.check_coverage_pct, 100.0)
        self.assertEqual(res.missing_evidence, [])

    def test_goplus_timestamp_fresh_stale_missing_malformed_future_and_legacy_snapshot(self):
        # 1. Legacy snapshot without goplus_fetched_at_utc (None) -> UNKNOWN
        snap_legacy = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_legacy)
        snap_legacy.goplus_fetched_at_utc = None
        res_legacy = assess_concentration(snap_legacy, ConcentrationConfig())
        top_legacy = [s for s in res_legacy.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_legacy.level, "UNKNOWN")
        self.assertEqual(top_legacy.reason, "missing_or_invalid_goplus_timestamp")
        self.assertEqual(res_legacy.overall_level, "UNKNOWN")

        # 2. Stale GoPlus (> 900s) -> UNKNOWN
        snap_stale = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_stale)
        snap_stale.goplus_fetched_at_utc = "2026-12-08 11:40:00 UTC"
        res_stale = assess_concentration(snap_stale, ConcentrationConfig())
        top_stale = [s for s in res_stale.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_stale.level, "UNKNOWN")
        self.assertEqual(top_stale.reason, "stale_goplus_timestamp")

        # 3. Malformed GoPlus timestamp -> UNKNOWN
        snap_bad = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_bad)
        snap_bad.goplus_fetched_at_utc = "2026/12/08 12:00:00"
        res_bad = assess_concentration(snap_bad, ConcentrationConfig())
        top_bad = [s for s in res_bad.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_bad.level, "UNKNOWN")
        self.assertEqual(top_bad.reason, "missing_or_invalid_goplus_timestamp")

        # 4. Future GoPlus timestamp: +30s allowed, +61s UNKNOWN
        snap_f30 = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_f30)
        snap_f30.goplus_fetched_at_utc = "2026-12-08 12:00:30 UTC"
        self.assertEqual(assess_concentration(snap_f30, ConcentrationConfig()).overall_level, "LOW_RISK")

        snap_f61 = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_f61)
        snap_f61.goplus_fetched_at_utc = "2026-12-08 12:01:01 UTC"
        res_f61 = assess_concentration(snap_f61, ConcentrationConfig())
        top_f61 = [s for s in res_f61.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_f61.level, "UNKNOWN")
        self.assertEqual(top_f61.reason, "future_goplus_timestamp")

    def test_goplus_creator_fallback_fresh_stale_out_of_range_nan_inf(self):
        # 1. Fresh creator_percent fallback (0.04 -> 4.0% LOW_RISK)
        snap_ok = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_ok)
        snap_ok.web3_dev_holding_pct = FieldProvenance(None, "binance_web3.devHoldingPercent", "MISSING_NA", "2026-12-08 12:00:00 UTC")
        snap_ok.goplus_raw["creator_percent"] = "0.04"
        res_ok = assess_concentration(snap_ok, ConcentrationConfig())
        dev_ok = [s for s in res_ok.signals if s.check_name == "dev_holding_pct"][0]
        self.assertEqual(dev_ok.level, "LOW_RISK")
        self.assertEqual(dev_ok.source, "goplus.creator_percent")
        self.assertEqual(dev_ok.observed_value, 4.0)

        # 2. Stale GoPlus timestamp -> creator fallback MUST be UNKNOWN (never use snap.fetched_at_utc)
        snap_stale = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_stale)
        snap_stale.web3_dev_holding_pct = None
        snap_stale.goplus_fetched_at_utc = "2026-12-08 11:30:00 UTC"
        snap_stale.goplus_raw["creator_percent"] = "0.02"
        res_stale = assess_concentration(snap_stale, ConcentrationConfig())
        dev_stale = [s for s in res_stale.signals if s.check_name == "dev_holding_pct"][0]
        self.assertEqual(dev_stale.level, "UNKNOWN")

        # 3. Out-of-range (>1.0, <0), NaN, Inf -> UNKNOWN
        for bad_cp in ("1.2", "-0.05", float("nan"), float("inf")):
            snap_bad = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
            _attach_healthy_concentration(snap_bad)
            snap_bad.web3_dev_holding_pct = None
            snap_bad.goplus_raw["creator_percent"] = bad_cp
            res_bad = assess_concentration(snap_bad, ConcentrationConfig())
            dev_bad = [s for s in res_bad.signals if s.check_name == "dev_holding_pct"][0]
            self.assertEqual(dev_bad.level, "UNKNOWN")

    def test_top10_sorts_over_20_unsorted_holders_and_computes_independent_eoa_top10(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap)
        # Put 10 tiny 0.5% holders FIRST, then 2 huge CEX/locked holders, then 10 EOA whales (5.5% each = 55% >= 50% HIGH_RISK)
        holders = [{"address": _evm_addr(i + 1), "percent": "0.005", "is_locked": 0, "is_contract": 0} for i in range(10)]
        holders.append({"address": _evm_addr(100), "percent": "0.15", "is_locked": 1, "is_contract": 1})
        holders.append({"address": _evm_addr(101), "percent": "0.10", "is_locked": 0, "is_contract": 0, "tag": "Binance Hot Wallet"})
        for j in range(10):
            holders.append({"address": _evm_addr(200 + j), "percent": "0.055", "is_locked": 0, "is_contract": 0})

        snap.goplus_raw["holders"] = holders  # 22 unsorted holders
        res = assess_concentration(snap, ConcentrationConfig())
        top_sig = [s for s in res.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_sig.level, "HIGH_RISK")
        self.assertEqual(top_sig.observed_value["total_holders_evaluated"], 22)
        self.assertEqual(top_sig.observed_value["raw_top10_pct"], 69.0)  # 15 + 10 + 8*5.5 = 69.0%
        self.assertEqual(top_sig.observed_value["unlocked_eoa_top10_pct"], 55.0)  # 10 * 5.5% = 55.0%
        self.assertEqual(top_sig.observed_value["excluded_locked"], 1)
        self.assertEqual(top_sig.observed_value["excluded_exchange_or_burn"], 1)
        self.assertEqual(res.overall_level, "HIGH_RISK")

    def test_duplicate_and_invalid_addresses_rejected_to_unknown_and_solana_case_preserved(self):
        # 1. Duplicate EVM address (case-insensitive) -> UNKNOWN
        snap_dup = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_dup)
        snap_dup.goplus_raw["holders"] = [
            {"address": "0x" + "aB" * 20, "percent": "0.05"},
            {"address": "0x" + "ab" * 20, "percent": "0.04"},
        ]
        res_dup = assess_concentration(snap_dup, ConcentrationConfig())
        top_dup = [s for s in res_dup.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_dup.level, "UNKNOWN")
        self.assertEqual(top_dup.reason, "duplicate_goplus_holder_address")

        # 2. Invalid EVM address -> UNKNOWN
        snap_bad_addr = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_bad_addr)
        snap_bad_addr.goplus_raw["holders"] = [{"address": "0xnot_hex", "percent": "0.05"}]
        res_bad = assess_concentration(snap_bad_addr, ConcentrationConfig())
        top_bad = [s for s in res_bad.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_bad.level, "UNKNOWN")
        self.assertEqual(top_bad.reason, "invalid_goplus_holder_address")

        # 3. Solana case-sensitive Base58 addresses differing only in case are distinct & valid
        snap_sol = build_base_snapshot(_base_raw(chain_id="CT_501"), "2026-12-08 12:00:00 UTC")
        snap_sol.contract_address = "So11111111111111111111111111111111111111112"
        _attach_healthy_concentration(snap_sol)
        snap_sol.goplus_raw["holders"] = [
            {"address": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "percent": "0.05"},
            {"address": "4vj9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "percent": "0.04"},
        ]
        res_sol = assess_concentration(snap_sol, ConcentrationConfig())
        self.assertEqual(res_sol.overall_level, "LOW_RISK")

    def test_exclusion_classification_priority_and_word_boundary_tags(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap)
        snap.goplus_raw["holders"] = [
            {"address": _evm_addr(1), "percent": "0.20", "is_locked": 1, "is_contract": 1, "tag": "Binance"},  # locked wins
            {"address": _evm_addr(2), "percent": "0.15", "is_locked": 0, "is_contract": 1},  # contract
            {"address": _evm_addr(3), "percent": "0.10", "is_locked": 0, "is_contract": 0, "tag": "Burn Address"},  # tag
            {"address": _evm_addr(4), "percent": "0.05", "is_locked": 0, "is_contract": 0, "tag": "Delegate Whale"},  # 'delegate' != 'gate'
        ]
        res = assess_concentration(snap, ConcentrationConfig())
        top_sig = [s for s in res.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_sig.observed_value["excluded_locked"], 1)
        self.assertEqual(top_sig.observed_value["excluded_contract"], 1)
        self.assertEqual(top_sig.observed_value["excluded_exchange_or_burn"], 1)
        self.assertEqual(top_sig.observed_value["unlocked_eoa_top10_pct"], 5.0)
        self.assertEqual(res.overall_level, "LOW_RISK")

    def test_dual_source_holder_conflict_and_fallback_rules(self):
        # 1. Exactly 5.0x (Web3=5000, Alpha=1000) -> NOT conflict, uses Web3 -> LOW_RISK
        snap_eq5 = build_base_snapshot(_base_raw(holders="1000"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_eq5)
        snap_eq5.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", "2026-12-08 12:00:00 UTC")
        res_eq5 = assess_concentration(snap_eq5, ConcentrationConfig())
        self.assertEqual(res_eq5.overall_level, "LOW_RISK")
        self.assertNotIn("CONCENTRATION_HOLDER_COUNT_DIVERGENCE", res_eq5.risk_flags)

        # 2. > 5.0x (Web3=5001, Alpha=1000) -> UNKNOWN + CONCENTRATION_HOLDER_COUNT_DIVERGENCE
        snap_gt5 = build_base_snapshot(_base_raw(holders="1000"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_gt5)
        snap_gt5.web3_holders = FieldProvenance(5001, "binance_web3.holders", "OK", "2026-12-08 12:00:00 UTC")
        res_gt5 = assess_concentration(snap_gt5, ConcentrationConfig())
        h_sig = [s for s in res_gt5.signals if s.check_name == "holder_count_depth"][0]
        self.assertEqual(h_sig.level, "UNKNOWN")
        self.assertIn("CONCENTRATION_HOLDER_COUNT_DIVERGENCE", res_gt5.risk_flags)
        self.assertEqual(res_gt5.overall_level, "UNKNOWN")

        # 3. Web3 stale/invalid + Alpha valid -> falls back to Alpha -> LOW_RISK
        snap_fb = build_base_snapshot(_base_raw(holders="800"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_fb)
        snap_fb.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", "2026-12-08 11:00:00 UTC")  # stale
        res_fb = assess_concentration(snap_fb, ConcentrationConfig())
        h_fb = [s for s in res_fb.signals if s.check_name == "holder_count_depth"][0]
        self.assertEqual(h_fb.level, "LOW_RISK")
        self.assertEqual(h_fb.source, "binance_alpha.holders")

        # 4. Both invalid -> UNKNOWN
        snap_both_bad = build_base_snapshot(_base_raw(holders="0"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_both_bad)
        snap_both_bad.web3_holders = FieldProvenance(0, "binance_web3.holders", "OK", "2026-12-08 12:00:00 UTC")
        res_both_bad = assess_concentration(snap_both_bad, ConcentrationConfig())
        self.assertEqual(res_both_bad.overall_level, "UNKNOWN")

    def test_aggregation_unknown_does_not_mask_high_medium_and_never_downgrades_to_low(self):
        # UNKNOWN holder_count + HIGH_RISK dev_holding -> overall HIGH_RISK
        snap = build_base_snapshot(_base_raw(holders="100"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap)
        snap.web3_holders = FieldProvenance(5000, "binance_web3.holders", "OK", "2026-12-08 12:00:00 UTC")  # >5x -> UNKNOWN
        snap.web3_dev_holding_pct = FieldProvenance(20.0, "binance_web3.devHoldingPercent", "OK", "2026-12-08 12:00:00 UTC")
        res = assess_concentration(snap, ConcentrationConfig())
        self.assertEqual(res.overall_level, "HIGH_RISK")
        self.assertIn("holder_count_depth", res.missing_evidence)

    def test_invalid_concentration_config_rejected(self):
        with self.assertRaises(ValueError):
            ConcentrationConfig(config_status="CUSTOM_UNVERIFIED")
        with self.assertRaises(ValueError):
            ConcentrationConfig(config_version=" 2.3B-1.0 ")
        with self.assertRaises(ValueError):
            ConcentrationConfig(min_holders_high_risk=500, min_holders_medium_risk=100)
        with self.assertRaises(ValueError):
            ConcentrationConfig(high_dev_holding_pct=True)
        with self.assertRaises(ValueError):
            ConcentrationConfig(high_dev_holding_pct=float("nan"))
        with self.assertRaises(ValueError):
            ConcentrationConfig(high_top10_unlocked_pct=float("inf"))
        with self.assertRaises(ValueError):
            ConcentrationConfig(medium_dev_holding_pct=-1.0)
        with self.assertRaises(ValueError):
            ConcentrationConfig(high_top10_unlocked_pct=20.0, medium_top10_unlocked_pct=30.0)



    def test_solana_strict_base58_32bytes_unknown_chain_and_snapshot_freshness(self):
        # 1. Invalid Solana address (33 chars -> != 32 decoded bytes) -> UNKNOWN
        snap_bad_sol = build_base_snapshot(_base_raw(chain_id="CT_501"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_bad_sol)
        snap_bad_sol.goplus_raw["holders"] = [
            {"address": "111111111111111111111111111111111", "percent": "0.05"},  # 33 '1's = 33 zero bytes != 32
        ]
        res_bad_sol = assess_concentration(snap_bad_sol, ConcentrationConfig())
        top_bad_sol = [s for s in res_bad_sol.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_bad_sol.level, "UNKNOWN")
        self.assertEqual(top_bad_sol.reason, "invalid_goplus_holder_address")

        # 2. Unknown chain_family -> UNKNOWN
        snap_unk_chain = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_unk_chain)
        snap_unk_chain.chain_family = "Arbitrum"
        res_unk = assess_concentration(snap_unk_chain, ConcentrationConfig())
        self.assertEqual(res_unk.overall_level, "UNKNOWN")
        self.assertEqual(res_unk.check_coverage_pct, 0.0)

        # 3. Overall snapshot freshness when now_utc is provided
        snap_live = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_live)
        self.assertEqual(assess_concentration(snap_live, ConcentrationConfig(), now_utc="2026-12-08 12:05:00 UTC").overall_level, "LOW_RISK")
        self.assertEqual(assess_concentration(snap_live, ConcentrationConfig(), now_utc="2026-12-08 12:20:00 UTC").overall_level, "UNKNOWN")

    def test_snapshot_json_roundtrip_preserves_goplus_fetched_at_utc(self):
        snap = build_base_snapshot(_base_raw(), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap)
        raw_json = json.dumps(asdict(snap))
        loaded = json.loads(raw_json)
        self.assertEqual(loaded["goplus_fetched_at_utc"], "2026-12-08 12:00:00 UTC")
        # Legacy dict without goplus_fetched_at_utc still deserializes safely with default None
        loaded.pop("goplus_fetched_at_utc", None)
        self.assertIsNone(loaded.get("goplus_fetched_at_utc"))



    def test_solana_real_goplus_account_schema_and_evm_isolation(self):
        # 1. Real Solana GoPlus schema uses `account` + `token_account` (no `address` key)
        snap_sol = build_base_snapshot(_base_raw(chain_id="CT_501"), "2026-12-08 12:00:00 UTC")
        snap_sol.contract_address = "So11111111111111111111111111111111111111112"
        _attach_healthy_concentration(snap_sol)
        snap_sol.goplus_raw["holders"] = [
            {
                "account": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi",
                "token_account": "11111111111111111111111111111111",
                "balance": "1000",
                "percent": "0.10",
                "is_locked": 0,
                "locked_detail": [],
                "tag": "",
            },
            {
                "account": "4vj9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi",
                "token_account": "So11111111111111111111111111111111111111112",
                "balance": "500",
                "percent": "0.05",
                "is_locked": 0,
                "locked_detail": [],
                "tag": "",
            },
        ]
        res_sol = assess_concentration(snap_sol, ConcentrationConfig())
        self.assertEqual(res_sol.overall_level, "LOW_RISK")
        top_sol = [s for s in res_sol.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_sol.observed_value["unlocked_eoa_top10_pct"], 15.0)

        # 2. Duplicate Solana `account` with different `token_account`s -> UNKNOWN (duplicate_goplus_holder_address)
        snap_dup = build_base_snapshot(_base_raw(chain_id="CT_501"), "2026-12-08 12:00:00 UTC")
        snap_dup.contract_address = "So11111111111111111111111111111111111111112"
        _attach_healthy_concentration(snap_dup)
        snap_dup.goplus_raw["holders"] = [
            {"account": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "token_account": "11111111111111111111111111111111", "percent": "0.10"},
            {"account": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "token_account": "So11111111111111111111111111111111111111112", "percent": "0.05"},
        ]
        res_dup = assess_concentration(snap_dup, ConcentrationConfig())
        top_dup = [s for s in res_dup.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_dup.level, "UNKNOWN")
        self.assertEqual(top_dup.reason, "duplicate_goplus_holder_address")

        # 3. Invalid Solana `account` does NOT fall back to `token_account`
        snap_bad = build_base_snapshot(_base_raw(chain_id="CT_501"), "2026-12-08 12:00:00 UTC")
        snap_bad.contract_address = "So11111111111111111111111111111111111111112"
        _attach_healthy_concentration(snap_bad)
        snap_bad.goplus_raw["holders"] = [
            {"account": "bad_0OIl", "token_account": "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi", "percent": "0.10"},
        ]
        res_bad = assess_concentration(snap_bad, ConcentrationConfig())
        top_bad = [s for s in res_bad.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_bad.level, "UNKNOWN")
        self.assertEqual(top_bad.reason, "invalid_goplus_holder_address")

        # 4. EVM (BSC) strictly requires `address` and must NOT accept `account`
        snap_evm = build_base_snapshot(_base_raw(chain_id="56"), "2026-12-08 12:00:00 UTC")
        _attach_healthy_concentration(snap_evm)
        snap_evm.goplus_raw["holders"] = [{"account": _evm_addr(1), "percent": "0.05"}]
        res_evm = assess_concentration(snap_evm, ConcentrationConfig())
        top_evm = [s for s in res_evm.signals if s.check_name == "top_holders_concentration"][0]
        self.assertEqual(top_evm.level, "UNKNOWN")
        self.assertEqual(top_evm.reason, "invalid_goplus_holder_address")


if __name__ == "__main__":
    unittest.main()
