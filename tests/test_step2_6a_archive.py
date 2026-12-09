#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar.models import FieldProvenance, KlineFetchMeta, TokenSnapshot
from radar.prospective_archive import (
    ARCHIVE_MODE_PROSPECTIVE,
    build_prospective_snapshot_payload,
    commit_archive_run,
    compute_payload_hash,
    load_latest_valid_snapshot,
    verify_archive_integrity,
)
from radar.risk_concentration import ConcentrationConfig
from radar.risk_rug import RugPullConfig
from radar.risk_wash import WashTradingConfig
from radar.scoring import ScoringConfig
from run_step2_6a_scan import extract_prospective_token_record


def _make_sample_snapshot(ts_utc: str = "2026-12-09 00:00:00 UTC") -> TokenSnapshot:
    snap = TokenSnapshot(
        alpha_id="ALPHA_101",
        symbol="TESTA",
        chain_id="56",
        chain_family="BSC",
        contract_address="0x1234567890abcdef1234567890abcdef12345678",
        fetched_at_utc=ts_utc,
        price=FieldProvenance(1.25, "binance_alpha", "OK", ts_utc),
        volume24h=FieldProvenance(1200000.0, "binance_alpha", "OK", ts_utc),
        alpha_liquidity=FieldProvenance(250000.0, "binance_alpha", "OK", ts_utc),
        alpha_holders=FieldProvenance(1200, "binance_alpha", "OK", ts_utc),
        market_cap=FieldProvenance(5000000.0, "binance_alpha", "OK", ts_utc),
    )
    snap.effective_liquidity = FieldProvenance(250000.0, "dexscreener", "OK", ts_utc)
    snap.ds_status = "OK"
    snap.ds_volume_m5 = FieldProvenance(12000.0, "dexscreener", "OK", ts_utc)
    snap.ds_buys_m5 = FieldProvenance(15, "dexscreener", "OK", ts_utc)
    snap.ds_sells_m5 = FieldProvenance(12, "dexscreener", "OK", ts_utc)
    snap.web3_holders = FieldProvenance(1200, "binance_web3.holders", "OK", ts_utc)
    snap.web3_smart_money_holders = FieldProvenance(10, "binance_web3.smartMoneyHolders", "OK", ts_utc)
    snap.web3_dev_holding_pct = FieldProvenance(1.5, "binance_web3.devHoldingPercent", "OK", ts_utc)
    snap.web3_audit_status = "OK"
    snap.web3_audit_has_result = True
    snap.web3_audit_risk_level = 0
    snap.goplus_status = "OK"
    snap.goplus_fetched_at_utc = ts_utc
    snap.goplus_raw = {
        "is_honeypot": "0",
        "buy_tax": "0.01",
        "sell_tax": "0.01",
        "is_mintable": "0",
        "can_take_back_ownership": "0",
        "owner_address": "0x0000000000000000000000000000000000000000",
        "holders": [
            {"address": "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "percent": "0.05", "is_locked": 0, "is_contract": 0},
            {"address": "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "percent": "0.04", "is_locked": 0, "is_contract": 0},
        ],
        "lp_holders": [
            {"address": "0xcccccccccccccccccccccccccccccccccccccccc", "percent": "0.85", "is_locked": 1}
        ],
    }
    base_ts = 1765200000000
    rows = []
    for i in range(30):
        ot = base_ts + i * 3_600_000
        rows.append({
            "open_time": ot,
            "close_time": ot + 3_599_999,
            "open": 1.0 + i * 0.01,
            "high": 1.02 + i * 0.01,
            "low": 0.99 + i * 0.01,
            "close": 1.01 + i * 0.01,
            "volume": 50000.0 + i * 100.0,
            "quote_volume": 50000.0 + i * 100.0,
        })
    snap.klines["1h"] = rows
    snap.kline_meta["1h"] = KlineFetchMeta(
        interval="1h",
        requested_quote="USDT",
        fallback_triggered=False,
        fallback_reason="",
        final_quote="USDT",
        fallback_attempts=0,
        quality_passed=True,
        http_status=200,
        api_code="000000",
        first_http_status=200,
        first_api_code="000000",
        candles_count=30,
        min_candles_required=24,
        quality_detail={"count": 30, "gap_count": 0, "gap_rate": 0.0},
    )
    return snap


class TestStep26AProspectiveArchive(unittest.TestCase):
    def test_prospective_payload_hash_and_secret_sanitization(self):
        payload = build_prospective_snapshot_payload(
            run_id="scan_test_001",
            observed_at_utc="2026-12-09 00:00:00 UTC",
            config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
            tokens=[{
                "alpha_id": "ALPHA_101",
                "symbol": "TESTA",
                "appToken": "SECRET_SHOULD_BE_STRIPPED",
                "wxpusher_uid": "UID_SHOULD_BE_STRIPPED",
                "data_completeness": {"is_complete": True},
            }],
            failed_tokens=[],
            scan_metadata={"api_key": "SHOULD_BE_STRIPPED", "sample_limit": 16},
        )
        self.assertEqual(payload["archive_mode"], ARCHIVE_MODE_PROSPECTIVE)
        self.assertEqual(payload["payload_hash"], compute_payload_hash(payload))
        serialized = json.dumps(payload)
        self.assertNotIn("SECRET_SHOULD_BE_STRIPPED", serialized)
        self.assertNotIn("UID_SHOULD_BE_STRIPPED", serialized)
        self.assertNotIn("appToken", serialized)
        self.assertNotIn("api_key", serialized)

    def test_failed_scan_never_overwrites_last_valid_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload1 = build_prospective_snapshot_payload(
                run_id="scan_001",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "ALPHA_1", "data_completeness": {"is_complete": True}}],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4},
            )
            e1 = commit_archive_run(
                tmpdir,
                run_id="scan_001",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                status="OK",
                snapshot_payload=payload1,
            )
            self.assertEqual(e1["status"], "OK")

            # Subsequent failed scan
            e2 = commit_archive_run(
                tmpdir,
                run_id="scan_002",
                observed_at_utc="2026-12-09 04:00:00 UTC",
                status="FAILED",
                snapshot_payload=None,
                error_reason="Upstream HTTP 503",
            )
            self.assertEqual(e2["status"], "FAILED")
            self.assertTrue(e2["preserved_last_valid"])

            latest = load_latest_valid_snapshot(tmpdir)
            self.assertIsNotNone(latest)
            self.assertEqual(latest["run_id"], "scan_001")
            self.assertEqual(latest["payload_hash"], payload1["payload_hash"])

            ok, issues = verify_archive_integrity(tmpdir)
            self.assertTrue(ok, msg=f"Unexpected issues: {issues}")

    def test_backward_timestamp_and_duplicate_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload1 = build_prospective_snapshot_payload(
                run_id="scan_001",
                observed_at_utc="2026-12-09 04:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "ALPHA_1", "data_completeness": {"is_complete": True}}],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4},
            )
            commit_archive_run(
                tmpdir,
                run_id="scan_001",
                observed_at_utc="2026-12-09 04:00:00 UTC",
                status="OK",
                snapshot_payload=payload1,
            )

            # Backward timestamp rejected
            payload_back = build_prospective_snapshot_payload(
                run_id="scan_002",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "ALPHA_2", "data_completeness": {"is_complete": True}}],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4},
            )
            e_back = commit_archive_run(
                tmpdir,
                run_id="scan_002",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                status="OK",
                snapshot_payload=payload_back,
            )
            self.assertEqual(e_back["status"], "FAILED")
            self.assertTrue(e_back["preserved_last_valid"])
            self.assertIn("Backward timestamp", e_back["error_reason"])

            # Duplicate payload_hash skipped
            e_dup = commit_archive_run(
                tmpdir,
                run_id="scan_003",
                observed_at_utc="2026-12-09 08:00:00 UTC",
                status="OK",
                snapshot_payload=payload1,
            )
            self.assertEqual(e_dup["status"], "SKIPPED_DUPLICATE")
            self.assertTrue(e_dup["preserved_last_valid"])

    def test_tampered_snapshot_detected_by_verify_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            payload1 = build_prospective_snapshot_payload(
                run_id="scan_001",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "ALPHA_1", "data_completeness": {"is_complete": True}}],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4},
            )
            commit_archive_run(
                tmpdir,
                run_id="scan_001",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                status="OK",
                snapshot_payload=payload1,
            )
            latest_path = Path(tmpdir) / "latest_valid_snapshot.json"
            tampered = json.loads(latest_path.read_text(encoding="utf-8"))
            tampered["tokens"][0]["alpha_id"] = "TAMPERED"
            latest_path.write_text(json.dumps(tampered), encoding="utf-8")

            ok, issues = verify_archive_integrity(tmpdir)
            self.assertFalse(ok)
            self.assertTrue(any("payload_hash mismatch" in i for i in issues))

    def test_extract_prospective_token_record_uses_frozen_baselines(self):
        snap = _make_sample_snapshot()
        scoring_cfg = ScoringConfig()
        wash_cfg = WashTradingConfig()
        conc_cfg = ConcentrationConfig()
        rug_cfg = RugPullConfig()

        self.assertEqual(scoring_cfg.config_version, "2.2.0")
        self.assertEqual(wash_cfg.config_version, "2.3A-1.0")
        self.assertEqual(conc_cfg.config_version, "2.3B-1.0")
        self.assertEqual(rug_cfg.config_version, "2.3C-1.0")

        rec = extract_prospective_token_record(
            snap,
            observed_at_utc="2026-12-09 00:00:00 UTC",
            scoring_cfg=scoring_cfg,
            wash_cfg=wash_cfg,
            conc_cfg=conc_cfg,
            rug_cfg=rug_cfg,
        )
        self.assertEqual(rec["archive_mode"], ARCHIVE_MODE_PROSPECTIVE)
        self.assertEqual(rec["prospective_calibration_fields"]["lp_locked_pct"], 85.0)
        self.assertIsNotNone(rec["prospective_calibration_fields"]["top10_holder_pct"])
        self.assertIsNotNone(rec["prospective_calibration_fields"]["unlocked_eoa_top10_pct"])
        self.assertIn("unified_level", rec["risk"])
        self.assertIn("is_complete", rec["data_completeness"])


if __name__ == "__main__":
    unittest.main()
