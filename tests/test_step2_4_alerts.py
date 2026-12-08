from __future__ import annotations

import os
import tempfile
import unittest

from radar.alerts import (
    AlertConfig,
    load_alert_state,
    process_alerts_batch,
)
from radar.ingestion import build_base_snapshot
from radar.models import DataQualityReport, ScoreBreakdown
from radar.risk_rug import RugPullAssessment, UnifiedRiskAssessment


class _MockResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _make_snap(alpha_id: str, symbol: str, ts: str):
    snap = build_base_snapshot(
        {
            "alphaId": alpha_id,
            "symbol": symbol,
            "chainId": "56",
            "contractAddress": "0x1111111111111111111111111111111111111111",
            "price": "1.0",
            "volume24h": "100000",
            "liquidity": "200000",
            "holders": "1000",
            "marketCap": "1000000",
        },
        ts,
    )
    assert snap is not None
    return snap


def _make_unified(alpha_id: str, symbol: str, level: str, hard_reject: bool = False, flags=None):
    return UnifiedRiskAssessment(
        alpha_id=alpha_id,
        symbol=symbol,
        chain_family="BSC",
        overall_level=level,
        hard_reject=hard_reject,
        overall_check_coverage_pct=100.0 if level != "UNKNOWN" else 50.0,
        risk_flags=list(flags or []),
        missing_evidence=["goplus"] if level == "UNKNOWN" else [],
        rug=RugPullAssessment(
            alpha_id=alpha_id,
            symbol=symbol,
            chain_family="BSC",
            overall_level=level,
            hard_reject=hard_reject,
            check_coverage_pct=100.0,
            risk_flags=list(flags or []),
        ),
    )


def _make_score(alpha_id: str, symbol: str, opp: float = 75.0, conf: float = 90.0):
    qr = DataQualityReport(
        data_confidence=conf,
        required_fields_present=6,
        required_fields_total=6,
        kline_intervals_passed=1,
        kline_intervals_total=1,
        liquidity_cross_consistent=True,
    )
    return ScoreBreakdown(
        alpha_id=alpha_id,
        symbol=symbol,
        chain_family="BSC",
        config_status="INITIAL_UNBACKTESTED_BASELINE",
        config_version="2.2.0",
        config_hash="3f4d8502e825f6b0",
        score_status="OK",
        opportunity_score=opp,
        data_confidence=conf,
        active_weight_sum=100.0,
        minimum_active_weight=60.0,
        total_configured_weight=100.0,
        dimensions={},
        quality_report=qr,
    )


class TestStep24Alerts(unittest.TestCase):
    def test_restart_persistence_cooldown_duplicate_batch_and_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "alert_state.json")
            cfg = AlertConfig()
            sent_calls = []

            def ok_transport(url, json, timeout):
                sent_calls.append(json)
                return _MockResp(200, {"code": 1000, "msg": "success"})

            # Run 1 (t=00:00): MEDIUM_RISK -> LEVEL_2 NEW
            t1 = "2026-12-09 00:00:00 UTC"
            res1 = process_alerts_batch(
                [(_make_snap("A1", "TOK1", t1), _make_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _make_score("A1", "TOK1"))],
                state_path=state_path,
                batch_id="batch_1",
                config=cfg,
                now_utc=t1,
                app_token="SECRET_TOKEN",
                uids=["UID_1"],
                transport=ok_transport,
            )
            self.assertEqual(res1["sent_count"], 1)
            self.assertEqual(res1["audit_records"][0]["tier"], 2)
            self.assertEqual(res1["audit_records"][0]["transition"], "NEW")

            # Verify secrets are never persisted in state JSON
            with open(state_path, "r", encoding="utf-8") as f:
                raw_state = f.read()
            self.assertNotIn("SECRET_TOKEN", raw_state)
            self.assertNotIn("UID_1", raw_state)

            # Run 2 (duplicate batch_id) -> SUPPRESSED_DUPLICATE_BATCH
            res2 = process_alerts_batch(
                [(_make_snap("A1", "TOK1", t1), _make_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _make_score("A1", "TOK1"))],
                state_path=state_path,
                batch_id="batch_1",
                config=cfg,
                now_utc="2026-12-09 00:01:00 UTC",
                app_token="SECRET_TOKEN",
                uids=["UID_1"],
                transport=ok_transport,
            )
            self.assertEqual(res2["sent_count"], 0)
            self.assertEqual(res2["audit_records"][0]["transition"], "SUPPRESSED_DUPLICATE_BATCH")

            # Run 3 (t=00:05, within cooldown, same event, new batch_id) -> SUPPRESSED_COOLDOWN
            t3 = "2026-12-09 00:05:00 UTC"
            res3 = process_alerts_batch(
                [(_make_snap("A1", "TOK1", t3), _make_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _make_score("A1", "TOK1"))],
                state_path=state_path,
                batch_id="batch_2",
                config=cfg,
                now_utc=t3,
                app_token="SECRET_TOKEN",
                uids=["UID_1"],
                transport=ok_transport,
            )
            self.assertEqual(res3["sent_count"], 0)
            self.assertEqual(res3["audit_records"][0]["transition"], "SUPPRESSED_COOLDOWN")

            # Run 4 (t=00:10, risk escalates to HIGH_RISK + hard_reject) -> bypasses cooldown, LEVEL_3 ESCALATED
            t4 = "2026-12-09 00:10:00 UTC"
            res4 = process_alerts_batch(
                [(_make_snap("A1", "TOK1", t4), _make_unified("A1", "TOK1", "HIGH_RISK", hard_reject=True, flags=["RUG_HONEYPOT"]), _make_score("A1", "TOK1"))],
                state_path=state_path,
                batch_id="batch_3",
                config=cfg,
                now_utc=t4,
                app_token="SECRET_TOKEN",
                uids=["UID_1"],
                transport=ok_transport,
            )
            self.assertEqual(res4["sent_count"], 1)
            self.assertEqual(res4["audit_records"][0]["tier"], 3)
            self.assertEqual(res4["audit_records"][0]["transition"], "ESCALATED")
            self.assertEqual(len(sent_calls), 2)

            # Simulate process restart: reload state from disk
            reloaded = load_alert_state(state_path)
            self.assertEqual(reloaded["tokens"]["A1"]["last_alert_tier"], 3)
            self.assertEqual(reloaded["tokens"]["A1"]["last_risk_level"], "HIGH_RISK")

    def test_stale_unknown_and_push_failure_protections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "alert_state.json")
            cfg = AlertConfig(max_snapshot_age_sec=900)

            def fail_transport(url, json, timeout):
                return _MockResp(500, {"code": 500})

            now = "2026-12-09 01:00:00 UTC"
            stale_ts = "2026-12-09 00:30:00 UTC"  # 30m old > 900s

            res = process_alerts_batch(
                [
                    (_make_snap("STALE1", "STL", stale_ts), _make_unified("STALE1", "STL", "LOW_RISK"), _make_score("STALE1", "STL")),
                    (_make_snap("UNK1", "UNK", now), _make_unified("UNK1", "UNK", "UNKNOWN"), _make_score("UNK1", "UNK")),
                    (_make_snap("FAIL1", "FIL", now), _make_unified("FAIL1", "FIL", "LOW_RISK"), _make_score("FAIL1", "FIL")),
                ],
                state_path=state_path,
                batch_id="batch_fail",
                config=cfg,
                now_utc=now,
                app_token="SECRET_TOKEN",
                uids=["UID_1"],
                transport=fail_transport,
            )
            self.assertEqual(res["sent_count"], 0)
            self.assertEqual(res["failed_count"], 1)
            self.assertEqual(res["audit_records"][0]["transition"], "SUPPRESSED_STALE")
            self.assertEqual(res["audit_records"][1]["transition"], "SUPPRESSED_UNKNOWN")
            self.assertEqual(res["audit_records"][2]["push_status"], "HTTP_500")

            # Failed push must NOT mark last_sent_at_utc so next valid run retries
            st = load_alert_state(state_path)
            self.assertIsNone(st["tokens"]["FAIL1"].get("last_sent_at_utc"))
            self.assertEqual(st["tokens"]["FAIL1"]["consecutive_push_failures"], 1)

    def test_invalid_alert_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AlertConfig(max_snapshot_age_sec=0)
        with self.assertRaises(ValueError):
            AlertConfig(min_level1_data_confidence=120.0)


if __name__ == "__main__":
    unittest.main()
