#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.4 Read-Only Alerting & State Persistence Drill
Strictly read-only & mock-only (uses simulated WxPusher transport, zero real credentials,
zero real messages sent, zero trading permissions).
Does NOT modify any frozen Step 2.1/2.2, 2.3-A, 2.3-B, or 2.3-C logic/thresholds.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict
from typing import Any, Dict, List

from radar.alerts import (
    AlertConfig,
    load_alert_state,
    process_alerts_batch,
    save_alert_state,
)
from radar.ingestion import build_base_snapshot, utc_now_str
from radar.models import DataQualityReport, ScoreBreakdown
from radar.risk_concentration import ConcentrationConfig
from radar.risk_rug import RugPullAssessment, RugPullConfig, UnifiedRiskAssessment
from radar.risk_wash import WashTradingConfig
from radar.scoring import ScoringConfig


class _MockHttpResp:
    def __init__(self, status_code: int, payload: Dict[str, Any]):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Dict[str, Any]:
        return self._payload


def _sample_snapshot(alpha_id: str, symbol: str, ts: str):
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


def _sample_unified(alpha_id: str, symbol: str, level: str, hard_reject: bool = False, flags: List[str] | None = None):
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


def _sample_score(alpha_id: str, symbol: str, opp: float = 78.0, conf: float = 92.0) -> ScoreBreakdown:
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


def run_audit() -> Dict[str, Any]:
    batch_id_base = f"step2_4_drill_{uuid.uuid4().hex[:8]}"
    tested_at = utc_now_str()
    cfg = AlertConfig()
    dummy_secret_token = "MOCK_WXPUSHER_TOKEN_DO_NOT_LEAK"
    dummy_secret_uid = "MOCK_UID_DO_NOT_LEAK"

    scoring_cfg = ScoringConfig()
    wash_cfg = WashTradingConfig()
    conc_cfg = ConcentrationConfig()
    rug_cfg = RugPullConfig()

    scenarios: List[Dict[str, Any]] = []

    def mock_ok_transport(url: str, json: Dict[str, Any], timeout: int) -> _MockHttpResp:
        return _MockHttpResp(200, {"code": 1000, "msg": "mock_ok"})

    def mock_fail_transport(url: str, json: Dict[str, Any], timeout: int) -> _MockHttpResp:
        return _MockHttpResp(500, {"code": 500, "msg": "mock_fail"})

    with tempfile.TemporaryDirectory() as tmp:
        state_path = os.path.join(tmp, "step2_4_drill_state.json")

        # 1. State Persistence (save + reload consistency)
        t1 = "2026-12-09 00:00:00 UTC"
        res1 = process_alerts_batch(
            [(_sample_snapshot("A1", "TOK1", t1), _sample_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _sample_score("A1", "TOK1"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_1",
            config=cfg,
            now_utc=t1,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        reloaded = load_alert_state(state_path)
        s1_ok = (
            res1["sent_count"] == 1
            and reloaded["tokens"]["A1"]["last_alert_tier"] == 2
            and reloaded["tokens"]["A1"]["last_sent_at_utc"] == t1
        )
        scenarios.append({"scenario": "state_persistence", "passed": s1_ok, "detail": "saved and reloaded tier=2"})

        # 2. Atomic Write Failure Protection (original file untouched on os.replace error)
        with open(state_path, "r", encoding="utf-8") as f:
            before_bytes = f.read()
        orig_replace = os.replace
        atomic_failed_as_expected = False
        try:
            def _boom(src: str, dst: str) -> None:
                raise OSError("simulated_disk_error")
            os.replace = _boom  # type: ignore[assignment]
            try:
                save_alert_state(state_path, {"corrupted": True, "tokens": {}})
            except OSError:
                atomic_failed_as_expected = True
        finally:
            os.replace = orig_replace  # type: ignore[assignment]
        with open(state_path, "r", encoding="utf-8") as f:
            after_bytes = f.read()
        s2_ok = atomic_failed_as_expected and (before_bytes == after_bytes)
        scenarios.append({"scenario": "atomic_write_protection", "passed": s2_ok, "detail": "original state intact after simulated os.replace failure"})

        # 3. Duplicate Batch Protection
        res_dup = process_alerts_batch(
            [(_sample_snapshot("A1", "TOK1", t1), _sample_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _sample_score("A1", "TOK1"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_1",
            config=cfg,
            now_utc="2026-12-09 00:01:00 UTC",
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        s3_ok = res_dup["sent_count"] == 0 and res_dup["audit_records"][0]["transition"] == "SUPPRESSED_DUPLICATE_BATCH"
        scenarios.append({"scenario": "duplicate_batch_dedup", "passed": s3_ok, "detail": res_dup["audit_records"][0]["transition"]})

        # 4. Cooldown Deduplication
        t4 = "2026-12-09 00:05:00 UTC"
        res_cd = process_alerts_batch(
            [(_sample_snapshot("A1", "TOK1", t4), _sample_unified("A1", "TOK1", "MEDIUM_RISK", flags=["RUG_LOW_LP_LOCKED"]), _sample_score("A1", "TOK1"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_2",
            config=cfg,
            now_utc=t4,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        s4_ok = res_cd["sent_count"] == 0 and res_cd["audit_records"][0]["transition"] == "SUPPRESSED_COOLDOWN"
        scenarios.append({"scenario": "cooldown_dedup", "passed": s4_ok, "detail": res_cd["audit_records"][0]["transition"]})

        # 5. Risk Escalation (Level 2 -> Level 3 bypasses cooldown)
        t5 = "2026-12-09 00:10:00 UTC"
        res_esc = process_alerts_batch(
            [(_sample_snapshot("A1", "TOK1", t5), _sample_unified("A1", "TOK1", "HIGH_RISK", hard_reject=True, flags=["RUG_HONEYPOT"]), _sample_score("A1", "TOK1"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_3",
            config=cfg,
            now_utc=t5,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        s5_ok = (
            res_esc["sent_count"] == 1
            and res_esc["audit_records"][0]["tier"] == 3
            and res_esc["audit_records"][0]["transition"] == "ESCALATED"
        )
        scenarios.append({"scenario": "risk_escalation_bypass_cooldown", "passed": s5_ok, "detail": "tier 2 -> 3 ESCALATED"})

        # 6. Stale Data Protection
        stale_ts = "2026-12-09 00:00:00 UTC"
        now_late = "2026-12-09 00:45:00 UTC"
        res_stale = process_alerts_batch(
            [(_sample_snapshot("STALE1", "STL", stale_ts), _sample_unified("STALE1", "STL", "LOW_RISK"), _sample_score("STALE1", "STL"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_4",
            config=cfg,
            now_utc=now_late,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        s6_ok = res_stale["sent_count"] == 0 and res_stale["audit_records"][0]["transition"] == "SUPPRESSED_STALE"
        scenarios.append({"scenario": "stale_data_protection", "passed": s6_ok, "detail": res_stale["audit_records"][0]["transition"]})

        # 7. UNKNOWN Data Protection
        res_unk = process_alerts_batch(
            [(_sample_snapshot("UNK1", "UNK", now_late), _sample_unified("UNK1", "UNK", "UNKNOWN"), _sample_score("UNK1", "UNK"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_5",
            config=cfg,
            now_utc=now_late,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_ok_transport,
        )
        s7_ok = res_unk["sent_count"] == 0 and res_unk["audit_records"][0]["transition"] == "SUPPRESSED_UNKNOWN"
        scenarios.append({"scenario": "unknown_data_protection", "passed": s7_ok, "detail": res_unk["audit_records"][0]["transition"]})

        # 8. Push Failure Retry Preservation
        res_fail = process_alerts_batch(
            [(_sample_snapshot("FAIL1", "FIL", now_late), _sample_unified("FAIL1", "FIL", "LOW_RISK"), _sample_score("FAIL1", "FIL"))],
            state_path=state_path,
            batch_id=f"{batch_id_base}_6",
            config=cfg,
            now_utc=now_late,
            app_token=dummy_secret_token,
            uids=[dummy_secret_uid],
            transport=mock_fail_transport,
        )
        st_after_fail = load_alert_state(state_path)
        s8_ok = (
            res_fail["failed_count"] == 1
            and st_after_fail["tokens"]["FAIL1"].get("last_sent_at_utc") is None
            and st_after_fail["tokens"]["FAIL1"]["consecutive_push_failures"] == 1
        )
        scenarios.append({"scenario": "push_failure_retry_preservation", "passed": s8_ok, "detail": "last_sent_at_utc remains None; failures=1"})

        # 9. Secret Leakage Check
        with open(state_path, "r", encoding="utf-8") as f:
            raw_state = f.read()
        combined_audit = json.dumps([res1, res_dup, res_cd, res_esc, res_stale, res_unk, res_fail], ensure_ascii=False)
        s9_ok = (
            dummy_secret_token not in raw_state
            and dummy_secret_uid not in raw_state
            and dummy_secret_token not in combined_audit
            and dummy_secret_uid not in combined_audit
        )
        scenarios.append({"scenario": "secret_redaction", "passed": s9_ok, "detail": "zero token/uid in state or audit JSON"})

    all_passed = all(s["passed"] for s in scenarios)
    report = {
        "batch_id": batch_id_base,
        "tested_at_utc": tested_at,
        "mode": "READ_ONLY_MOCK_DRILL",
        "real_wxpusher_called": False,
        "no_trading_permissions": True,
        "all_scenarios_passed": all_passed,
        "passed_count": sum(1 for s in scenarios if s["passed"]),
        "total_scenarios": len(scenarios),
        "frozen_and_active_baselines": {
            "scoring_2_1_2_2": {"version": scoring_cfg.config_version, "hash": scoring_cfg.config_hash()},
            "wash_2_3_a": {"version": wash_cfg.config_version, "hash": wash_cfg.config_hash()},
            "concentration_2_3_b": {"version": conc_cfg.config_version, "hash": conc_cfg.config_hash()},
            "rug_2_3_c": {"version": rug_cfg.config_version, "hash": rug_cfg.config_hash()},
            "alerts_2_4": {"version": cfg.config_version, "hash": cfg.config_hash(), "status": cfg.config_status},
        },
        "scenarios": scenarios,
    }
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    b = report["frozen_and_active_baselines"]
    lines = [
        "# Step 2.4 Read-Only Alerting & State Persistence Drill Report",
        f"- Batch ID: `{report['batch_id']}` | Tested at: `{report['tested_at_utc']}`",
        f"- Mode: `{report['mode']}` | Real WxPusher Called: `{report['real_wxpusher_called']}` | Trading Permissions: `False`",
        f"- Scenarios Passed: `{report['passed_count']} / {report['total_scenarios']}` (`all_scenarios_passed={report['all_scenarios_passed']}`)",
        f"- Baselines: Scoring `{b['scoring_2_1_2_2']['version']}` (`{b['scoring_2_1_2_2']['hash']}`) | Wash `{b['wash_2_3_a']['version']}` (`{b['wash_2_3_a']['hash']}`) | Concentration `{b['concentration_2_3_b']['version']}` (`{b['concentration_2_3_b']['hash']}`) | Rug `{b['rug_2_3_c']['version']}` (`{b['rug_2_3_c']['hash']}`) | Alerts `{b['alerts_2_4']['version']}` (`{b['alerts_2_4']['hash']}`)",
        "",
        "| Scenario | Passed | Detail |",
        "|---|---|---|",
    ]
    for s in report["scenarios"]:
        lines.append(f"| {s['scenario']} | {s['passed']} | {s['detail']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    report = run_audit()
    md = render_markdown(report)
    with open("step2_4_read_only_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open("step2_4_read_only_audit.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"STEP 2.4 READ-ONLY DRILL: {report['passed_count']}/{report['total_scenarios']} PASSED")
    return 0 if report["all_scenarios_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
