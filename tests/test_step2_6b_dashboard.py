#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar.dashboard_builder import (
    build_dashboard_data,
    render_mobile_dashboard_html,
    verify_dashboard_security,
)
from radar.prospective_archive import (
    build_prospective_snapshot_payload,
    commit_archive_run,
)
from run_step2_6b_dashboard import build_site


class TestStep26BDashboard(unittest.TestCase):
    def _sample_token(self, alpha_id: str, symbol: str, score: float, level: str, ts: str) -> dict:
        return {
            "alpha_id": alpha_id,
            "symbol": symbol,
            "chain_id": "56",
            "chain_family": "BSC",
            "contract_address": "0x1234",
            "archive_mode": "PROSPECTIVE_RECORDED",
            "observed_at_utc": ts,
            "source_timestamps": {"snapshot_fetched_at_utc": ts, "goplus_fetched_at_utc": ts},
            "scoring": {"score_status": "OK", "opportunity_score": score, "data_confidence": 93.0},
            "risk": {
                "unified_level": level,
                "hard_reject": level == "HIGH_RISK",
                "wash_level": "LOW_RISK",
                "concentration_level": level,
                "rug_level": level,
                "risk_flags": ["HONEYPOT"] if level == "HIGH_RISK" else [],
            },
            "prospective_calibration_fields": {
                "unlocked_eoa_top10_pct": 12.5,
                "lp_locked_pct": None,
            },
            "data_completeness": {
                "is_complete": False,
                "required_missing_fields": ["goplus.is_honeypot"],
                "missing_evidence": [],
            },
        }

    def test_dashboard_builds_from_archive_with_history_diff_and_zero_secrets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            arch = Path(tmpdir) / "archive"
            out = Path(tmpdir) / "site"

            p1 = build_prospective_snapshot_payload(
                run_id="scan_001",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[self._sample_token("A1", "TOK1", 50.0, "MEDIUM_RISK", "2026-12-09 00:00:00 UTC")],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4},
            )
            commit_archive_run(arch, run_id="scan_001", observed_at_utc="2026-12-09 00:00:00 UTC", status="OK", snapshot_payload=p1)

            p2 = build_prospective_snapshot_payload(
                run_id="scan_002",
                observed_at_utc="2026-12-09 04:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[self._sample_token("A1", "TOK1", 62.5, "HIGH_RISK", "2026-12-09 04:00:00 UTC")],
                failed_tokens=[],
                scan_metadata={"sample_limit": 4, "appToken": "LEAK_TEST"},
            )
            commit_archive_run(arch, run_id="scan_002", observed_at_utc="2026-12-09 04:00:00 UTC", status="OK", snapshot_payload=p2)

            report = build_site(str(arch), str(out))
            self.assertTrue(report["security_passed"])
            self.assertTrue(report["integrity_passed"])
            self.assertEqual(report["tokens_count"], 1)
            self.assertEqual(report["alerts_count"], 1)

            dash_json = json.loads((out / "data" / "dashboard.json").read_text(encoding="utf-8"))
            self.assertEqual(dash_json["tokens"][0]["history_comparison"]["status"], "COMPARED")
            self.assertEqual(dash_json["tokens"][0]["history_comparison"]["score_delta"], 12.5)
            self.assertEqual(dash_json["alerts"][0]["tier"], "TIER_1_CRITICAL")
            self.assertNotIn("LEAK_TEST", (out / "index.html").read_text(encoding="utf-8"))

    def test_empty_archive_renders_gracefully_with_not_available(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data = build_dashboard_data(tmpdir)
            html_text = render_mobile_dashboard_html(data)
            sec_ok, issues = verify_dashboard_security(data, html_text)
            self.assertTrue(sec_ok, msg=f"Security issues: {issues}")
            self.assertFalse(data["archive_available"])
            self.assertEqual(data["archive_mode"], "NOT_AVAILABLE")


if __name__ == "__main__":
    unittest.main()
