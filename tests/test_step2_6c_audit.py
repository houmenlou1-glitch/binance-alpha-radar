#!/usr/bin/env python3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar.archive_audit import audit_archive_operations
from radar.prospective_archive import build_prospective_snapshot_payload, commit_archive_run
from run_step2_6c_audit import run_isolated_recovery_drills


class TestStep26CArchiveAudit(unittest.TestCase):
    def test_all_four_recovery_drills_pass(self):
        drills = run_isolated_recovery_drills()
        self.assertEqual(len(drills), 4)
        for d in drills:
            self.assertTrue(d["passed"], msg=f"Drill failed: {d}")

    def test_cross_artifact_mismatch_and_gap_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            arch = Path(tmpdir) / "arch"
            p1 = build_prospective_snapshot_payload(
                run_id="r1",
                observed_at_utc="2026-12-09 00:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "data_completeness": {"is_complete": True}}],
                failed_tokens=[],
                scan_metadata={},
            )
            commit_archive_run(arch, run_id="r1", observed_at_utc="2026-12-09 00:00:00 UTC", status="OK", snapshot_payload=p1)

            p2 = build_prospective_snapshot_payload(
                run_id="r2",
                observed_at_utc="2026-12-09 12:00:00 UTC",
                config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
                tokens=[{"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "data_completeness": {"is_complete": False}}],
                failed_tokens=[],
                scan_metadata={},
            )
            commit_archive_run(arch, run_id="r2", observed_at_utc="2026-12-09 12:00:00 UTC", status="OK", snapshot_payload=p2)

            res = audit_archive_operations(arch, now_utc="2026-12-09 13:00:00 UTC", max_gap_hours=8.0)
            self.assertTrue(res["audit_passed"])
            self.assertEqual(len(res["completeness_trend"]), 2)
            self.assertEqual(len(res["continuity_and_duplicates"]["time_gaps_over_limit"]), 1)


if __name__ == "__main__":
    unittest.main()
