#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-C Archive Quality & Recovery Audit Runner
Strictly read-only on `data/prospective_archive/`; recovery drills execute in
isolated temporary directories.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from radar.archive_audit import audit_archive_operations, recover_latest_valid_snapshot
from radar.prospective_archive import (
    build_prospective_snapshot_payload,
    commit_archive_run,
    load_latest_valid_snapshot,
    utc_now_str,
)


def run_isolated_recovery_drills() -> List[Dict[str, Any]]:
    """
    Runs 4 non-destructive archive fault & recovery drills in a temporary directory:
      1. Corrupted latest_valid_snapshot.json -> detected & recovered from snapshots/
      2. Missing latest_valid_snapshot.json -> recovered from snapshots/
      3. Failed scan after valid snapshot -> last valid snapshot preserved untouched
      4. Stale archive detection -> flagged as STALE when age exceeds threshold
    """
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        arch = Path(tmpdir) / "drill_archive"
        p1 = build_prospective_snapshot_payload(
            run_id="drill_001",
            observed_at_utc="2026-12-09 00:00:00 UTC",
            config_versions={"scoring": {"version": "2.2.0", "hash": "3f4d8502e825f6b0"}},
            tokens=[{"alpha_id": "A1", "symbol": "T1", "chain_family": "BSC", "data_completeness": {"is_complete": True}}],
            failed_tokens=[],
            scan_metadata={"sample_limit": 4},
        )
        commit_archive_run(arch, run_id="drill_001", observed_at_utc="2026-12-09 00:00:00 UTC", status="OK", snapshot_payload=p1)

        # Drill 1: Corrupted latest_valid_snapshot.json -> detected & recovered
        latest_path = arch / "latest_valid_snapshot.json"
        corrupted = json.loads(latest_path.read_text(encoding="utf-8"))
        corrupted["tokens"][0]["symbol"] = "CORRUPTED"
        latest_path.write_text(json.dumps(corrupted), encoding="utf-8")

        pre_audit = audit_archive_operations(arch, now_utc="2026-12-09 01:00:00 UTC")
        rec_ok, rec_id, rec_detail = recover_latest_valid_snapshot(arch)
        post_audit = audit_archive_operations(arch, now_utc="2026-12-09 01:00:00 UTC")
        results.append({
            "drill": "corrupted_latest_recovery",
            "passed": (not pre_audit["audit_passed"]) and rec_ok and rec_id == "drill_001" and post_audit["audit_passed"],
            "detail": rec_detail,
        })

        # Drill 2: Missing latest_valid_snapshot.json -> recovered
        latest_path.unlink()
        rec2_ok, rec2_id, rec2_detail = recover_latest_valid_snapshot(arch)
        post2 = audit_archive_operations(arch, now_utc="2026-12-09 01:00:00 UTC")
        results.append({
            "drill": "missing_latest_recovery",
            "passed": rec2_ok and rec2_id == "drill_001" and post2["audit_passed"],
            "detail": rec2_detail,
        })

        # Drill 3: Failed scan preserves last valid snapshot
        e_fail = commit_archive_run(
            arch,
            run_id="drill_002_fail",
            observed_at_utc="2026-12-09 04:00:00 UTC",
            status="FAILED",
            snapshot_payload=None,
            error_reason="Simulated upstream timeout",
        )
        latest_after_fail = load_latest_valid_snapshot(arch)
        results.append({
            "drill": "failed_scan_preserves_last_valid",
            "passed": (
                e_fail["status"] == "FAILED"
                and e_fail["preserved_last_valid"] is True
                and latest_after_fail is not None
                and latest_after_fail["run_id"] == "drill_001"
            ),
            "detail": "latest_valid_snapshot remained drill_001",
        })

        # Drill 4: Stale archive detection
        stale_audit = audit_archive_operations(arch, now_utc="2026-12-10 00:00:00 UTC", staleness_threshold_hours=8.0)
        results.append({
            "drill": "stale_archive_detection",
            "passed": (
                stale_audit["staleness_and_dashboard"]["staleness_status"] == "STALE"
                and stale_audit["staleness_and_dashboard"]["age_hours"] == 24.0
            ),
            "detail": f"age_hours={stale_audit['staleness_and_dashboard']['age_hours']}",
        })

    return results


def main() -> int:
    archive_dir = os.environ.get("ARCHIVE_DIR", "data/prospective_archive").strip() or "data/prospective_archive"
    live_audit = audit_archive_operations(archive_dir, now_utc=utc_now_str())
    drills = run_isolated_recovery_drills()
    drills_passed = all(d["passed"] for d in drills)

    report = {
        "audit_version": live_audit["audit_version"],
        "audited_at_utc": live_audit["audited_at_utc"],
        "read_only": True,
        "integrity_and_drills_passed": bool(live_audit["audit_passed"] and drills_passed),
        "continuity_status": live_audit["continuity_status"],
        "live_archive_audit": live_audit,
        "recovery_drills": drills,
        "all_drills_passed": drills_passed,
        "overall_passed": bool(live_audit["audit_passed"] and drills_passed),
    }

    with open("step2_6c_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    rs = live_audit["run_statistics"]
    st = live_audit["staleness_and_dashboard"]
    cd = live_audit["continuity_and_duplicates"]
    lines = [
        "# Step 2.6-C Archive Quality & Operations Audit Report",
        f"- Audited At: `{report['audited_at_utc']}` | Integrity & Drills Passed: `{report['integrity_and_drills_passed']}` | Continuity Status: `{report['continuity_status']}`",
        f"- Live Archive Integrity Passed: `{live_audit['audit_passed']}` | Issues: `{len(live_audit['issues'])}` | Gap Policy: `{cd['gap_policy']}`",
        f"- Runs: total `{rs['total_runs']}`, ok `{rs['ok_runs']}`, failed `{rs['failed_runs']}`, skipped_dup `{rs['skipped_duplicate_runs']}`, verified_files `{rs['snapshot_files_verified']}`",
        f"- Latest Snapshot: `{st['latest_observed_at_utc']}` | Age: `{st['age_hours']}h` | Staleness: `{st['staleness_status']}` | Dashboard Security: `{st['dashboard_security_passed']}`",
        f"- Recovery Drills: `{sum(1 for d in drills if d['passed'])}/{len(drills)}` PASSED",
    ]
    with open("step2_6c_audit_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0 if report["integrity_and_drills_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
