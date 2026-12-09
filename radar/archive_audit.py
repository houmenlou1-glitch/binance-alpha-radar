#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-C Archive Quality & Operations Audit
Strictly read-only audit, consistency verification, staleness detection, and
non-destructive recovery verification over `data/prospective_archive/`.

Distinguishes:
  - Archive integrity & security (`audit_passed`)
  - Operational temporal continuity (`continuity_status`: PASS | WARN_GAP_EXCEEDED | INSUFFICIENT_HISTORY)

Does NOT modify any frozen Step 2.1–2.6-B code, weights, or thresholds.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from radar.dashboard_builder import build_dashboard_data, render_mobile_dashboard_html, verify_dashboard_security
from radar.prospective_archive import (
    SECRET_KEY_PATTERN,
    compute_payload_hash,
    load_latest_valid_snapshot,
    parse_utc_ts,
    verify_archive_integrity,
)

AUDIT_VERSION = "2.6C-1.1"
GAP_POLICY = "WARNING_ONLY_DOES_NOT_FAIL_INTEGRITY"


def _scan_secrets(obj: Any, prefix: str = "") -> List[str]:
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if SECRET_KEY_PATTERN.search(str(k)):
                hits.append(f"{prefix}{k}")
            hits.extend(_scan_secrets(v, f"{prefix}{k}."))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_secrets(item, f"{prefix}[{idx}]."))
    return hits


def recover_latest_valid_snapshot(archive_dir: str | Path) -> Tuple[bool, Optional[str], str]:
    """
    Attempts non-destructive recovery of `latest_valid_snapshot.json` by scanning
    `run_history.jsonl` in reverse chronological order for the newest intact OK
    snapshot file whose `payload_hash` verifies cleanly.
    Returns (recovered_ok, recovered_run_id, detail).
    """
    root = Path(archive_dir)
    history_path = root / "run_history.jsonl"
    if not history_path.exists():
        return (False, None, "run_history.jsonl not found")

    ok_entries: List[Dict[str, Any]] = []
    with open(history_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if entry.get("status") == "OK" and entry.get("snapshot_path"):
                ok_entries.append(entry)

    for entry in reversed(ok_entries):
        snap_path = root / entry["snapshot_path"]
        if not snap_path.exists():
            continue
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if snap.get("payload_hash") == compute_payload_hash(snap) and not _scan_secrets(snap):
                latest_path = root / "latest_valid_snapshot.json"
                tmp_path = latest_path.with_suffix(".json.tmp")
                shutil.copyfile(snap_path, tmp_path)
                os.replace(tmp_path, latest_path)
                return (True, entry.get("run_id"), f"Recovered from {entry['snapshot_path']}")
        except Exception:
            continue

    return (False, None, "No intact snapshot found in run_history.jsonl")


def audit_archive_operations(
    archive_dir: str | Path,
    *,
    now_utc: Optional[str] = None,
    staleness_threshold_hours: float = 8.0,
    max_gap_hours: float = 8.0,
) -> Dict[str, Any]:
    """
    Performs a comprehensive read-only Step 2.6-C audit on `archive_dir`:
      1. Run history success/failure/duplicate rates & completeness trend
      2. Temporal continuity (`continuity_status`) & duplicate run_id / payload_hash checks
         - Gaps > max_gap_hours (8h) emit `WARN_GAP_EXCEEDED` without failing integrity
         - Fewer than 2 OK runs emit `INSUFFICIENT_HISTORY`
      3. Cross-artifact consistency (latest_valid_snapshot <-> archive_index <-> snapshot files)
      4. Dashboard staleness & security boundary verification
    """
    root = Path(archive_dir)
    eval_now = now_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    eval_ts = parse_utc_ts(eval_now) or datetime.now(timezone.utc).timestamp()

    integrity_ok, integrity_issues = verify_archive_integrity(root)
    issues: List[str] = list(integrity_issues)

    history_path = root / "run_history.jsonl"
    index_path = root / "archive_index.json"
    latest = load_latest_valid_snapshot(root)
    index_data: Dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    history_entries: List[Dict[str, Any]] = []
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    history_entries.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    issues.append(f"run_history.jsonl line {line_no} malformed JSON: {exc}")

    total_runs = len(history_entries)
    ok_runs = [e for e in history_entries if e.get("status") == "OK"]
    failed_runs = [e for e in history_entries if e.get("status") == "FAILED"]
    dup_skipped_runs = [e for e in history_entries if e.get("status") == "SKIPPED_DUPLICATE"]

    seen_run_ids = set()
    seen_hashes = set()
    duplicate_run_ids: List[str] = []
    duplicate_hashes: List[str] = []
    time_gaps_over_limit: List[Dict[str, Any]] = []
    completeness_trend: List[Dict[str, Any]] = []
    snapshot_files_verified = 0

    prev_ok_ts: Optional[float] = None
    for e in history_entries:
        rid = str(e.get("run_id", ""))
        if rid in seen_run_ids:
            duplicate_run_ids.append(rid)
        seen_run_ids.add(rid)

    for e in ok_runs:
        ts = parse_utc_ts(e.get("observed_at_utc"))
        if ts is not None and prev_ok_ts is not None:
            gap_h = (ts - prev_ok_ts) / 3600.0
            if gap_h > max_gap_hours:
                time_gaps_over_limit.append({
                    "from_ts": prev_ok_ts,
                    "to_observed_at_utc": e.get("observed_at_utc"),
                    "gap_hours": round(gap_h, 3),
                })
        if ts is not None:
            prev_ok_ts = ts

        ph = e.get("payload_hash")
        if ph:
            if ph in seen_hashes:
                duplicate_hashes.append(ph)
            seen_hashes.add(ph)

        rel = e.get("snapshot_path")
        if rel:
            snap_file = root / rel
            if not snap_file.exists():
                issues.append(f"Missing archived snapshot file: {rel}")
            else:
                snap_obj = json.loads(snap_file.read_text(encoding="utf-8"))
                if snap_obj.get("payload_hash") != compute_payload_hash(snap_obj):
                    issues.append(f"Snapshot hash mismatch in {rel}")
                elif _scan_secrets(snap_obj):
                    issues.append(f"Secret-like key detected in {rel}")
                else:
                    snapshot_files_verified += 1
                    summ = snap_obj.get("summary", {})
                    completeness_trend.append({
                        "run_id": snap_obj.get("run_id"),
                        "observed_at_utc": snap_obj.get("observed_at_utc"),
                        "valid_count": summ.get("valid_count", 0),
                        "complete_count": summ.get("complete_count", 0),
                        "completeness_rate": summ.get("completeness_rate", 0.0),
                    })

    if duplicate_run_ids:
        issues.append(f"Duplicate run_ids detected: {duplicate_run_ids}")
    if duplicate_hashes:
        issues.append(f"Duplicate OK payload_hashes detected: {duplicate_hashes}")

    if len(ok_runs) < 2:
        continuity_status = "INSUFFICIENT_HISTORY"
    elif time_gaps_over_limit:
        continuity_status = "WARN_GAP_EXCEEDED"
    else:
        continuity_status = "PASS"

    # Cross-artifact consistency: latest_valid_snapshot <-> archive_index
    index_meta = index_data.get("latest_valid_snapshot") if isinstance(index_data, dict) else None
    cross_consistent = True
    if latest is not None and isinstance(index_meta, dict):
        if latest.get("run_id") != index_meta.get("run_id") or latest.get("payload_hash") != index_meta.get("payload_hash"):
            cross_consistent = False
            issues.append("archive_index.json latest_valid_snapshot disagrees with latest_valid_snapshot.json")
    elif latest is None and index_meta is not None:
        cross_consistent = False
        issues.append("latest_valid_snapshot.json missing while archive_index.json references one")

    # Staleness & Dashboard check
    staleness_status = "NOT_AVAILABLE"
    age_hours: Optional[float] = None
    if latest is not None:
        latest_ts = parse_utc_ts(latest.get("observed_at_utc"))
        if latest_ts is not None:
            age_hours = round(max(0.0, (eval_ts - latest_ts) / 3600.0), 3)
            staleness_status = "STALE" if age_hours > staleness_threshold_hours else "FRESH"

    dash_data = build_dashboard_data(root)
    dash_html = render_mobile_dashboard_html(dash_data)
    dash_sec_ok, dash_sec_issues = verify_dashboard_security(dash_data, dash_html)
    if not dash_sec_ok:
        issues.extend(dash_sec_issues)

    audit_passed = (
        integrity_ok
        and cross_consistent
        and dash_sec_ok
        and len(issues) == 0
        and latest is not None
    )

    return {
        "audit_version": AUDIT_VERSION,
        "audited_at_utc": eval_now,
        "read_only": True,
        "audit_passed": audit_passed,
        "continuity_status": continuity_status,
        "archive_dir": str(root),
        "run_statistics": {
            "total_runs": total_runs,
            "ok_runs": len(ok_runs),
            "failed_runs": len(failed_runs),
            "skipped_duplicate_runs": len(dup_skipped_runs),
            "success_rate": round(len(ok_runs) / total_runs, 4) if total_runs > 0 else 0.0,
            "failure_rate": round(len(failed_runs) / total_runs, 4) if total_runs > 0 else 0.0,
            "snapshot_files_verified": snapshot_files_verified,
        },
        "continuity_and_duplicates": {
            "continuity_status": continuity_status,
            "gap_policy": GAP_POLICY,
            "max_gap_hours": max_gap_hours,
            "ok_runs_for_trend": len(ok_runs),
            "duplicate_run_ids": duplicate_run_ids,
            "duplicate_ok_hashes": duplicate_hashes,
            "time_gaps_over_limit": time_gaps_over_limit,
            "cross_artifact_consistent": cross_consistent,
        },
        "staleness_and_dashboard": {
            "latest_observed_at_utc": latest.get("observed_at_utc") if latest else "NOT_AVAILABLE",
            "age_hours": age_hours,
            "staleness_threshold_hours": staleness_threshold_hours,
            "staleness_status": staleness_status,
            "dashboard_security_passed": dash_sec_ok,
        },
        "completeness_trend": completeness_trend,
        "issues": issues,
    }
