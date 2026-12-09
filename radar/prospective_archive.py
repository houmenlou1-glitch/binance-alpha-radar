#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-A Prospective Snapshot Archive
Strictly read-only, zero secrets, zero trading permissions.

Records point-in-time prospective observations across BSC, Solana, Base, and Ethereum
with full provenance (observed_at_utc, fetched_at_utc, source, config_versions,
data_completeness, payload_hash) and failure protection so failed scans never
overwrite the last valid snapshot.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ARCHIVE_VERSION = "2.6A-1.0"
ARCHIVE_MODE_PROSPECTIVE = "PROSPECTIVE_RECORDED"
ARCHIVE_MODE_PIT_ONLY = "POINT_IN_TIME_ONLY"

SECRET_KEY_PATTERN = re.compile(
    r"(secret|apikey|api_key|password|passwd|private_key|authorization|wxpusher_uid|app_token|apptoken|access_token|auth_token|bearer_token|refresh_token)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ArchiveConfig:
    version: str = ARCHIVE_VERSION
    archive_mode: str = ARCHIVE_MODE_PROSPECTIVE
    max_history_entries_in_index: int = 200
    require_monotonic_observed_at: bool = True

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def compute_payload_hash(payload: Dict[str, Any]) -> str:
    """
    Deterministic SHA-256 hash over canonical JSON representation (excluding payload_hash itself).
    """
    clean = {k: v for k, v in payload.items() if k != "payload_hash"}
    canonical = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sanitize_public_data(obj: Any) -> Any:
    """
    Recursively strips any secret/credential-like keys so only sanitized public-safe
    data can ever enter the prospective archive or GitHub Pages.
    """
    if isinstance(obj, dict):
        sanitized: Dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if SECRET_KEY_PATTERN.search(key_str):
                continue
            sanitized[key_str] = sanitize_public_data(v)
        return sanitized
    if isinstance(obj, list):
        return [sanitize_public_data(item) for item in obj]
    return obj


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def build_prospective_snapshot_payload(
    *,
    run_id: str,
    observed_at_utc: str,
    config_versions: Dict[str, Dict[str, str]],
    tokens: List[Dict[str, Any]],
    failed_tokens: List[Dict[str, Any]],
    scan_metadata: Dict[str, Any],
    archive_cfg: Optional[ArchiveConfig] = None,
) -> Dict[str, Any]:
    """
    Constructs a sanitized, hash-verified PROSPECTIVE_RECORDED snapshot payload.
    """
    cfg = archive_cfg or ArchiveConfig()
    if parse_utc_ts(observed_at_utc) is None:
        raise ValueError(f"Invalid observed_at_utc format: {observed_at_utc!r}")

    sanitized_tokens = sanitize_public_data(tokens)
    sanitized_failed = sanitize_public_data(failed_tokens)
    sanitized_meta = sanitize_public_data(scan_metadata)

    total_attempted = len(sanitized_tokens) + len(sanitized_failed)
    complete_count = sum(1 for t in sanitized_tokens if t.get("data_completeness", {}).get("is_complete") is True)

    payload: Dict[str, Any] = {
        "schema_version": cfg.version,
        "archive_config_hash": cfg.config_hash(),
        "archive_mode": ARCHIVE_MODE_PROSPECTIVE,
        "run_id": run_id,
        "observed_at_utc": observed_at_utc,
        "read_only": True,
        "config_status": "INITIAL_UNBACKTESTED_BASELINE",
        "config_versions": sanitize_public_data(config_versions),
        "summary": {
            "total_attempted": total_attempted,
            "valid_count": len(sanitized_tokens),
            "failed_count": len(sanitized_failed),
            "complete_count": complete_count,
            "completeness_rate": round(complete_count / len(sanitized_tokens), 4) if sanitized_tokens else 0.0,
        },
        "scan_metadata": sanitized_meta,
        "tokens": sanitized_tokens,
        "failed_tokens": sanitized_failed,
    }
    payload["payload_hash"] = compute_payload_hash(payload)
    return payload


def load_latest_valid_snapshot(archive_dir: str | Path) -> Optional[Dict[str, Any]]:
    latest_path = Path(archive_dir) / "latest_valid_snapshot.json"
    if not latest_path.exists():
        return None
    with open(latest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def commit_archive_run(
    archive_dir: str | Path,
    *,
    run_id: str,
    observed_at_utc: str,
    status: str,
    snapshot_payload: Optional[Dict[str, Any]] = None,
    error_reason: Optional[str] = None,
    cfg: Optional[ArchiveConfig] = None,
) -> Dict[str, Any]:
    """
    Persists a scan run into `archive_dir` with strict failure protection:
      - If status != "OK" or snapshot_payload has 0 valid tokens, NEVER overwrites
        `latest_valid_snapshot.json`.
      - Enforces monotonic `observed_at_utc` and rejects duplicate `payload_hash`
        or duplicate `run_id`.
    """
    config = cfg or ArchiveConfig()
    root = Path(archive_dir)
    root.mkdir(parents=True, exist_ok=True)

    latest_path = root / "latest_valid_snapshot.json"
    index_path = root / "archive_index.json"
    history_path = root / "run_history.jsonl"

    prev_latest = load_latest_valid_snapshot(root)
    prev_index: Dict[str, Any] = {}
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            prev_index = json.load(f)

    existing_runs = prev_index.get("recent_runs", [])
    existing_run_ids = {r.get("run_id") for r in existing_runs if isinstance(r, dict)}

    effective_status = status
    effective_error = error_reason
    preserved_last_valid = False
    snapshot_rel_path: Optional[str] = None
    payload_hash: Optional[str] = None
    valid_count = 0

    obs_ts = parse_utc_ts(observed_at_utc)
    if obs_ts is None:
        effective_status = "FAILED"
        effective_error = f"Invalid observed_at_utc: {observed_at_utc!r}"

    if effective_status == "OK" and snapshot_payload is not None:
        if snapshot_payload.get("archive_mode") != ARCHIVE_MODE_PROSPECTIVE:
            effective_status = "FAILED"
            effective_error = f"Invalid archive_mode: {snapshot_payload.get('archive_mode')!r}"
        else:
            valid_count = int(snapshot_payload.get("summary", {}).get("valid_count", 0))
            payload_hash = snapshot_payload.get("payload_hash")
            if valid_count <= 0:
                effective_status = "FAILED"
                effective_error = effective_error or "Zero valid tokens in scan; refusing to overwrite latest_valid_snapshot"
            elif run_id in existing_run_ids:
                effective_status = "FAILED"
                effective_error = f"Duplicate run_id rejected: {run_id}"
            elif prev_latest is not None:
                prev_ts = parse_utc_ts(prev_latest.get("observed_at_utc"))
                if config.require_monotonic_observed_at and prev_ts is not None and obs_ts is not None and obs_ts < prev_ts:
                    effective_status = "FAILED"
                    effective_error = (
                        f"Backward timestamp rejected: {observed_at_utc} < {prev_latest.get('observed_at_utc')}"
                    )
                elif payload_hash and prev_latest.get("payload_hash") == payload_hash:
                    effective_status = "SKIPPED_DUPLICATE"
                    effective_error = "Identical payload_hash to latest_valid_snapshot; skipped duplicate write"

    if effective_status == "OK" and snapshot_payload is not None:
        date_part = observed_at_utc[:10]
        rel_path = Path("snapshots") / date_part / f"{run_id}.json"
        abs_path = root / rel_path
        _atomic_write_json(abs_path, snapshot_payload)
        _atomic_write_json(latest_path, snapshot_payload)
        snapshot_rel_path = rel_path.as_posix()
        preserved_last_valid = False
    else:
        preserved_last_valid = prev_latest is not None

    history_entry = {
        "run_id": run_id,
        "observed_at_utc": observed_at_utc,
        "status": effective_status,
        "valid_count": valid_count,
        "payload_hash": payload_hash,
        "snapshot_path": snapshot_rel_path,
        "preserved_last_valid": preserved_last_valid,
        "error_reason": effective_error,
    }

    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(history_entry, ensure_ascii=False) + "\n")

    updated_runs = [history_entry] + [r for r in existing_runs if isinstance(r, dict)]
    updated_runs = updated_runs[: config.max_history_entries_in_index]

    latest_valid_meta = None
    latest_obj = load_latest_valid_snapshot(root)
    if latest_obj is not None:
        latest_valid_meta = {
            "run_id": latest_obj.get("run_id"),
            "observed_at_utc": latest_obj.get("observed_at_utc"),
            "payload_hash": latest_obj.get("payload_hash"),
            "valid_count": latest_obj.get("summary", {}).get("valid_count", 0),
        }

    index_payload = {
        "schema_version": config.version,
        "updated_at_utc": utc_now_str(),
        "last_run_status": effective_status,
        "last_run_id": run_id,
        "last_valid_snapshot_preserved": preserved_last_valid,
        "latest_valid_snapshot": latest_valid_meta,
        "total_runs_indexed": len(updated_runs),
        "recent_runs": updated_runs,
    }
    _atomic_write_json(index_path, index_payload)
    return history_entry


def verify_archive_integrity(archive_dir: str | Path) -> Tuple[bool, List[str]]:
    """
    Verifies archive integrity:
      - `latest_valid_snapshot.json` hash matches `compute_payload_hash`
      - No secret-like keys exist in stored snapshots
      - `run_history.jsonl` has monotonic timestamps across OK runs
    """
    root = Path(archive_dir)
    issues: List[str] = []

    latest_path = root / "latest_valid_snapshot.json"
    if latest_path.exists():
        with open(latest_path, "r", encoding="utf-8") as f:
            latest = json.load(f)
        expected_hash = compute_payload_hash(latest)
        if latest.get("payload_hash") != expected_hash:
            issues.append("latest_valid_snapshot.json payload_hash mismatch")
        if latest.get("archive_mode") != ARCHIVE_MODE_PROSPECTIVE:
            issues.append("latest_valid_snapshot.json archive_mode is not PROSPECTIVE_RECORDED")

        # Check for secret-like keys
        def _scan_keys(obj: Any, prefix: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if SECRET_KEY_PATTERN.search(str(k)):
                        issues.append(f"Forbidden secret-like key found: {prefix}{k}")
                    _scan_keys(v, f"{prefix}{k}.")
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    _scan_keys(item, f"{prefix}[{idx}].")

        _scan_keys(latest)

    history_path = root / "run_history.jsonl"
    if history_path.exists():
        prev_ok_ts: Optional[float] = None
        with open(history_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("status") == "OK":
                    ts = parse_utc_ts(entry.get("observed_at_utc"))
                    if ts is None:
                        issues.append(f"run_history line {line_no}: invalid observed_at_utc")
                    elif prev_ok_ts is not None and ts < prev_ok_ts:
                        issues.append(f"run_history line {line_no}: backward OK timestamp")
                    else:
                        prev_ok_ts = ts

    return (len(issues) == 0, issues)
