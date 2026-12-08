#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.5-A Historical Data Availability Audit
Read-only, public endpoints only, zero secrets, zero trading permissions.

Audits real historical depth & lookahead boundaries across BSC, Solana, Base, and Ethereum
using frozen ingestion intervals ("1h" and "4h") BEFORE building the backtest engine.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List

import requests

from radar.backtest_spec import (
    DATA_AVAILABILITY_CLASSIFICATION,
    BacktestSpecConfig,
    slice_klines_no_lookahead,
)
from radar.ingestion import (
    HEADERS_DEFAULT,
    TIMEOUT_SEC,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    to_float,
    utc_now_str,
)
from radar.models import TokenSnapshot

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")
AUDIT_INTERVALS = ("1h", "4h")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    val = int(raw)
    return max(4, min(val, 20))


def summarize_kline_depth(candles: List[List[Any]], now_ms: int) -> Dict[str, Any]:
    closed = slice_klines_no_lookahead(candles, now_ms)
    if not closed:
        return {
            "total_returned": len(candles),
            "closed_count": 0,
            "earliest_open_ms": None,
            "latest_close_ms": None,
            "span_hours": 0.0,
        }
    open_ms = int(closed[0][0])
    close_ms = int(closed[-1][6])
    span_hours = round((close_ms - open_ms) / 3_600_000.0, 2)
    return {
        "total_returned": len(candles),
        "closed_count": len(closed),
        "earliest_open_ms": open_ms,
        "latest_close_ms": close_ms,
        "span_hours": span_hours,
    }


def main() -> int:
    sample_limit = parse_sample_limit()
    spec_cfg = BacktestSpecConfig()
    fetched_at = utc_now_str()
    now_ms = int(time.time() * 1000)
    telemetry: Counter = Counter()

    alpha_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    resp = requests.get(alpha_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
    telemetry["total_requests"] += 1
    data = resp.json() if resp.status_code == 200 else None
    if resp.status_code != 200 or not isinstance(data, dict) or data.get("code") != "000000" or not isinstance(data.get("data"), list):
        print(f"FATAL: Alpha Token List failed status={resp.status_code}")
        return 1
    telemetry["http_200_ok"] += 1

    by_family: Dict[str, List[TokenSnapshot]] = defaultdict(list)
    for raw in data["data"]:
        if not isinstance(raw, dict):
            continue
        snap = build_base_snapshot(raw, fetched_at)
        if snap is not None:
            by_family[snap.chain_family].append(snap)

    for fam in by_family:
        by_family[fam].sort(key=lambda s: to_float(s.volume24h.value) or 0.0, reverse=True)

    samples: List[TokenSnapshot] = []
    idx = 0
    while len(samples) < sample_limit:
        added = False
        for fam in CHAIN_FAMILIES:
            bucket = by_family.get(fam, [])
            if idx < len(bucket):
                samples.append(bucket[idx])
                added = True
                if len(samples) >= sample_limit:
                    break
        if not added:
            break
        idx += 1

    token_rows: List[Dict[str, Any]] = []
    per_chain_counts: Counter = Counter()

    for s in samples:
        per_chain_counts[s.chain_family] += 1
        rows_1h, meta_1h = fetch_alpha_klines_with_fallback(s.alpha_id, "1h", limit=500, now_ms=now_ms)
        telemetry["total_requests"] += 1 + meta_1h.fallback_attempts
        if meta_1h.http_status == 200:
            telemetry["http_200_ok"] += 1
        elif meta_1h.http_status == 429:
            telemetry["http_429"] += 1
        else:
            telemetry["other_err"] += 1
        time.sleep(0.20)

        rows_4h, meta_4h = fetch_alpha_klines_with_fallback(s.alpha_id, "4h", limit=500, now_ms=now_ms)
        telemetry["total_requests"] += 1 + meta_4h.fallback_attempts
        if meta_4h.http_status == 200:
            telemetry["http_200_ok"] += 1
        elif meta_4h.http_status == 429:
            telemetry["http_429"] += 1
        else:
            telemetry["other_err"] += 1
        time.sleep(0.20)

        d1h = summarize_kline_depth(rows_1h, now_ms)
        d4h = summarize_kline_depth(rows_4h, now_ms)
        token_rows.append({
            "alpha_id": s.alpha_id,
            "symbol": s.symbol,
            "chain_family": s.chain_family,
            "kline_1h_quote": meta_1h.final_quote,
            "kline_1h_passed": meta_1h.quality_passed,
            "kline_1h_depth": d1h,
            "kline_4h_quote": meta_4h.final_quote,
            "kline_4h_passed": meta_4h.quality_passed,
            "kline_4h_depth": d4h,
        })

    report = {
        "tested_at_utc": utc_now_str(),
        "read_only": True,
        "spec_version": spec_cfg.config_version,
        "spec_hash": spec_cfg.config_hash(),
        "sample_limit": sample_limit,
        "actual_samples": len(token_rows),
        "per_chain_counts": dict(per_chain_counts),
        "telemetry": dict(telemetry),
        "source_lookahead_classification": DATA_AVAILABILITY_CLASSIFICATION,
        "tokens": token_rows,
    }
    with open("step2_5_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.5-A Historical Data Availability Audit Report",
        f"- Tested at: `{report['tested_at_utc']}` | Spec: `{spec_cfg.config_version}` (`{spec_cfg.config_hash()}`)",
        f"- Samples: `{len(token_rows)}` (`{dict(per_chain_counts)}`) | Telemetry: `{dict(telemetry)}`",
        "",
        "| Symbol | Chain | 1h Closed Candles | 1h Span (h) | 4h Closed Candles | 4h Span (d) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in token_rows:
        d1h = r["kline_1h_depth"]
        d4h = r["kline_4h_depth"]
        span_d = round(d4h["span_hours"] / 24.0, 1)
        lines.append(
            f"| {r['symbol']} | {r['chain_family']} | {d1h['closed_count']} | {d1h['span_hours']} | {d4h['closed_count']} | {span_d} |"
        )
    with open("step2_5_data_audit.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"STEP 2.5 DATA AUDIT COMPLETE: samples={len(token_rows)} telemetry={dict(telemetry)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
