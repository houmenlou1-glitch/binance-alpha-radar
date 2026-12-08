#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.3-A Read-Only Live Wash-Trading Screening Audit
Read-only, public endpoints only, zero secrets, zero trading permissions.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any, Dict, List

import requests

from radar.ingestion import (
    DS_CHAIN_MAP,
    HEADERS_DEFAULT,
    TIMEOUT_SEC,
    apply_dexscreener_pool_to_snapshot,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    is_nonempty_str,
    to_float,
    utc_now_str,
)
from radar.models import TokenSnapshot
from radar.risk_wash import WashTradingConfig, assess_wash_trading

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    val = int(raw)
    return max(4, min(val, 20))


def select_best_ds_pool(pairs: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    valid = [p for p in pairs if isinstance(p, dict)]
    if not valid:
        return None
    return max(valid, key=lambda p: to_float((p.get("liquidity") or {}).get("usd")) or -1.0)


def main() -> int:
    sample_limit = parse_sample_limit()
    fetched_at = utc_now_str()
    telemetry = Counter()

    # 1. Alpha Token List (read-only)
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

    # Stratified sample across 4 chains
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

    # 2. DexScreener batch lookup
    ds_by_chain: Dict[str, List[TokenSnapshot]] = defaultdict(list)
    for s in samples:
        ds_chain = DS_CHAIN_MAP.get(s.chain_id)
        if ds_chain:
            ds_by_chain[ds_chain].append(s)

    for ds_chain, grp in ds_by_chain.items():
        addrs = [s.contract_address for s in grp]
        ds_url = f"https://api.dexscreener.com/tokens/v1/{ds_chain}/{','.join(addrs)}"
        try:
            r = requests.get(ds_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
            telemetry["total_requests"] += 1
            ds_sc = r.status_code
            ds_data = r.json() if ds_sc == 200 else None
        except Exception:
            ds_sc, ds_data = None, None
        batch_ok = ds_sc == 200 and isinstance(ds_data, list)
        if batch_ok:
            telemetry["http_200_ok"] += 1
        elif ds_sc == 429:
            telemetry["http_429"] += 1
        else:
            telemetry["other_err"] += 1

        grouped_pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if batch_ok:
            for p in ds_data:
                if not isinstance(p, dict):
                    continue
                bt = p.get("baseToken") if isinstance(p.get("baseToken"), dict) else {}
                qt = p.get("quoteToken") if isinstance(p.get("quoteToken"), dict) else {}
                for tok in (bt, qt):
                    addr = tok.get("address")
                    if is_nonempty_str(addr):
                        grouped_pools[addr.strip().lower()].append(p)

        for s in grp:
            plist = grouped_pools.get(s.contract_address.strip().lower(), [])
            best = select_best_ds_pool(plist) if batch_ok else None
            apply_dexscreener_pool_to_snapshot(s, best, batch_ok=batch_ok, fetched_at=utc_now_str(), http_status=ds_sc)
        time.sleep(0.3)

    # 3. 1h K-lines (USDT -> USDC fallback) + Step 2.3-A Wash-Trading Screening
    cfg = WashTradingConfig()
    level_counts = Counter()
    ds_m5_status_counts = Counter()
    low_conf_count = 0
    rows_out = []

    for s in samples:
        rows, meta = fetch_alpha_klines_with_fallback(s.alpha_id, "1h", limit=100)
        s.klines["1h"] = rows
        s.kline_meta["1h"] = meta
        telemetry["total_requests"] += 1 + meta.fallback_attempts
        if meta.http_status == 200:
            telemetry["http_200_ok"] += 1
        elif meta.http_status == 429:
            telemetry["http_429"] += 1
        else:
            telemetry["other_err"] += 1
        time.sleep(0.20)

        assess = assess_wash_trading(s, cfg)
        level_counts[assess.overall_level] += 1
        ds_m5_stat = s.ds_volume_m5.status if s.ds_volume_m5 else "NONE"
        ds_m5_status_counts[ds_m5_stat] += 1
        if assess.low_confidence_signals:
            low_conf_count += 1

        rows_out.append({
            "alpha_id": assess.alpha_id,
            "symbol": assess.symbol,
            "chain_family": assess.chain_family,
            "overall_level": assess.overall_level,
            "check_coverage_pct": assess.check_coverage_pct,
            "risk_flags": assess.risk_flags,
            "low_confidence_signals": assess.low_confidence_signals,
            "missing_evidence": assess.missing_evidence,
            "bsc_small_pool_anomalous": s.bsc_small_pool_anomalous,
            "ds_status": s.ds_status,
            "ds_volume_m5_status": ds_m5_stat,
            "ds_txns_m5_buys": s.ds_txns_m5_buys,
            "ds_txns_m5_sells": s.ds_txns_m5_sells,
            "kline_1h_quote": meta.final_quote,
            "kline_1h_passed": meta.quality_passed,
            "signals": [asdict(sig) for sig in assess.signals],
        })

    json_out = {
        "tested_at_utc": utc_now_str(),
        "sample_limit": sample_limit,
        "actual_samples": len(rows_out),
        "config_status": cfg.config_status,
        "config_version": cfg.config_version,
        "config_hash": cfg.config_hash(),
        "telemetry": dict(telemetry),
        "overall_level_distribution": dict(level_counts),
        "ds_volume_m5_status_distribution": dict(ds_m5_status_counts),
        "low_confidence_ignition_count": low_conf_count,
        "tokens": rows_out,
    }
    with open("step2_3a_live_audit.json", "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.3-A Live Read-Only Wash-Trading Screening Report",
        f"- Tested at: `{json_out['tested_at_utc']}` | `samples={len(rows_out)}` | `config={cfg.config_version}` (`{cfg.config_hash()}`)",
        f"- Telemetry: `{dict(telemetry)}`",
        f"- Overall distribution: `{dict(level_counts)}` | `ds_volume_m5`: `{dict(ds_m5_status_counts)}` | `low_conf_ignition={low_conf_count}`",
        "",
        "| Chain | Symbol | Overall | Coverage | DS (m5 status) | 1h Kline | Flags | Missing |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for r in rows_out:
        k_str = f"{r['kline_1h_quote']} ({r['kline_1h_passed']})"
        ds_str = f"{r['ds_status']} ({r['ds_volume_m5_status']})"
        flags_str = ", ".join(r["risk_flags"]) if r["risk_flags"] else "-"
        miss_str = ", ".join(r["missing_evidence"]) if r["missing_evidence"] else "-"
        lines.append(
            f"| {r['chain_family']} | `{r['symbol']}` | {r['overall_level']} | {r['check_coverage_pct']:.0f}% | {ds_str} | {k_str} | {flags_str} | {miss_str} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open("step2_3a_live_audit.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
