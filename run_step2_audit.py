#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.1 / 2.2 Live Read-Only Audit Runner
Read-only, zero secrets, zero WxPusher, zero trading permissions.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List

import requests

from radar.ingestion import (
    CHAIN_FAMILY_MAP,
    DS_CHAIN_MAP,
    EVM_CHAIN_IDS,
    HEADERS_BINANCE_WEB3,
    HEADERS_DEFAULT,
    SOL_CHAIN_IDS,
    TIMEOUT_SEC,
    apply_dexscreener_pool_to_snapshot,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    is_nonempty_str,
    to_float,
    to_nonneg_int,
    utc_now_str,
    validate_goplus_structure,
)
from radar.models import FieldProvenance, TokenSnapshot
from radar.scoring import ScoringConfig, score_token

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 12
    val = int(raw)
    return max(1, min(val, 20))


def select_best_ds_pool(pairs: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    valid = [p for p in pairs if isinstance(p, dict)]
    if not valid:
        return None
    return max(valid, key=lambda p: to_float((p.get("liquidity") or {}).get("usd")) or -1.0)


def main() -> int:
    sample_limit = parse_sample_limit()
    fetched_at = utc_now_str()
    telemetry = Counter()

    # 1. Alpha Token List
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

    # 2. DexScreener batch lookup for sampled tokens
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
            key = s.contract_address.strip() if s.chain_family == "Solana" else s.contract_address.strip().lower()
            plist = grouped_pools.get(s.contract_address.strip().lower(), [])
            best = select_best_ds_pool(plist) if batch_ok else None
            apply_dexscreener_pool_to_snapshot(s, best, batch_ok=batch_ok, fetched_at=utc_now_str(), http_status=ds_sc)
        time.sleep(0.3)

    # 3. Per-token K-lines (USDT->USDC), Web3 Dynamic & Audit, GoPlus, and Scoring
    cfg = ScoringConfig()
    results = []
    for s in samples:
        for iv in ("5m", "15m", "1h", "4h"):
            rows, meta = fetch_alpha_klines_with_fallback(s.alpha_id, iv, limit=100)
            s.klines[iv] = rows
            s.kline_meta[iv] = meta
            telemetry["total_requests"] += 1 + meta.fallback_attempts
            time.sleep(0.20)

        # Web3 Dynamic
        d_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
        try:
            dr = requests.get(d_url, headers=HEADERS_BINANCE_WEB3, params={"chainId": s.chain_id, "contractAddress": s.contract_address}, timeout=TIMEOUT_SEC)
            telemetry["total_requests"] += 1
            dj = dr.json() if dr.status_code == 200 else None
            d_obj = dj.get("data") if isinstance(dj, dict) and dj.get("code") == "000000" and isinstance(dj.get("data"), dict) else None
        except Exception:
            d_obj = None
        now_s = utc_now_str()
        if d_obj:
            hv = to_nonneg_int(d_obj.get("holders"))
            sm = to_nonneg_int(d_obj.get("smartMoneyHolders"))
            dv = to_float(d_obj.get("devHoldingPercent"))
            s.web3_holders = FieldProvenance(hv, "binance_web3.holders", "OK" if hv is not None and hv > 0 else "MISSING_NA", now_s)
            s.web3_smart_money_holders = FieldProvenance(sm, "binance_web3.smartMoneyHolders", "OK" if sm is not None else "MISSING_NA", now_s)
            s.web3_dev_holding_pct = FieldProvenance(dv, "binance_web3.devHoldingPercent", "OK" if dv is not None and 0.0 <= dv <= 100.0 else "MISSING_NA", now_s)
        time.sleep(0.20)

        # Web3 Audit
        a_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/security/token/audit"
        try:
            ar = requests.post(a_url, headers=HEADERS_BINANCE_WEB3, json={"binanceChainId": s.chain_id, "contractAddress": s.contract_address, "requestId": str(uuid.uuid4())}, timeout=TIMEOUT_SEC)
            telemetry["total_requests"] += 1
            aj = ar.json() if ar.status_code == 200 else None
            a_obj = aj.get("data") if isinstance(aj, dict) and aj.get("code") == "000000" and isinstance(aj.get("data"), dict) else None
            if a_obj is not None:
                has_res = a_obj.get("hasResult") is True and a_obj.get("isSupported") is True
                s.web3_audit_has_result = has_res
                s.web3_audit_status = "OK" if has_res else "NO_RESULT"
                s.web3_audit_risk_level = to_nonneg_int(a_obj.get("riskLevel"))
            else:
                s.web3_audit_status = "API_ERROR"
        except Exception:
            s.web3_audit_status = "API_ERROR"
        time.sleep(0.20)

        # GoPlus (clear any prior GoPlus payload/timestamp before fetching)
        s.goplus_raw = {}
        s.goplus_fetched_at_utc = None
        if s.chain_id in EVM_CHAIN_IDS:
            gp_url = f"https://api.gopluslabs.io/api/v1/token_security/{s.chain_id}"
            try:
                gr = requests.get(gp_url, headers=HEADERS_DEFAULT, params={"contract_addresses": s.contract_address}, timeout=TIMEOUT_SEC)
                telemetry["total_requests"] += 1
                if gr.status_code == 429:
                    s.goplus_status = "RATE_LIMITED_429"
                    telemetry["http_429"] += 1
                elif gr.status_code != 200:
                    s.goplus_status = "HTTP_ERROR"
                else:
                    gj = gr.json()
                    if not isinstance(gj, dict) or str(gj.get("code")) != "1" or not isinstance(gj.get("result"), dict):
                        s.goplus_status = "API_ERROR"
                    else:
                        lower_map = {str(k).lower(): v for k, v in gj["result"].items()}
                        entry = lower_map.get(s.contract_address.lower())
                        if not isinstance(entry, dict) or not entry:
                            s.goplus_status = "NO_MATCHING_CONTRACT"
                        else:
                            s.goplus_raw = entry
                            s.goplus_fetched_at_utc = utc_now_str()
                            gp_ok, _ = validate_goplus_structure(s.chain_id, entry)
                            s.goplus_status = "OK" if gp_ok else "INCOMPLETE"
            except Exception:
                s.goplus_status = "API_ERROR"
        elif s.chain_id in SOL_CHAIN_IDS:
            gp_url = "https://api.gopluslabs.io/api/v1/solana/token_security"
            try:
                gr = requests.get(gp_url, headers=HEADERS_DEFAULT, params={"contract_addresses": s.contract_address}, timeout=TIMEOUT_SEC)
                telemetry["total_requests"] += 1
                if gr.status_code == 429:
                    s.goplus_status = "RATE_LIMITED_429"
                    telemetry["http_429"] += 1
                elif gr.status_code != 200:
                    s.goplus_status = "HTTP_ERROR"
                else:
                    gj = gr.json()
                    if not isinstance(gj, dict) or str(gj.get("code")) != "1" or not isinstance(gj.get("result"), dict):
                        s.goplus_status = "API_ERROR"
                    else:
                        entry = gj["result"].get(s.contract_address)
                        if not isinstance(entry, dict) or not entry:
                            s.goplus_status = "NO_MATCHING_CONTRACT"
                        else:
                            s.goplus_raw = entry
                            s.goplus_fetched_at_utc = utc_now_str()
                            gp_ok, _ = validate_goplus_structure(s.chain_id, entry)
                            s.goplus_status = "OK" if gp_ok else "INCOMPLETE"
            except Exception:
                s.goplus_status = "API_ERROR"
        else:
            s.goplus_status = "UNSUPPORTED_CHAIN"
        time.sleep(3.1)

        bd = score_token(s, cfg)
        results.append({
            "snapshot": s,
            "score": bd,
        })

    # Write JSON & Markdown reports
    json_out = {
        "tested_at_utc": utc_now_str(),
        "sample_limit": sample_limit,
        "actual_samples": len(results),
        "config_version": cfg.config_version,
        "config_hash": cfg.config_hash(),
        "telemetry": dict(telemetry),
        "tokens": [
            {
                "symbol": r["score"].symbol,
                "alpha_id": r["score"].alpha_id,
                "chain_family": r["score"].chain_family,
                "score_status": r["score"].score_status,
                "opportunity_score": r["score"].opportunity_score,
                "data_confidence": r["score"].data_confidence,
                "active_weight_sum": r["score"].active_weight_sum,
                "ds_status": r["snapshot"].ds_status,
                "ds_5m_status": r["score"].quality_report.ds_activity_5m_status,
                "goplus_status": r["snapshot"].goplus_status,
                "kline_quotes": {iv: r["snapshot"].kline_meta[iv].final_quote for iv in ("5m", "15m", "1h", "4h")},
                "kline_passed": {iv: r["snapshot"].kline_meta[iv].quality_passed for iv in ("5m", "15m", "1h", "4h")},
                "quote_volume_complete": r["score"].quality_report.quote_volume_complete,
                "required_missing_fields": r["score"].quality_report.required_missing_fields,
                "anomalies": r["score"].quality_report.anomalies,
            }
            for r in results
        ],
    }
    with open("step2_live_audit.json", "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.1 / 2.2 Live Read-Only Audit Report",
        f"- Tested at: `{json_out['tested_at_utc']}` | `samples={len(results)}` | `config_version={cfg.config_version}` | `config_hash={cfg.config_hash()}`",
        f"- Telemetry: `{dict(telemetry)}`",
        "",
        "| Chain | Symbol | 1h Quote (Passed) | Score Status | Opp Score | Data Conf | Active Wt | DS Status (5m) | GoPlus | QV Complete |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for t in json_out["tokens"]:
        q1h = f"{t['kline_quotes']['1h']} ({t['kline_passed']['1h']})"
        opp = f"{t['opportunity_score']:.2f}" if t["opportunity_score"] is not None else "None"
        lines.append(
            f"| {t['chain_family']} | `{t['symbol']}` | {q1h} | {t['score_status']} | {opp} | {t['data_confidence']:.1f} | {t['active_weight_sum']:.0f} | {t['ds_status']} ({t['ds_5m_status']}) | {t['goplus_status']} | {t['quote_volume_complete']} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open("step2_live_audit.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
