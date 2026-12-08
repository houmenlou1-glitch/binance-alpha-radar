#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.3-B Read-Only Live Concentration Screening Audit
Read-only, public endpoints only, zero secrets, zero trading permissions.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any, Dict, List

import requests

from radar.ingestion import (
    EVM_CHAIN_IDS,
    HEADERS_BINANCE_WEB3,
    HEADERS_DEFAULT,
    SOL_CHAIN_IDS,
    TIMEOUT_SEC,
    build_base_snapshot,
    to_float,
    to_nonneg_int,
    utc_now_str,
    validate_goplus_structure,
)
from radar.models import FieldProvenance, TokenSnapshot
from radar.risk_concentration import ConcentrationConfig, assess_concentration

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    val = int(raw)
    return max(4, min(val, 20))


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

    # 2. Per-token Web3 Dynamic & GoPlus (read-only) + Step 2.3-B Concentration Screening
    cfg = ConcentrationConfig()
    level_counts = Counter()
    divergence_count = 0
    rows_out = []

    d_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
    for s in samples:
        # Web3 Dynamic
        try:
            dr = requests.get(
                d_url,
                headers=HEADERS_BINANCE_WEB3,
                params={"chainId": s.chain_id, "contractAddress": s.contract_address},
                timeout=TIMEOUT_SEC,
            )
            telemetry["total_requests"] += 1
            if dr.status_code == 200:
                telemetry["http_200_ok"] += 1
            elif dr.status_code == 429:
                telemetry["http_429"] += 1
            else:
                telemetry["other_err"] += 1
            dj = dr.json() if dr.status_code == 200 else None
            d_obj = dj.get("data") if isinstance(dj, dict) and dj.get("code") == "000000" and isinstance(dj.get("data"), dict) else None
        except Exception:
            d_obj = None
            telemetry["other_err"] += 1

        now_s = utc_now_str()
        if d_obj:
            hv = to_nonneg_int(d_obj.get("holders"))
            sm = to_nonneg_int(d_obj.get("smartMoneyHolders"))
            dv = to_float(d_obj.get("devHoldingPercent"))
            s.web3_holders = FieldProvenance(hv, "binance_web3.holders", "OK" if hv is not None and hv > 0 else "MISSING_NA", now_s)
            s.web3_smart_money_holders = FieldProvenance(sm, "binance_web3.smartMoneyHolders", "OK" if sm is not None else "MISSING_NA", now_s)
            s.web3_dev_holding_pct = FieldProvenance(dv, "binance_web3.devHoldingPercent", "OK" if dv is not None and 0.0 <= dv <= 100.0 else "MISSING_NA", now_s)
        time.sleep(0.20)

        # GoPlus (clear prior payload/timestamp before fetching)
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
                    telemetry["other_err"] += 1
                else:
                    telemetry["http_200_ok"] += 1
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
                telemetry["other_err"] += 1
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
                    telemetry["other_err"] += 1
                else:
                    telemetry["http_200_ok"] += 1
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
                telemetry["other_err"] += 1
        else:
            s.goplus_status = "UNSUPPORTED_CHAIN"
        time.sleep(3.1)

        assess = assess_concentration(s, cfg, now_utc=utc_now_str())
        level_counts[assess.overall_level] += 1
        if "CONCENTRATION_HOLDER_COUNT_DIVERGENCE" in assess.risk_flags:
            divergence_count += 1

        gp_holders = s.goplus_raw.get("holders") if isinstance(s.goplus_raw, dict) else None
        rows_out.append({
            "alpha_id": assess.alpha_id,
            "symbol": assess.symbol,
            "chain_family": assess.chain_family,
            "overall_level": assess.overall_level,
            "check_coverage_pct": assess.check_coverage_pct,
            "risk_flags": assess.risk_flags,
            "missing_evidence": assess.missing_evidence,
            "goplus_status": s.goplus_status,
            "goplus_fetched_at_utc": s.goplus_fetched_at_utc,
            "goplus_holders_count": len(gp_holders) if isinstance(gp_holders, list) else 0,
            "web3_holders": s.web3_holders.value if s.web3_holders else None,
            "alpha_holders": s.alpha_holders.value,
            "web3_dev_holding_pct": s.web3_dev_holding_pct.value if s.web3_dev_holding_pct else None,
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
        "holder_divergence_count": divergence_count,
        "tokens": rows_out,
    }
    with open("step2_3b_live_audit.json", "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.3-B Live Read-Only Concentration Screening Report",
        f"- Tested at: `{json_out['tested_at_utc']}` | `samples={len(rows_out)}` | `config={cfg.config_version}` (`{cfg.config_hash()}`)",
        f"- Telemetry: `{dict(telemetry)}`",
        f"- Overall distribution: `{dict(level_counts)}` | `holder_divergence_count={divergence_count}`",
        "",
        "| Chain | Symbol | Overall | Coverage | Holders (W3 / Alpha) | Dev% | GoPlus (Holders#) | Flags | Missing |",
        "| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |",
    ]
    for r in rows_out:
        h_str = f"{r['web3_holders']} / {r['alpha_holders']}"
        d_str = f"{r['web3_dev_holding_pct']:.2f}%" if r["web3_dev_holding_pct"] is not None else "N/A"
        gp_str = f"{r['goplus_status']} ({r['goplus_holders_count']})"
        flags_str = ", ".join(r["risk_flags"]) if r["risk_flags"] else "-"
        miss_str = ", ".join(r["missing_evidence"]) if r["missing_evidence"] else "-"
        lines.append(
            f"| {r['chain_family']} | `{r['symbol']}` | {r['overall_level']} | {r['check_coverage_pct']:.0f}% | {h_str} | {d_str} | {gp_str} | {flags_str} | {miss_str} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open("step2_3b_live_audit.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
