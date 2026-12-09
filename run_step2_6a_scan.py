#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-A Scheduled Read-Only Scan & Prospective Archive
Strictly read-only, public endpoints only, zero secrets, zero trading permissions.

Collects 4-chain (BSC, Solana, Base, Ethereum) prospective observations including
GoPlus holder distribution, Solana concentration proxy, LP lock, DexScreener liquidity,
Scoring 2.2.0, Wash 2.3A-1.0, Concentration 2.3B-1.0, and Rug 2.3C-1.0, and archives
them as PROSPECTIVE_RECORDED snapshots with failure protection.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from radar.alerts import AlertConfig
from radar.ingestion import (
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
from radar.prospective_archive import (
    ARCHIVE_MODE_PROSPECTIVE,
    ArchiveConfig,
    build_prospective_snapshot_payload,
    commit_archive_run,
    verify_archive_integrity,
)
from radar.risk_concentration import ConcentrationConfig
from radar.risk_rug import RugPullConfig, assess_unified_risk
from radar.risk_wash import WashTradingConfig
from radar.scoring import ScoringConfig, score_token

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    val = int(raw)
    return max(4, min(val, 20))


def select_best_ds_pool(pairs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [p for p in pairs if isinstance(p, dict)]
    if not valid:
        return None
    return max(valid, key=lambda p: to_float((p.get("liquidity") or {}).get("usd")) or -1.0)


def _summarize_lp_info(raw_entry: Dict[str, Any]) -> Dict[str, Any]:
    lp_holders = raw_entry.get("lp_holders")
    if not isinstance(lp_holders, list) or not lp_holders:
        return {"lp_holders_count": 0, "lp_locked_pct": None}
    total = 0.0
    found = False
    for lp in lp_holders:
        if not isinstance(lp, dict):
            continue
        if str(lp.get("is_locked")) == "1":
            pct = to_float(lp.get("percent"))
            if pct is not None and pct >= 0.0:
                total += pct * 100.0 if pct <= 1.0 else pct
                found = True
    return {
        "lp_holders_count": len(lp_holders),
        "lp_locked_pct": round(min(total, 100.0), 4) if found else 0.0,
    }


def extract_prospective_token_record(
    snap: TokenSnapshot,
    *,
    observed_at_utc: str,
    scoring_cfg: ScoringConfig,
    wash_cfg: WashTradingConfig,
    conc_cfg: ConcentrationConfig,
    rug_cfg: RugPullConfig,
) -> Dict[str, Any]:
    """
    Evaluates frozen Scoring 2.2.0 and Unified Risk (2.3A/B/C) on `snap` and
    returns a sanitized PROSPECTIVE_RECORDED token observation record.
    """
    sb = score_token(snap, scoring_cfg)
    u = assess_unified_risk(
        snap,
        wash_config=wash_cfg,
        concentration_config=conc_cfg,
        rug_config=rug_cfg,
        now_utc=observed_at_utc,
    )
    assert u.wash is not None and u.concentration is not None and u.rug is not None

    gp = snap.goplus_raw if isinstance(snap.goplus_raw, dict) else {}
    lp_info = _summarize_lp_info(gp) if gp else {"lp_holders_count": 0, "lp_locked_pct": None}

    k1h = snap.klines.get("1h") or []
    latest_1h_close_utc: Optional[str] = None
    if k1h and isinstance(k1h[-1], dict):
        ct = k1h[-1].get("close_time")
        if isinstance(ct, (int, float)) and ct > 0:
            latest_1h_close_utc = datetime.fromtimestamp(ct / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    conc_metrics = getattr(u.concentration, "metrics", {}) if hasattr(u.concentration, "metrics") else {}
    if not isinstance(conc_metrics, dict):
        conc_metrics = {}

    eoa_top10 = None
    top10_pct = None
    for sig in u.concentration.signals:
        if sig.check_name == "top_holders_concentration" and sig.observed_value is not None:
            eoa_top10 = sig.observed_value
    holders_raw = gp.get("holders") if isinstance(gp, dict) else None
    if isinstance(holders_raw, list) and holders_raw:
        pcts = []
        for h in holders_raw:
            if isinstance(h, dict):
                p = to_float(h.get("percent"))
                if p is not None and p >= 0.0:
                    pcts.append(p * 100.0 if p <= 1.0 else p)
        if pcts:
            pcts.sort(reverse=True)
            top10_pct = round(min(sum(pcts[:10]), 100.0), 4)

    qr = sb.quality_report
    is_complete = bool(
        len(qr.required_missing_fields) == 0
        and snap.goplus_status == "OK"
        and snap.ds_status == "OK"
    )

    return {
        "alpha_id": snap.alpha_id,
        "symbol": snap.symbol,
        "chain_id": snap.chain_id,
        "chain_family": snap.chain_family,
        "contract_address": snap.contract_address,
        "archive_mode": ARCHIVE_MODE_PROSPECTIVE,
        "observed_at_utc": observed_at_utc,
        "source_timestamps": {
            "snapshot_fetched_at_utc": snap.fetched_at_utc,
            "goplus_fetched_at_utc": snap.goplus_fetched_at_utc,
            "kline_1h_latest_close_utc": latest_1h_close_utc,
        },
        "sources_used": {
            "alpha_token_list": "binance_alpha_v1",
            "klines_1h": snap.kline_meta["1h"].final_quote if "1h" in snap.kline_meta else None,
            "dexscreener_pool": snap.ds_status,
            "goplus_security": snap.goplus_status,
            "web3_audit": snap.web3_audit_status,
        },
        "scoring": {
            "score_status": sb.score_status,
            "opportunity_score": sb.opportunity_score,
            "data_confidence": sb.data_confidence,
        },
        "risk": {
            "unified_level": u.overall_level,
            "hard_reject": u.hard_reject,
            "wash_level": u.wash.overall_level,
            "concentration_level": u.concentration.overall_level,
            "rug_level": u.rug.overall_level,
            "overall_check_coverage_pct": u.overall_check_coverage_pct,
            "risk_flags": u.risk_flags,
        },
        "prospective_calibration_fields": {
            "effective_liquidity_usd": snap.effective_liquidity.value if snap.effective_liquidity else None,
            "liquidity_source": snap.effective_liquidity.source if snap.effective_liquidity else None,
            "top10_holder_pct": top10_pct,
            "unlocked_eoa_top10_pct": eoa_top10,
            "solana_proxy_note": (
                "Solana top10 uses unlocked_eoa_top10_pct proxy; requires prospective calibration"
                if snap.chain_family == "Solana"
                else None
            ),
            "lp_holders_count": lp_info["lp_holders_count"],
            "lp_locked_pct": lp_info["lp_locked_pct"],
            "web3_holders": snap.web3_holders.value if snap.web3_holders else None,
            "web3_dev_holding_pct": snap.web3_dev_holding_pct.value if snap.web3_dev_holding_pct else None,
        },
        "data_completeness": {
            "is_complete": is_complete,
            "required_fields_present": qr.required_fields_present,
            "required_fields_total": qr.required_fields_total,
            "required_missing_fields": qr.required_missing_fields,
            "optional_missing_fields": qr.optional_missing_fields,
            "missing_evidence": u.missing_evidence,
        },
    }


def run_prospective_scan(
    *,
    sample_limit: int,
    archive_dir: str,
) -> Dict[str, Any]:
    run_id = f"scan_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    observed_at_utc = utc_now_str()

    scoring_cfg = ScoringConfig()
    wash_cfg = WashTradingConfig()
    conc_cfg = ConcentrationConfig()
    rug_cfg = RugPullConfig()
    alert_cfg = AlertConfig()
    archive_cfg = ArchiveConfig()

    config_versions = {
        "scoring": {"version": scoring_cfg.config_version, "hash": scoring_cfg.config_hash()},
        "wash": {"version": wash_cfg.config_version, "hash": wash_cfg.config_hash()},
        "concentration": {"version": conc_cfg.config_version, "hash": conc_cfg.config_hash()},
        "rug": {"version": rug_cfg.config_version, "hash": rug_cfg.config_hash()},
        "alerts": {"version": alert_cfg.config_version, "hash": alert_cfg.config_hash()},
        "archive": {"version": archive_cfg.version, "hash": archive_cfg.config_hash()},
    }

    telemetry: Counter = Counter()
    list_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"

    try:
        resp = requests.get(list_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
        telemetry["total_requests"] += 1
        if resp.status_code != 200:
            raise RuntimeError(f"Alpha token list HTTP {resp.status_code}")
        telemetry["http_200_ok"] += 1
        raw_list = resp.json().get("data", [])
        if not isinstance(raw_list, list) or not raw_list:
            raise RuntimeError("Alpha token list returned empty data")
    except Exception as exc:
        entry = commit_archive_run(
            archive_dir,
            run_id=run_id,
            observed_at_utc=observed_at_utc,
            status="FAILED",
            snapshot_payload=None,
            error_reason=f"Token list fetch failed: {type(exc).__name__}: {exc}",
            cfg=archive_cfg,
        )
        ok, issues = verify_archive_integrity(archive_dir)
        return {
            "run_id": run_id,
            "observed_at_utc": observed_at_utc,
            "status": "FAILED",
            "archive_entry": entry,
            "integrity_passed": ok,
            "integrity_issues": issues,
            "telemetry": dict(telemetry),
        }

    # Stratified sampling across 4 chains
    per_chain_quota = max(1, sample_limit // 4)
    samples: List[TokenSnapshot] = []
    chain_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        snap_candidate = build_base_snapshot(item, fetched_at=observed_at_utc)
        if snap_candidate is not None and snap_candidate.chain_family in CHAIN_FAMILIES:
            chain_buckets[snap_candidate.chain_family].append(item)

    for chain in CHAIN_FAMILIES:
        for item in chain_buckets[chain][:per_chain_quota]:
            s = build_base_snapshot(item, fetched_at=observed_at_utc)
            if s is not None:
                samples.append(s)

    # Batch DexScreener enrichment
    by_ds_chain: Dict[str, List[TokenSnapshot]] = defaultdict(list)
    for s in samples:
        ds_chain = DS_CHAIN_MAP.get(s.chain_id)
        if ds_chain:
            by_ds_chain[ds_chain].append(s)

    for ds_chain, grp in by_ds_chain.items():
        addrs = ",".join(s.contract_address for s in grp)
        ds_url = f"https://api.dexscreener.com/tokens/v1/{ds_chain}/{addrs}"
        ds_sc: Optional[int] = None
        ds_data: Any = None
        try:
            dr = requests.get(ds_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
            ds_sc = dr.status_code
            telemetry["total_requests"] += 1
            if ds_sc == 200:
                telemetry["http_200_ok"] += 1
                ds_data = dr.json()
            else:
                telemetry["other_err"] += 1
        except Exception:
            telemetry["other_err"] += 1

        batch_ok = ds_sc == 200 and isinstance(ds_data, list)
        grouped_pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if batch_ok and isinstance(ds_data, list):
            for p in ds_data:
                if not isinstance(p, dict):
                    continue
                for key in ("baseToken", "quoteToken"):
                    tok = p.get(key)
                    if isinstance(tok, dict) and is_nonempty_str(tok.get("address")):
                        grouped_pools[tok["address"].strip().lower()].append(p)

        for s in grp:
            best = select_best_ds_pool(grouped_pools.get(s.contract_address.strip().lower(), [])) if batch_ok else None
            apply_dexscreener_pool_to_snapshot(s, best, batch_ok=batch_ok, fetched_at=utc_now_str(), http_status=ds_sc)
        time.sleep(0.25)

    # Per-token 1h K-lines, Web3 Dynamic, Web3 Audit, GoPlus
    d_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
    a_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/security/token/audit"

    token_records: List[Dict[str, Any]] = []
    failed_tokens: List[Dict[str, Any]] = []

    for s in samples:
        try:
            for iv in ("5m", "15m", "1h", "4h"):
                rows, meta = fetch_alpha_klines_with_fallback(s.alpha_id, iv, limit=100)
                s.klines[iv] = rows
                s.kline_meta[iv] = meta
                telemetry["total_requests"] += 1 + meta.fallback_attempts
                if meta.http_status == 200:
                    telemetry["http_200_ok"] += 1
                else:
                    telemetry["other_err"] += 1
                time.sleep(0.08)

            # Web3 dynamic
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
                    dj = dr.json()
                    d_obj = dj.get("data") if isinstance(dj, dict) and dj.get("code") == "000000" and isinstance(dj.get("data"), dict) else None
                    if d_obj:
                        now_s = utc_now_str()
                        hv = to_nonneg_int(d_obj.get("holders"))
                        sm = to_nonneg_int(d_obj.get("smartMoneyHolders"))
                        dv = to_float(d_obj.get("devHoldingPercent"))
                        s.web3_holders = FieldProvenance(hv, "binance_web3.holders", "OK" if hv is not None and hv > 0 else "MISSING_NA", now_s)
                        s.web3_smart_money_holders = FieldProvenance(sm, "binance_web3.smartMoneyHolders", "OK" if sm is not None else "MISSING_NA", now_s)
                        s.web3_dev_holding_pct = FieldProvenance(dv, "binance_web3.devHoldingPercent", "OK" if dv is not None and 0.0 <= dv <= 100.0 else "MISSING_NA", now_s)
                else:
                    telemetry["other_err"] += 1
            except Exception:
                telemetry["other_err"] += 1
            time.sleep(0.15)

            # Web3 audit
            try:
                ar = requests.post(
                    a_url,
                    headers=HEADERS_BINANCE_WEB3,
                    json={"binanceChainId": s.chain_id, "contractAddress": s.contract_address, "requestId": str(uuid.uuid4())},
                    timeout=TIMEOUT_SEC,
                )
                telemetry["total_requests"] += 1
                if ar.status_code == 200:
                    telemetry["http_200_ok"] += 1
                    aj = ar.json()
                    a_obj = aj.get("data") if isinstance(aj, dict) and aj.get("code") == "000000" and isinstance(aj.get("data"), dict) else None
                    if a_obj is not None:
                        has_res = a_obj.get("hasResult") is True and a_obj.get("isSupported") is True
                        s.web3_audit_has_result = has_res
                        s.web3_audit_status = "OK" if has_res else "NO_RESULT"
                        s.web3_audit_risk_level = to_nonneg_int(a_obj.get("riskLevel"))
                    else:
                        s.web3_audit_status = "API_ERROR"
                else:
                    s.web3_audit_status = "API_ERROR"
                    telemetry["other_err"] += 1
            except Exception:
                s.web3_audit_status = "API_ERROR"
                telemetry["other_err"] += 1
            time.sleep(0.15)

            # GoPlus
            s.goplus_raw = {}
            s.goplus_fetched_at_utc = None
            if s.chain_id in EVM_CHAIN_IDS:
                gp_url = f"https://api.gopluslabs.io/api/v1/token_security/{s.chain_id}"
            elif s.chain_id in SOL_CHAIN_IDS:
                gp_url = "https://api.gopluslabs.io/api/v1/solana/token_security"
            else:
                gp_url = ""
                s.goplus_status = "UNSUPPORTED_CHAIN"

            if gp_url:
                try:
                    gr = requests.get(
                        gp_url,
                        headers=HEADERS_DEFAULT,
                        params={"contract_addresses": s.contract_address},
                        timeout=TIMEOUT_SEC,
                    )
                    telemetry["total_requests"] += 1
                    if gr.status_code == 200:
                        telemetry["http_200_ok"] += 1
                        gj = gr.json()
                        if isinstance(gj, dict) and str(gj.get("code")) == "1" and isinstance(gj.get("result"), dict):
                            if s.chain_id in EVM_CHAIN_IDS:
                                entry_gp = {str(k).lower(): v for k, v in gj["result"].items()}.get(s.contract_address.lower())
                            else:
                                entry_gp = gj["result"].get(s.contract_address)
                            if isinstance(entry_gp, dict) and entry_gp:
                                s.goplus_raw = entry_gp
                                s.goplus_fetched_at_utc = utc_now_str()
                                gp_ok, _ = validate_goplus_structure(s.chain_id, entry_gp)
                                s.goplus_status = "OK" if gp_ok else "INCOMPLETE"
                            else:
                                s.goplus_status = "NO_MATCHING_CONTRACT"
                        else:
                            s.goplus_status = "API_ERROR"
                    else:
                        s.goplus_status = "RATE_LIMITED_429" if gr.status_code == 429 else "HTTP_ERROR"
                        telemetry["other_err"] += 1
                except Exception:
                    s.goplus_status = "HTTP_ERROR"
                    telemetry["other_err"] += 1
            time.sleep(0.20)

            rec = extract_prospective_token_record(
                s,
                observed_at_utc=observed_at_utc,
                scoring_cfg=scoring_cfg,
                wash_cfg=wash_cfg,
                conc_cfg=conc_cfg,
                rug_cfg=rug_cfg,
            )
            token_records.append(rec)
        except Exception as exc:
            failed_tokens.append({
                "alpha_id": s.alpha_id,
                "symbol": s.symbol,
                "chain_family": s.chain_family,
                "error": f"{type(exc).__name__}: {exc}",
            })

    if not token_records:
        entry = commit_archive_run(
            archive_dir,
            run_id=run_id,
            observed_at_utc=observed_at_utc,
            status="FAILED",
            snapshot_payload=None,
            error_reason="Zero valid token records produced",
            cfg=archive_cfg,
        )
        ok, issues = verify_archive_integrity(archive_dir)
        return {
            "run_id": run_id,
            "observed_at_utc": observed_at_utc,
            "status": "FAILED",
            "archive_entry": entry,
            "integrity_passed": ok,
            "integrity_issues": issues,
            "telemetry": dict(telemetry),
        }

    payload = build_prospective_snapshot_payload(
        run_id=run_id,
        observed_at_utc=observed_at_utc,
        config_versions=config_versions,
        tokens=token_records,
        failed_tokens=failed_tokens,
        scan_metadata={
            "sample_limit": sample_limit,
            "per_chain_counts": dict(Counter(t["chain_family"] for t in token_records)),
            "telemetry": dict(telemetry),
        },
        archive_cfg=archive_cfg,
    )

    entry = commit_archive_run(
        archive_dir,
        run_id=run_id,
        observed_at_utc=observed_at_utc,
        status="OK",
        snapshot_payload=payload,
        cfg=archive_cfg,
    )
    ok, issues = verify_archive_integrity(archive_dir)

    return {
        "run_id": run_id,
        "observed_at_utc": observed_at_utc,
        "status": entry["status"],
        "archive_mode": ARCHIVE_MODE_PROSPECTIVE,
        "summary": payload["summary"],
        "per_chain_counts": payload["scan_metadata"]["per_chain_counts"],
        "payload_hash": payload["payload_hash"],
        "archive_entry": entry,
        "integrity_passed": ok,
        "integrity_issues": issues,
        "telemetry": dict(telemetry),
    }


def main() -> int:
    sample_limit = parse_sample_limit()
    archive_dir = os.environ.get("ARCHIVE_DIR", "data/prospective_archive").strip() or "data/prospective_archive"
    report = run_prospective_scan(sample_limit=sample_limit, archive_dir=archive_dir)

    with open("step2_6a_scan_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.6-A Prospective Scan & Archive Report",
        f"- Run ID: `{report['run_id']}`",
        f"- Observed At: `{report['observed_at_utc']}`",
        f"- Status: `{report['status']}` | Mode: `{report.get('archive_mode', 'PROSPECTIVE_RECORDED')}`",
        f"- Integrity Passed: `{report['integrity_passed']}` (Issues: `{len(report['integrity_issues'])}`)",
    ]
    if "summary" in report:
        s = report["summary"]
        lines.append(
            f"- Tokens: attempted `{s['total_attempted']}`, valid `{s['valid_count']}`, "
            f"failed `{s['failed_count']}`, complete `{s['complete_count']}` (`{s['completeness_rate']*100:.1f}%`)"
        )
        lines.append(f"- Per-Chain: `{report['per_chain_counts']}`")
        lines.append(f"- Payload Hash: `{report['payload_hash']}`")

    with open("step2_6a_scan_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0 if report["status"] in ("OK", "SKIPPED_DUPLICATE") and report["integrity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
