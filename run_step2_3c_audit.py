#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.3-C Read-Only Live Unified Risk Audit
Read-only, public endpoints only, zero secrets, zero trading permissions.

Evaluates Step 2.3-A (Wash), Step 2.3-B (Concentration), Step 2.3-C (Rug-Pull),
and UnifiedRiskAssessment independently across BSC, Solana, Base, and Ethereum.
Does NOT modify any frozen Step 2.1/2.2, 2.3-A, or 2.3-B logic/thresholds.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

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
from radar.risk_concentration import ConcentrationConfig
from radar.risk_rug import (
    CRITICAL_HARD_REJECT_FLAGS,
    RugPullConfig,
    UnifiedRiskAssessment,
    assess_unified_risk,
)
from radar.risk_wash import WashTradingConfig
from radar.scoring import ScoringConfig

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


def _parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _gp_status_value(raw_entry: Dict[str, Any], key: str) -> Any:
    val = raw_entry.get(key)
    if isinstance(val, dict):
        return val.get("status")
    return val


def _summarize_lp_locked_pct(raw_entry: Dict[str, Any]) -> Optional[float]:
    lp_holders = raw_entry.get("lp_holders")
    if not isinstance(lp_holders, list) or not lp_holders:
        return None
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
    return round(min(total, 100.0), 4) if found else 0.0


def extract_chain_focus_fields(snap: TokenSnapshot) -> Dict[str, Any]:
    """
    Extracts chain-specific read-only audit focus fields without exposing
    secrets, private keys, or sensitive credentials.
    """
    gp = snap.goplus_raw if isinstance(snap.goplus_raw, dict) else {}
    liq_usd = snap.effective_liquidity.value if snap.effective_liquidity else None
    liq_src = snap.effective_liquidity.source if snap.effective_liquidity else None
    lp_locked_pct = _summarize_lp_locked_pct(gp) if gp else None

    if snap.chain_family == "BSC":
        owner_raw = gp.get("owner_address")
        return {
            "chain_focus": "BSC",
            "owner_present": bool(is_nonempty_str(owner_raw) and str(owner_raw).strip() != "0x0000000000000000000000000000000000000000"),
            "can_take_back_ownership": gp.get("can_take_back_ownership"),
            "is_mintable": gp.get("is_mintable"),
            "is_blacklisted": gp.get("is_blacklisted"),
            "is_honeypot": gp.get("is_honeypot"),
            "buy_tax": gp.get("buy_tax"),
            "sell_tax": gp.get("sell_tax"),
            "lp_locked_pct": lp_locked_pct,
            "effective_liquidity_usd": liq_usd,
            "liquidity_source": liq_src,
        }
    if snap.chain_family == "Base":
        owner_raw = gp.get("owner_address")
        return {
            "chain_focus": "Base",
            "owner_present": bool(is_nonempty_str(owner_raw) and str(owner_raw).strip() != "0x0000000000000000000000000000000000000000"),
            "is_proxy": gp.get("is_proxy"),
            "transfer_pausable": gp.get("transfer_pausable"),
            "cannot_buy": gp.get("cannot_buy"),
            "cannot_sell_all": gp.get("cannot_sell_all"),
            "trading_cooldown": gp.get("trading_cooldown"),
            "lp_locked_pct": lp_locked_pct,
            "effective_liquidity_usd": liq_usd,
            "liquidity_source": liq_src,
        }
    if snap.chain_family == "Ethereum":
        owner_raw = gp.get("owner_address")
        return {
            "chain_focus": "Ethereum",
            "owner_present": bool(is_nonempty_str(owner_raw) and str(owner_raw).strip() != "0x0000000000000000000000000000000000000000"),
            "is_mintable": gp.get("is_mintable"),
            "can_take_back_ownership": gp.get("can_take_back_ownership"),
            "is_proxy": gp.get("is_proxy"),
            "owner_change_balance": gp.get("owner_change_balance"),
            "is_honeypot": gp.get("is_honeypot"),
            "buy_tax": gp.get("buy_tax"),
            "sell_tax": gp.get("sell_tax"),
            "lp_locked_pct": lp_locked_pct,
            "effective_liquidity_usd": liq_usd,
            "liquidity_source": liq_src,
        }
    return {
        "chain_focus": "Solana",
        "mintable_status": _gp_status_value(gp, "mintable"),
        "freezable_status": _gp_status_value(gp, "freezable"),
        "metadata_mutable_status": _gp_status_value(gp, "metadata_mutable"),
        "non_transferable": gp.get("non_transferable"),
        "effective_liquidity_usd": liq_usd,
        "liquidity_source": liq_src,
    }


def build_data_integrity_checks(
    snap: TokenSnapshot,
    *,
    batch_fetched_at_utc: str,
    eval_now_utc: str,
    max_data_age_sec: int,
) -> Dict[str, Any]:
    """
    Explicitly verifies that HTTP 200 is not treated as complete data:
    separates HTTP/status, JSON schema validity, key field presence,
    timestamp freshness, and whether current-batch data was used.
    """
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    eval_ts = _parse_utc_ts(eval_now_utc)
    gp_ts = _parse_utc_ts(snap.goplus_fetched_at_utc)

    snap_age_sec = round(eval_ts - snap_ts, 3) if (eval_ts is not None and snap_ts is not None) else None
    gp_age_sec = round(eval_ts - gp_ts, 3) if (eval_ts is not None and gp_ts is not None) else None

    kline_meta = snap.kline_meta.get("1h")
    kline_http_ok = bool(kline_meta and kline_meta.http_status == 200)
    kline_passed = bool(kline_meta and kline_meta.quality_passed)

    ds_http_ok = snap.ds_status == "OK"
    ds_fields_present = bool(snap.ds_volume_m5 and snap.ds_volume_m5.status == "OK")

    gp_http_and_schema_ok = snap.goplus_status in ("OK", "INCOMPLETE")
    gp_key_fields_present = snap.goplus_status == "OK" and isinstance(snap.goplus_raw, dict) and len(snap.goplus_raw) > 0
    gp_timestamp_fresh = (
        gp_age_sec is not None
        and -60.0 <= gp_age_sec <= float(max_data_age_sec)
    )

    web3_audit_ok = snap.web3_audit_status == "OK" and bool(snap.web3_audit_has_result)
    web3_holders_ok = bool(snap.web3_holders and snap.web3_holders.status == "OK")

    used_current_batch = (
        snap.fetched_at_utc == batch_fetched_at_utc
        and (not gp_http_and_schema_ok or snap.goplus_fetched_at_utc is not None)
    )

    return {
        "http_and_status": {
            "dexscreener": snap.ds_status,
            "klines_1h_http_200": kline_http_ok,
            "goplus_status": snap.goplus_status,
            "web3_audit_status": snap.web3_audit_status,
        },
        "json_schema_and_key_fields": {
            "dexscreener_ok_and_m5_present": ds_http_ok and ds_fields_present,
            "klines_1h_quality_passed": kline_passed,
            "goplus_schema_ok": gp_http_and_schema_ok,
            "goplus_key_fields_present": gp_key_fields_present,
            "web3_audit_has_result": web3_audit_ok,
            "web3_holders_present": web3_holders_ok,
        },
        "freshness": {
            "batch_fetched_at_utc": batch_fetched_at_utc,
            "snapshot_fetched_at_utc": snap.fetched_at_utc,
            "goplus_fetched_at_utc": snap.goplus_fetched_at_utc,
            "eval_now_utc": eval_now_utc,
            "snapshot_age_sec": snap_age_sec,
            "goplus_age_sec": gp_age_sec,
            "snapshot_fresh": snap_age_sec is not None and -60.0 <= snap_age_sec <= float(max_data_age_sec),
            "goplus_fresh": gp_timestamp_fresh,
        },
        "used_current_batch_data": used_current_batch,
    }


def _record_request_log(
    request_logs: List[Dict[str, Any]],
    *,
    batch_id: str,
    stage: str,
    method: str,
    endpoint: str,
    http_status: Optional[int],
    outcome: str,
    alpha_id: Optional[str] = None,
    chain_family: Optional[str] = None,
    detail: Optional[str] = None,
) -> None:
    request_logs.append({
        "batch_id": batch_id,
        "logged_at_utc": utc_now_str(),
        "stage": stage,
        "method": method,
        "endpoint": endpoint,
        "alpha_id": alpha_id,
        "chain_family": chain_family,
        "http_status": http_status,
        "outcome": outcome,
        "detail": detail,
    })


def build_audit_outputs(
    *,
    batch_id: str,
    sample_limit: int,
    samples: List[TokenSnapshot],
    assessments: List[UnifiedRiskAssessment],
    telemetry: Counter,
    request_logs: List[Dict[str, Any]],
    wash_cfg: WashTradingConfig,
    conc_cfg: ConcentrationConfig,
    rug_cfg: RugPullConfig,
    batch_fetched_at_utc: Optional[str] = None,
    tested_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds the four Step 2.3-C audit artifacts:
      - step2_3c_live_audit.json
      - step2_3c_request_log.json
      - step2_3c_sample_details.json
      - step2_3c_live_audit.md
    """
    ts = tested_at_utc or utc_now_str()
    batch_fetch_ts = batch_fetched_at_utc or (samples[0].fetched_at_utc if samples else ts)
    scoring_cfg = ScoringConfig()

    unified_counts = Counter()
    wash_counts = Counter()
    conc_counts = Counter()
    rug_counts = Counter()
    per_chain_counts = Counter()
    hard_reject_tokens: List[Dict[str, Any]] = []
    unknown_with_confirmed_risk: List[Dict[str, Any]] = []
    invalid_hard_reject_violations: List[str] = []

    summary_rows: List[Dict[str, Any]] = []
    sample_details: List[Dict[str, Any]] = []

    for snap, u in zip(samples, assessments):
        assert u.wash is not None and u.concentration is not None and u.rug is not None
        per_chain_counts[snap.chain_family] += 1
        unified_counts[u.overall_level] += 1
        wash_counts[u.wash.overall_level] += 1
        conc_counts[u.concentration.overall_level] += 1
        rug_counts[u.rug.overall_level] += 1

        if u.hard_reject:
            has_critical = any(f in CRITICAL_HARD_REJECT_FLAGS for f in u.rug.risk_flags)
            if not has_critical:
                invalid_hard_reject_violations.append(u.alpha_id)
            high_rug_signals = [
                {
                    "check_name": sig.check_name,
                    "source": sig.source,
                    "fetched_at_utc": sig.fetched_at_utc,
                    "observed_value": sig.observed_value,
                    "threshold": sig.threshold,
                    "reason": sig.reason,
                    "confidence": sig.confidence,
                }
                for sig in u.rug.signals
                if sig.level == "HIGH_RISK" and sig.confidence == "HIGH"
            ]
            hard_reject_tokens.append({
                "alpha_id": u.alpha_id,
                "symbol": u.symbol,
                "chain_family": u.chain_family,
                "critical_flags": [f for f in u.rug.risk_flags if f in CRITICAL_HARD_REJECT_FLAGS],
                "all_rug_flags": u.rug.risk_flags,
                "unified_overall_level": u.overall_level,
                "evidence_signals": high_rug_signals,
            })

        module_levels = {
            "wash": u.wash.overall_level,
            "concentration": u.concentration.overall_level,
            "rug": u.rug.overall_level,
        }
        has_unknown = "UNKNOWN" in module_levels.values()
        has_confirmed_risk = any(lv in ("HIGH_RISK", "MEDIUM_RISK") for lv in module_levels.values())
        if has_unknown and has_confirmed_risk:
            unknown_with_confirmed_risk.append({
                "alpha_id": u.alpha_id,
                "symbol": u.symbol,
                "chain_family": u.chain_family,
                "module_levels": module_levels,
                "unified_overall_level": u.overall_level,
                "missing_evidence": u.missing_evidence,
            })

        integrity = build_data_integrity_checks(
            snap,
            batch_fetched_at_utc=batch_fetch_ts,
            eval_now_utc=ts,
            max_data_age_sec=rug_cfg.max_data_age_sec,
        )

        summary_rows.append({
            "alpha_id": u.alpha_id,
            "symbol": u.symbol,
            "chain_family": u.chain_family,
            "wash_level": u.wash.overall_level,
            "concentration_level": u.concentration.overall_level,
            "rug_level": u.rug.overall_level,
            "unified_level": u.overall_level,
            "hard_reject": u.hard_reject,
            "overall_check_coverage_pct": u.overall_check_coverage_pct,
            "risk_flags": u.risk_flags,
            "missing_evidence": u.missing_evidence,
            "goplus_status": snap.goplus_status,
            "web3_audit_status": snap.web3_audit_status,
            "ds_status": snap.ds_status,
            "used_current_batch_data": integrity["used_current_batch_data"],
        })

        sample_details.append({
            "batch_id": batch_id,
            "alpha_id": snap.alpha_id,
            "symbol": snap.symbol,
            "chain_id": snap.chain_id,
            "chain_family": snap.chain_family,
            "fetched_at_utc": snap.fetched_at_utc,
            "goplus_fetched_at_utc": snap.goplus_fetched_at_utc,
            "data_integrity_checks": integrity,
            "chain_focus_fields": extract_chain_focus_fields(snap),
            "modules": {
                "step2_3a_wash": asdict(u.wash),
                "step2_3b_concentration": asdict(u.concentration),
                "step2_3c_rug": asdict(u.rug),
            },
            "unified_assessment": {
                "overall_level": u.overall_level,
                "hard_reject": u.hard_reject,
                "overall_check_coverage_pct": u.overall_check_coverage_pct,
                "risk_flags": u.risk_flags,
                "low_confidence_signals": u.low_confidence_signals,
                "missing_evidence": u.missing_evidence,
                "config_versions": u.config_versions,
                "config_hashes": u.config_hashes,
            },
        })

    live_audit_json = {
        "batch_id": batch_id,
        "tested_at_utc": ts,
        "read_only": True,
        "read_only_attestation": {
            "no_trading_permissions": True,
            "no_wallet_signing_or_secrets": True,
            "web3_audit_post_is_read_only_query": (
                "POST /bapi/defi/v1/public/wallet-direct/security/token/audit is a public "
                "read-only security lookup passing only binanceChainId, contractAddress, and requestId UUID."
            ),
        },
        "sampling_policy": {
            "sample_limit_meaning": "Total stratified sample count across all 4 chains (4-20, default 16 => 4 per chain)",
            "sample_limit": sample_limit,
            "actual_samples": len(samples),
            "per_chain_counts": dict(per_chain_counts),
        },
        "config_baselines": {
            "scoring_2_1_2_2": {"status": scoring_cfg.config_status, "version": scoring_cfg.config_version, "hash": scoring_cfg.config_hash()},
            "wash": {"status": wash_cfg.config_status, "version": wash_cfg.config_version, "hash": wash_cfg.config_hash()},
            "concentration": {"status": conc_cfg.config_status, "version": conc_cfg.config_version, "hash": conc_cfg.config_hash()},
            "rug": {"status": rug_cfg.config_status, "version": rug_cfg.config_version, "hash": rug_cfg.config_hash()},
        },
        "telemetry": dict(telemetry),
        "distributions": {
            "unified": dict(unified_counts),
            "step2_3a_wash": dict(wash_counts),
            "step2_3b_concentration": dict(conc_counts),
            "step2_3c_rug": dict(rug_counts),
        },
        "safety_checks": {
            "hard_reject_count": len(hard_reject_tokens),
            "hard_reject_tokens": hard_reject_tokens,
            "invalid_hard_reject_violations": invalid_hard_reject_violations,
            "unknown_with_confirmed_risk_preserved": unknown_with_confirmed_risk,
        },
        "tokens": summary_rows,
    }

    request_log_json = {
        "batch_id": batch_id,
        "tested_at_utc": ts,
        "read_only": True,
        "telemetry": dict(telemetry),
        "requests": request_logs,
    }

    details_json = {
        "batch_id": batch_id,
        "tested_at_utc": ts,
        "read_only": True,
        "actual_samples": len(sample_details),
        "samples": sample_details,
    }

    md_lines = [
        "# Step 2.3-C Live Read-Only Unified Risk Audit Report",
        f"- Batch ID: `{batch_id}` | Tested at: `{ts}` | Total Samples: `{len(samples)}` (Per-chain: `{dict(per_chain_counts)}`)",
        f"- Read-Only Mode: `True` (public endpoints only; `POST /security/token/audit` is a stateless read-only security query with zero keys/signing)",
        f"- Frozen & Active Baselines: Scoring `{scoring_cfg.config_version}` (`{scoring_cfg.config_hash()}`) | Wash `{wash_cfg.config_version}` (`{wash_cfg.config_hash()}`) | Concentration `{conc_cfg.config_version}` (`{conc_cfg.config_hash()}`) | Rug `{rug_cfg.config_version}` (`{rug_cfg.config_hash()}`)",
        f"- Telemetry: `{dict(telemetry)}`",
        f"- Unified Distribution: `{dict(unified_counts)}`",
        f"- Module Distributions: Wash `{dict(wash_counts)}` | Concentration `{dict(conc_counts)}` | Rug `{dict(rug_counts)}`",
        f"- Hard Reject Count: `{len(hard_reject_tokens)}` (Invalid violations: `{len(invalid_hard_reject_violations)}`)",
        f"- UNKNOWN + Confirmed Risk Preserved Count: `{len(unknown_with_confirmed_risk)}`",
        "",
        "| Symbol | Chain | Wash (2.3-A) | Concentration (2.3-B) | Rug (2.3-C) | Unified | Hard Reject | Coverage | Key Flags / Missing |",
        "|---|---|---|---|---|---|---|---:|---|",
    ]
    for r in summary_rows:
        notes = ",".join(r["risk_flags"][:3]) if r["risk_flags"] else (",".join(r["missing_evidence"][:2]) or "-")
        md_lines.append(
            f"| {r['symbol']} | {r['chain_family']} | {r['wash_level']} | {r['concentration_level']} | "
            f"{r['rug_level']} | {r['unified_level']} | {r['hard_reject']} | {r['overall_check_coverage_pct']}% | {notes} |"
        )

    return {
        "step2_3c_live_audit.json": live_audit_json,
        "step2_3c_request_log.json": request_log_json,
        "step2_3c_sample_details.json": details_json,
        "step2_3c_live_audit.md": "\n".join(md_lines) + "\n",
    }


def main() -> int:
    sample_limit = parse_sample_limit()
    batch_id = f"step2_3c_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}"
    fetched_at = utc_now_str()
    telemetry: Counter = Counter()
    request_logs: List[Dict[str, Any]] = []

    # 1. Alpha Token List (read-only)
    alpha_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    try:
        resp = requests.get(alpha_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
        telemetry["total_requests"] += 1
        sc = resp.status_code
        data = resp.json() if sc == 200 else None
    except Exception as exc:
        telemetry["other_err"] += 1
        _record_request_log(
            request_logs,
            batch_id=batch_id,
            stage="alpha_token_list",
            method="GET",
            endpoint=alpha_url,
            http_status=None,
            outcome="REQUEST_EXCEPTION",
            detail=type(exc).__name__,
        )
        print(f"FATAL: Alpha Token List exception={type(exc).__name__}")
        return 1

    if sc != 200 or not isinstance(data, dict) or data.get("code") != "000000" or not isinstance(data.get("data"), list):
        telemetry["http_429" if sc == 429 else "other_err"] += 1
        _record_request_log(
            request_logs,
            batch_id=batch_id,
            stage="alpha_token_list",
            method="GET",
            endpoint=alpha_url,
            http_status=sc,
            outcome="API_ERROR",
        )
        print(f"FATAL: Alpha Token List failed status={sc}")
        return 1

    telemetry["http_200_ok"] += 1
    _record_request_log(
        request_logs,
        batch_id=batch_id,
        stage="alpha_token_list",
        method="GET",
        endpoint=alpha_url,
        http_status=200,
        outcome="OK",
        detail=f"rows={len(data['data'])}",
    )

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

    # 2. DexScreener batch lookup (read-only)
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
        except Exception as exc:
            ds_sc, ds_data = None, None
            telemetry["other_err"] += 1
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="dexscreener_batch",
                method="GET",
                endpoint=f"https://api.dexscreener.com/tokens/v1/{ds_chain}/<batch>",
                http_status=None,
                outcome="REQUEST_EXCEPTION",
                chain_family=grp[0].chain_family,
                detail=type(exc).__name__,
            )
            batch_ok = False
        else:
            batch_ok = ds_sc == 200 and isinstance(ds_data, list)
            if batch_ok:
                telemetry["http_200_ok"] += 1
            elif ds_sc == 429:
                telemetry["http_429"] += 1
            else:
                telemetry["other_err"] += 1
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="dexscreener_batch",
                method="GET",
                endpoint=f"https://api.dexscreener.com/tokens/v1/{ds_chain}/<batch>",
                http_status=ds_sc,
                outcome="OK" if batch_ok else "HTTP_OR_SCHEMA_ERROR",
                chain_family=grp[0].chain_family,
                detail=f"tokens={len(addrs)}",
            )

        grouped_pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if batch_ok and isinstance(ds_data, list):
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
        time.sleep(0.30)

    # 3. Per-token 1h K-lines + Web3 Dynamic + Web3 Audit + GoPlus (read-only)
    d_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
    a_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/security/token/audit"

    for s in samples:
        # 3a. 1h K-lines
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
        _record_request_log(
            request_logs,
            batch_id=batch_id,
            stage="alpha_klines_1h",
            method="GET",
            endpoint="https://www.binance.com/bapi/defi/v1/public/alpha-trade/klines",
            http_status=meta.http_status,
            outcome="OK" if meta.quality_passed else "QUALITY_OR_FETCH_ISSUE",
            alpha_id=s.alpha_id,
            chain_family=s.chain_family,
            detail=f"quote={meta.final_quote},candles={len(rows)}",
        )
        time.sleep(0.20)

        # 3b. Web3 Dynamic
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
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="web3_dynamic",
                method="GET",
                endpoint=d_url,
                http_status=dr.status_code,
                outcome="OK" if d_obj is not None else "NO_DATA",
                alpha_id=s.alpha_id,
                chain_family=s.chain_family,
            )
        except Exception as exc:
            d_obj = None
            telemetry["other_err"] += 1
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="web3_dynamic",
                method="GET",
                endpoint=d_url,
                http_status=None,
                outcome="REQUEST_EXCEPTION",
                alpha_id=s.alpha_id,
                chain_family=s.chain_family,
                detail=type(exc).__name__,
            )

        now_s = utc_now_str()
        if d_obj:
            hv = to_nonneg_int(d_obj.get("holders"))
            sm = to_nonneg_int(d_obj.get("smartMoneyHolders"))
            dv = to_float(d_obj.get("devHoldingPercent"))
            s.web3_holders = FieldProvenance(hv, "binance_web3.holders", "OK" if hv is not None and hv > 0 else "MISSING_NA", now_s)
            s.web3_smart_money_holders = FieldProvenance(sm, "binance_web3.smartMoneyHolders", "OK" if sm is not None else "MISSING_NA", now_s)
            s.web3_dev_holding_pct = FieldProvenance(dv, "binance_web3.devHoldingPercent", "OK" if dv is not None and 0.0 <= dv <= 100.0 else "MISSING_NA", now_s)
        time.sleep(0.20)

        # 3c. Web3 Audit (read-only security audit)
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
            elif ar.status_code == 429:
                telemetry["http_429"] += 1
            else:
                telemetry["other_err"] += 1
            aj = ar.json() if ar.status_code == 200 else None
            a_obj = aj.get("data") if isinstance(aj, dict) and aj.get("code") == "000000" and isinstance(aj.get("data"), dict) else None
            if a_obj is not None:
                has_res = a_obj.get("hasResult") is True and a_obj.get("isSupported") is True
                s.web3_audit_has_result = has_res
                s.web3_audit_status = "OK" if has_res else "NO_RESULT"
                s.web3_audit_risk_level = to_nonneg_int(a_obj.get("riskLevel"))
            else:
                s.web3_audit_status = "API_ERROR"
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="web3_audit",
                method="POST",
                endpoint=a_url,
                http_status=ar.status_code,
                outcome=s.web3_audit_status,
                alpha_id=s.alpha_id,
                chain_family=s.chain_family,
            )
        except Exception as exc:
            s.web3_audit_status = "API_ERROR"
            telemetry["other_err"] += 1
            _record_request_log(
                request_logs,
                batch_id=batch_id,
                stage="web3_audit",
                method="POST",
                endpoint=a_url,
                http_status=None,
                outcome="REQUEST_EXCEPTION",
                alpha_id=s.alpha_id,
                chain_family=s.chain_family,
                detail=type(exc).__name__,
            )
        time.sleep(0.20)

        # 3d. GoPlus (clear prior payload/timestamp before fetching)
        s.goplus_raw = {}
        s.goplus_fetched_at_utc = None
        if s.chain_id in EVM_CHAIN_IDS:
            gp_url = f"https://api.gopluslabs.io/api/v1/token_security/{s.chain_id}"
            gp_params = {"contract_addresses": s.contract_address}
        elif s.chain_id in SOL_CHAIN_IDS:
            gp_url = "https://api.gopluslabs.io/api/v1/solana/token_security"
            gp_params = {"contract_addresses": s.contract_address}
        else:
            s.goplus_status = "UNSUPPORTED_CHAIN"
            gp_url = ""
            gp_params = {}

        if gp_url:
            try:
                gr = requests.get(gp_url, headers=HEADERS_DEFAULT, params=gp_params, timeout=TIMEOUT_SEC)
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
                        if s.chain_id in EVM_CHAIN_IDS:
                            lower_map = {str(k).lower(): v for k, v in gj["result"].items()}
                            entry = lower_map.get(s.contract_address.lower())
                        else:
                            entry = gj["result"].get(s.contract_address)
                        if not isinstance(entry, dict) or not entry:
                            s.goplus_status = "NO_MATCHING_CONTRACT"
                        else:
                            s.goplus_raw = entry
                            s.goplus_fetched_at_utc = utc_now_str()
                            gp_ok, _ = validate_goplus_structure(s.chain_id, entry)
                            s.goplus_status = "OK" if gp_ok else "INCOMPLETE"
                _record_request_log(
                    request_logs,
                    batch_id=batch_id,
                    stage="goplus_security",
                    method="GET",
                    endpoint=gp_url,
                    http_status=gr.status_code,
                    outcome=s.goplus_status,
                    alpha_id=s.alpha_id,
                    chain_family=s.chain_family,
                )
            except Exception as exc:
                s.goplus_status = "HTTP_ERROR"
                telemetry["other_err"] += 1
                _record_request_log(
                    request_logs,
                    batch_id=batch_id,
                    stage="goplus_security",
                    method="GET",
                    endpoint=gp_url,
                    http_status=None,
                    outcome="REQUEST_EXCEPTION",
                    alpha_id=s.alpha_id,
                    chain_family=s.chain_family,
                    detail=type(exc).__name__,
                )
            time.sleep(0.35)

    # 4. Run Unified Step 2.3 Risk Assessment
    wash_cfg = WashTradingConfig()
    conc_cfg = ConcentrationConfig()
    rug_cfg = RugPullConfig()
    eval_now = utc_now_str()

    assessments = [
        assess_unified_risk(
            s,
            wash_config=wash_cfg,
            concentration_config=conc_cfg,
            rug_config=rug_cfg,
            now_utc=eval_now,
        )
        for s in samples
    ]

    artifacts = build_audit_outputs(
        batch_id=batch_id,
        sample_limit=sample_limit,
        samples=samples,
        assessments=assessments,
        telemetry=telemetry,
        request_logs=request_logs,
        wash_cfg=wash_cfg,
        conc_cfg=conc_cfg,
        rug_cfg=rug_cfg,
        batch_fetched_at_utc=fetched_at,
        tested_at_utc=eval_now,
    )

    for filename, content in artifacts.items():
        with open(filename, "w", encoding="utf-8") as f:
            if isinstance(content, str):
                f.write(content)
            else:
                json.dump(content, f, ensure_ascii=False, indent=2)

    print(
        f"STEP 2.3-C LIVE AUDIT COMPLETE: batch_id={batch_id} "
        f"samples={len(samples)} telemetry={dict(telemetry)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
