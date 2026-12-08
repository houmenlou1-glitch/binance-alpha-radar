from __future__ import annotations

from typing import List, Optional

from .ingestion import MAX_ALLOWED_GAP_RATE, to_float, to_nonneg_int, validate_goplus_structure
from .models import DataQualityReport, FieldProvenance, KlineFetchMeta, TokenSnapshot


def is_kline_meta_and_data_valid(meta: Optional[KlineFetchMeta], candles: List[List[object]]) -> bool:
    """Secondary verification shared by quality.py and scoring.py."""
    if not meta or not meta.quality_passed:
        return False
    if meta.candles_count != len(candles):
        return False
    if meta.candles_count < meta.min_candles_required or len(candles) < meta.min_candles_required:
        return False
    qd = meta.quality_detail or {}
    if not qd or qd.get("count") != len(candles):
        return False
    gr = to_float(qd.get("gap_rate"))
    if gr is None or gr < 0:
        return False
    return bool(
        qd.get("valid_list") is True
        and qd.get("min_candles_ok") is True
        and qd.get("numeric_ok") is True
        and qd.get("ts_ms_ok") is True
        and qd.get("aligned_ok") is True
        and qd.get("monotonic_ok") is True
        and qd.get("close_time_ok") is True
        and qd.get("closed_candles_only") is True
        and qd.get("fresh") is True
        and gr <= MAX_ALLOWED_GAP_RATE
    )


def _is_pos_float_ok(prov: Optional[FieldProvenance]) -> bool:
    if not prov or prov.status != "OK":
        return False
    v = to_float(prov.value)
    return v is not None and v > 0


def _is_nonneg_float_ok(prov: Optional[FieldProvenance]) -> bool:
    if not prov or prov.status != "OK":
        return False
    v = to_float(prov.value)
    return v is not None and v >= 0


def _is_nonneg_int_ok(prov: Optional[FieldProvenance], min_val: int = 0) -> bool:
    if not prov or prov.status != "OK":
        return False
    v = to_nonneg_int(prov.value)
    return v is not None and v >= min_val


def assess_data_quality(snap: TokenSnapshot) -> DataQualityReport:
    """
    Compute independent data_confidence (0-100) with defensive value checks,
    K-line count/close_time/gap consistency, DS 5m & pool validation, and GoPlus granularity.
    """
    req_missing: List[str] = []
    opt_missing: List[str] = []
    rate_limited_sources: List[str] = []
    anomalies: List[str] = []

    core_checks = [
        ("alpha.price", _is_pos_float_ok(snap.price)),
        ("alpha.volume24h", _is_nonneg_float_ok(snap.volume24h)),
        ("alpha.liquidity", _is_pos_float_ok(snap.alpha_liquidity)),
        ("alpha.holders", _is_nonneg_int_ok(snap.alpha_holders, min_val=0)),
        ("alpha.marketCap", _is_pos_float_ok(snap.market_cap)),
        ("web3.holders", _is_nonneg_int_ok(snap.web3_holders, min_val=1)),
        ("web3.smartMoneyHolders", _is_nonneg_int_ok(snap.web3_smart_money_holders, min_val=0)),
        ("web3.audit", snap.web3_audit_status == "OK" and snap.web3_audit_has_result is True),
    ]
    req_present = sum(1 for _, ok in core_checks if ok)
    for name, ok in core_checks:
        if not ok:
            req_missing.append(name)
    core_pts = (req_present / len(core_checks)) * 40.0

    intervals = ("5m", "15m", "1h", "4h")
    k_passed = 0
    qv_flags: List[bool] = []
    for iv in intervals:
        meta = snap.kline_meta.get(iv)
        candles = snap.klines.get(iv, [])
        if is_kline_meta_and_data_valid(meta, candles):
            k_passed += 1
            qv_flags.append(bool((meta.quality_detail or {}).get("quote_volume_complete")))
        elif meta and meta.candles_count > 0 and meta.candles_count < meta.min_candles_required:
            anomalies.append(f"klines.{iv}_insufficient_candles({meta.candles_count}<{meta.min_candles_required})")
            req_missing.append(f"klines.{iv}")
        else:
            req_missing.append(f"klines.{iv}")
            if meta and (meta.http_status == 429 or meta.first_http_status == 429):
                rate_limited_sources.append(f"binance_alpha.klines.{iv}")
    kline_pts = (k_passed / len(intervals)) * 30.0
    quote_vol_complete: Optional[bool] = (len(qv_flags) == len(intervals) and all(qv_flags))

    liq_consistent: Optional[bool] = None
    ds_pts = 0.0
    ds_5m_status = snap.ds_volume_m5.status if snap.ds_volume_m5 is not None else (
        snap.ds_status if snap.ds_status in ("API_ERROR", "RATE_LIMITED_429") else "MISSING_NA"
    )

    if snap.ds_status == "OK":
        ds_pts += 6.0
        if snap.bsc_small_pool_anomalous:
            liq_consistent = False
            anomalies.append(f"bsc_ds_small_pool_ratio={snap.ds_vs_alpha_liq_ratio}")
        elif snap.ds_vs_alpha_liq_ratio is not None:
            liq_consistent = 0.25 <= snap.ds_vs_alpha_liq_ratio <= 4.0
            if liq_consistent:
                ds_pts += 7.0
            else:
                anomalies.append(f"liq_divergence_ratio={snap.ds_vs_alpha_liq_ratio}")
        else:
            req_missing.append("dexscreener.liquidity_cross_check")

        if ds_5m_status in ("OK", "ZERO_ACTIVITY"):
            ds_pts += 7.0
        elif ds_5m_status == "RATE_LIMITED_429":
            rate_limited_sources.append("dexscreener.volume_m5")
            req_missing.append("dexscreener.volume_m5")
        else:
            req_missing.append("dexscreener.volume_m5")
    elif snap.ds_status == "RATE_LIMITED_429":
        rate_limited_sources.append("dexscreener")
        req_missing.extend(["dexscreener.pool", "dexscreener.volume_m5"])
    else:
        if snap.ds_status == "INVALID_POOL":
            anomalies.append("dexscreener_invalid_pool_structure")
        req_missing.extend(["dexscreener.pool", "dexscreener.volume_m5"])

    gp_pts = 0.0
    gp_complete: Optional[bool] = None
    if snap.goplus_status in ("OK", "INCOMPLETE"):
        gp_ok, gp_missing = validate_goplus_structure(snap.chain_id, snap.goplus_raw)
        if any(m.startswith("unsupported_chain:") for m in gp_missing):
            gp_pts = 0.0
            gp_complete = False
            anomalies.append(f"goplus_unsupported_chain:{snap.chain_id}")
            req_missing.append("goplus.unsupported_chain")
        else:
            gp_complete = gp_ok and snap.goplus_status == "OK"
            if gp_complete:
                gp_pts = 10.0
            elif snap.goplus_status == "OK":
                gp_pts = 0.0
                anomalies.append("goplus_ok_status_with_invalid_structure")
                for k in gp_missing:
                    req_missing.append(f"goplus.{k}")
            elif gp_ok and snap.goplus_status == "INCOMPLETE":
                gp_pts = 4.0
                anomalies.append("goplus_status_incomplete_despite_complete_fields")
                req_missing.append("goplus.status_inconsistent")
            elif snap.goplus_raw:
                gp_pts = 4.0
                for k in gp_missing:
                    req_missing.append(f"goplus.{k}")
            else:
                gp_pts = 0.0
                req_missing.append("goplus.empty_response")
    elif snap.goplus_status == "RATE_LIMITED_429":
        rate_limited_sources.append("goplus")
        req_missing.append("goplus.security")
    elif snap.goplus_status == "UNSUPPORTED_CHAIN":
        anomalies.append(f"goplus_unsupported_chain:{snap.chain_id}")
        req_missing.append("goplus.unsupported_chain")
    else:
        req_missing.append("goplus.security")

    if snap.web3_dev_holding_pct is None or snap.web3_dev_holding_pct.status != "OK":
        opt_missing.append("web3.devHoldingPercent")
    else:
        dv = to_float(snap.web3_dev_holding_pct.value)
        if dv is None or dv < 0.0 or dv > 100.0:
            opt_missing.append("web3.devHoldingPercent(invalid_range)")
    if snap.narrative_score_input is None or snap.narrative_score_input.status != "OK":
        opt_missing.append("narrative")

    confidence = round(min(100.0, max(0.0, core_pts + kline_pts + ds_pts + gp_pts)), 2)

    return DataQualityReport(
        data_confidence=confidence,
        required_fields_present=req_present,
        required_fields_total=len(core_checks),
        kline_intervals_passed=k_passed,
        kline_intervals_total=len(intervals),
        liquidity_cross_consistent=liq_consistent,
        ds_activity_5m_status=ds_5m_status,
        goplus_fields_complete=gp_complete,
        quote_volume_complete=quote_vol_complete,
        required_missing_fields=req_missing,
        optional_missing_fields=opt_missing,
        missing_fields=req_missing + opt_missing,
        rate_limited_sources=rate_limited_sources,
        anomalies=anomalies,
    )
