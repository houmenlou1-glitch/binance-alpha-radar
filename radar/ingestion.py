from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from .models import FieldProvenance, KlineFetchMeta, TokenSnapshot

TIMEOUT_SEC = 15
MAX_CLOCK_SKEW_MS = 60_000
MAX_ALLOWED_GAP_RATE = 0.05
MIN_KLINES_BY_INTERVAL = {"5m": 6, "15m": 6, "1h": 6, "4h": 6}

HEADERS_DEFAULT = {
    "User-Agent": "binance-alpha-radar/2.2",
    "Accept": "application/json",
}

HEADERS_BINANCE_WEB3 = {
    "User-Agent": "binance-web3/1.4 (Skill)",
    "Accept": "application/json",
    "Accept-Encoding": "identity",
    "Content-Type": "application/json",
    "source": "agent",
}

CHAIN_FAMILY_MAP = {
    "56": "BSC",
    "CT_501": "Solana",
    "501": "Solana",
    "8453": "Base",
    "1": "Ethereum",
}
EVM_CHAIN_IDS = {"1", "56", "8453"}
SOL_CHAIN_IDS = {"CT_501", "501"}
DS_CHAIN_MAP = {"1": "ethereum", "56": "bsc", "8453": "base", "CT_501": "solana", "501": "solana"}
INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

BSC_SMALL_POOL_RATIO_THRESHOLD = 0.20

SOLANA_REQUIRED_SECURITY_KEYS = (
    "holder_count",
    "mintable",
    "freezable",
    "closable",
    "non_transferable",
)


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def is_flag_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    if isinstance(val, float):
        return math.isfinite(val) and val != 0.0
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return False


def is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and val.strip() != "" and val.strip().lower() != "none"


def to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        val = val.strip()
        if not val:
            return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, OverflowError):
        return None


def to_nonneg_int(val: Any) -> Optional[int]:
    if val is None or val == "" or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val >= 0 and val.is_integer() else None
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def is_valid_goplus_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int) and not isinstance(val, bool):
        return val in (0, 1)
    if isinstance(val, str):
        return val.strip().lower() in ("0", "1", "true", "false")
    return False


def parse_strict_int_ts(val: Any) -> Optional[int]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def normalize_alpha_pair(alpha_id: str, quote: str = "USDT") -> str:
    """Strip any existing USDT/USDC suffix before appending the requested quote."""
    symbol = str(alpha_id).strip().upper()
    if not symbol.startswith("ALPHA_"):
        symbol = f"ALPHA_{symbol}"
    for existing_q in ("USDT", "USDC"):
        if symbol.endswith(existing_q):
            symbol = symbol[: -len(existing_q)]
            break
    return f"{symbol}{quote.strip().upper()}"


def validate_goplus_structure(chain_id: str, raw_entry: Any) -> Tuple[bool, List[str]]:
    """
    Validate GoPlus basic security fields separately for EVM vs Solana native schemas.
    HTTP 200 alone never guarantees field completeness.
    """
    if not isinstance(raw_entry, dict) or len(raw_entry) == 0:
        return False, ["goplus_empty_entry"]

    missing: List[str] = []
    cid = str(chain_id).strip()
    if cid in EVM_CHAIN_IDS:
        if not is_valid_goplus_bool(raw_entry.get("is_honeypot")):
            missing.append("is_honeypot")
        if to_nonneg_int(raw_entry.get("holder_count")) is None:
            missing.append("holder_count")
        return len(missing) == 0, missing

    if cid in SOL_CHAIN_IDS:
        if to_nonneg_int(raw_entry.get("holder_count")) is None:
            missing.append("holder_count")
        for key in ("mintable", "freezable", "closable"):
            val = raw_entry.get(key)
            if not isinstance(val, dict) or not is_valid_goplus_bool(val.get("status")):
                missing.append(key)
        nt_val = raw_entry.get("non_transferable")
        nt_ok = is_valid_goplus_bool(nt_val) or (
            isinstance(nt_val, dict) and is_valid_goplus_bool(nt_val.get("status"))
        )
        if not nt_ok:
            missing.append("non_transferable")
        return len(missing) == 0, missing

    return False, [f"unsupported_chain:{cid}"]


def validate_klines(
    candles: Any,
    expected_interval_ms: int,
    now_ms: Optional[int] = None,
    min_candles: int = 6,
) -> Dict[str, Any]:
    if isinstance(expected_interval_ms, bool) or not isinstance(expected_interval_ms, int) or expected_interval_ms <= 0:
        raise ValueError(f"expected_interval_ms must be a positive int, got {expected_interval_ms!r}")
    if isinstance(min_candles, bool) or not isinstance(min_candles, int) or min_candles <= 0:
        raise ValueError(f"min_candles must be a positive int, got {min_candles!r}")
    if now_ms is not None:
        if isinstance(now_ms, bool) or not isinstance(now_ms, int) or now_ms <= 0:
            raise ValueError(f"now_ms must be a positive int timestamp, got {now_ms!r}")
    else:
        now_ms = int(time.time() * 1000)

    if not isinstance(candles, list) or len(candles) == 0:
        return {
            "valid_list": isinstance(candles, list),
            "count": 0,
            "min_candles_required": min_candles,
            "min_candles_ok": False,
            "numeric_ok": False,
            "quote_volume_complete": False,
            "ts_ms_ok": False,
            "aligned_ok": False,
            "monotonic_ok": False,
            "close_time_ok": False,
            "closed_candles_only": False,
            "fresh": False,
            "gap_pairs": 0,
            "missing_candles": 0,
            "expected_candles": 0,
            "non_monotonic_pairs": 0,
            "non_multiple_interval_pairs": 0,
            "invalid_timestamp_pairs": 0,
            "valid_adjacent_pairs": 0,
            "gap_rate": None,
        }

    prev_ts: Optional[int] = None
    numeric_ok = True
    quote_volume_complete = True
    ts_ms_ok = True
    aligned_ok = True
    monotonic_ok = True
    close_time_ok = True
    closed_candles_only = True
    all_ts_valid = True
    gap_pairs = 0
    missing_candles = 0
    non_monotonic_pairs = 0
    non_multiple_interval_pairs = 0
    invalid_timestamp_pairs = 0
    valid_adjacent_pairs = 0
    last_ts: Optional[int] = None

    for idx, row in enumerate(candles):
        if not isinstance(row, list) or len(row) < 6:
            numeric_ok = False
            quote_volume_complete = False
            ts_ms_ok = False
            aligned_ok = False
            monotonic_ok = False
            close_time_ok = False
            closed_candles_only = False
            all_ts_valid = False
            if idx > 0:
                invalid_timestamp_pairs += 1
            prev_ts = None
            continue

        ts = parse_strict_int_ts(row[0])
        o, h, l, c, v = (to_float(row[i]) for i in range(1, 6))
        if None in (o, h, l, c, v) or o <= 0 or h <= 0 or l <= 0 or c <= 0 or v < 0:
            numeric_ok = False
        elif h < max(o, c) or l > min(o, c):
            numeric_ok = False

        if len(row) > 7 and row[7] is not None:
            qv = to_float(row[7])
            if qv is None or qv < 0:
                numeric_ok = False
                quote_volume_complete = False
        else:
            quote_volume_complete = False

        # Strict Binance close_time: close_time == open_time + interval_ms - 1 and close_time < now_ms
        if len(row) >= 7:
            close_ts = parse_strict_int_ts(row[6])
            if close_ts is None or ts is None or close_ts != (ts + expected_interval_ms - 1):
                close_time_ok = False
                closed_candles_only = False
            elif close_ts >= now_ms:
                closed_candles_only = False
        else:
            close_time_ok = False
            closed_candles_only = False

        if ts is not None:
            if ts < 1_500_000_000_000 or ts > (now_ms + MAX_CLOCK_SKEW_MS):
                ts_ms_ok = False
            if ts % expected_interval_ms != 0:
                aligned_ok = False
            if idx > 0:
                if prev_ts is not None:
                    valid_adjacent_pairs += 1
                    delta = ts - prev_ts
                    if delta <= 0:
                        monotonic_ok = False
                        non_monotonic_pairs += 1
                    elif delta % expected_interval_ms != 0:
                        aligned_ok = False
                        non_multiple_interval_pairs += 1
                    elif delta > expected_interval_ms:
                        gap_pairs += 1
                        missing_candles += (delta // expected_interval_ms) - 1
                else:
                    invalid_timestamp_pairs += 1
            prev_ts = ts
            last_ts = ts
        else:
            ts_ms_ok = False
            aligned_ok = False
            all_ts_valid = False
            if idx > 0:
                invalid_timestamp_pairs += 1
            prev_ts = None

    monotonic_ok = monotonic_ok and all_ts_valid
    min_candles_ok = len(candles) >= min_candles
    expected_candles = len(candles) + missing_candles

    # Uncomputable gap_rate when sequence has duplicate/backward/non-multiple/invalid timestamps
    if non_monotonic_pairs > 0 or non_multiple_interval_pairs > 0 or invalid_timestamp_pairs > 0 or not all_ts_valid:
        gap_rate: Optional[float] = None
    else:
        gap_rate = (missing_candles / expected_candles) if expected_candles > 0 else 0.0

    # Note: "fresh" is evaluated against the latest candle's open_time (last_ts), not close_time.
    age_ms = (now_ms - last_ts) if last_ts is not None else None
    fresh = (
        ts_ms_ok
        and all_ts_valid
        and age_ms is not None
        and -MAX_CLOCK_SKEW_MS <= age_ms <= expected_interval_ms * 3
    )
    return {
        "valid_list": True,
        "count": len(candles),
        "min_candles_required": min_candles,
        "min_candles_ok": min_candles_ok,
        "numeric_ok": numeric_ok,
        "quote_volume_complete": quote_volume_complete,
        "ts_ms_ok": ts_ms_ok,
        "aligned_ok": aligned_ok,
        "monotonic_ok": monotonic_ok,
        "close_time_ok": close_time_ok,
        "closed_candles_only": closed_candles_only,
        "fresh": fresh,
        "gap_pairs": gap_pairs,
        "missing_candles": missing_candles,
        "expected_candles": expected_candles,
        "non_monotonic_pairs": non_monotonic_pairs,
        "non_multiple_interval_pairs": non_multiple_interval_pairs,
        "invalid_timestamp_pairs": invalid_timestamp_pairs,
        "valid_adjacent_pairs": valid_adjacent_pairs,
        "gap_rate": gap_rate,
    }


def _default_http_get(url: str, headers: Dict[str, str], params: Optional[Dict[str, Any]] = None) -> Tuple[Optional[int], Optional[Any]]:
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=TIMEOUT_SEC)
        try:
            data = resp.json()
        except Exception:
            data = None
        return resp.status_code, data
    except requests.RequestException:
        return None, None


def _is_kline_quality_ok(q_res: Dict[str, Any]) -> bool:
    gr = to_float(q_res.get("gap_rate"))
    if gr is None or gr < 0:
        return False
    return bool(
        q_res.get("valid_list")
        and q_res.get("min_candles_ok")
        and q_res.get("numeric_ok")
        and q_res.get("ts_ms_ok")
        and q_res.get("aligned_ok")
        and q_res.get("monotonic_ok")
        and q_res.get("close_time_ok")
        and q_res.get("closed_candles_only")
        and q_res.get("fresh")
        and gr <= MAX_ALLOWED_GAP_RATE
    )


def _trim_trailing_unclosed_candle(candles: List[List[Any]], now_ms: int) -> Tuple[List[List[Any]], bool]:
    """Drop only the single currently-forming trailing candle (close_time >= now_ms) when >=2 candles exist."""
    if len(candles) >= 2 and isinstance(candles[-1], list) and len(candles[-1]) >= 7:
        last_close = parse_strict_int_ts(candles[-1][6])
        if last_close is not None and last_close >= now_ms:
            return candles[:-1], True
    return candles, False


def fetch_alpha_klines_with_fallback(
    alpha_id: str,
    interval: str,
    limit: int = 100,
    http_get=_default_http_get,
    now_ms: Optional[int] = None,
    min_candles: Optional[int] = None,
) -> Tuple[List[List[Any]], KlineFetchMeta]:
    """
    Fetch Binance Alpha K-lines with frozen USDT -> USDC fallback rule.
    Records both first request status/code and final status/code.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > 1000:
        raise ValueError(f"limit must be an int in [1, 1000], got {limit!r}")
    req_min = min_candles if min_candles is not None else MIN_KLINES_BY_INTERVAL[interval]
    if isinstance(req_min, bool) or not isinstance(req_min, int) or req_min <= 0:
        raise ValueError(f"min_candles must be a positive int, got {req_min!r}")

    if now_ms is not None:
        if isinstance(now_ms, bool) or not isinstance(now_ms, int) or now_ms <= 0:
            raise ValueError(f"now_ms must be a positive int timestamp, got {now_ms!r}")
    req_now = now_ms if now_ms is not None else int(time.time() * 1000)
    k_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/klines"
    usdt_sym = normalize_alpha_pair(alpha_id, "USDT")
    sc1, data1 = http_get(k_url, HEADERS_DEFAULT, {"symbol": usdt_sym, "interval": interval, "limit": limit})

    code1 = str(data1.get("code")) if isinstance(data1, dict) and data1.get("code") is not None else None
    msg1 = data1.get("message") if isinstance(data1, dict) else None
    list1 = data1.get("data") if isinstance(data1, dict) and code1 == "000000" and isinstance(data1.get("data"), list) else None

    if sc1 == 200 and list1 is not None and len(list1) > 0:
        closed_list1, trimmed1 = _trim_trailing_unclosed_candle(list1, req_now)
        q_res = validate_klines(closed_list1, INTERVAL_MS[interval], now_ms=req_now, min_candles=req_min)
        q_res["trimmed_unclosed_tail"] = trimmed1
        return closed_list1, KlineFetchMeta(
            interval=interval,
            requested_quote="USDT",
            fallback_triggered=False,
            fallback_reason=None,
            final_quote="USDT",
            fallback_attempts=0,
            quality_passed=_is_kline_quality_ok(q_res),
            http_status=sc1,
            api_code=code1,
            first_http_status=sc1,
            first_api_code=code1,
            candles_count=len(closed_list1),
            min_candles_required=req_min,
            quality_detail=q_res,
        )

    should_fallback = (
        sc1 == 200 and (code1 in ("-1121", "-1000") or (list1 is not None and len(list1) == 0))
    )
    if not should_fallback:
        reason = f"HTTP_{sc1}" if sc1 != 200 else f"code={code1}: {msg1}"
        return [], KlineFetchMeta(
            interval=interval,
            requested_quote="USDT",
            fallback_triggered=False,
            fallback_reason=reason,
            final_quote=None,
            fallback_attempts=0,
            quality_passed=False,
            http_status=sc1,
            api_code=code1,
            first_http_status=sc1,
            first_api_code=code1,
            candles_count=0,
            min_candles_required=req_min,
            quality_detail={},
        )

    usdt_reason = f"code={code1}: {msg1}" if code1 in ("-1121", "-1000") else "empty_usdt_list"
    usdc_sym = normalize_alpha_pair(alpha_id, "USDC")
    sc2, data2 = http_get(k_url, HEADERS_DEFAULT, {"symbol": usdc_sym, "interval": interval, "limit": limit})

    code2 = str(data2.get("code")) if isinstance(data2, dict) and data2.get("code") is not None else None
    msg2 = data2.get("message") if isinstance(data2, dict) else None
    list2 = data2.get("data") if isinstance(data2, dict) and code2 == "000000" and isinstance(data2.get("data"), list) else None
    if sc2 == 200 and list2 is not None and len(list2) > 0:
        closed_list2, trimmed2 = _trim_trailing_unclosed_candle(list2, req_now)
        q_res2 = validate_klines(closed_list2, INTERVAL_MS[interval], now_ms=req_now, min_candles=req_min)
        q_res2["trimmed_unclosed_tail"] = trimmed2
        return closed_list2, KlineFetchMeta(
            interval=interval,
            requested_quote="USDT",
            fallback_triggered=True,
            fallback_reason=usdt_reason,
            final_quote="USDC",
            fallback_attempts=1,
            quality_passed=_is_kline_quality_ok(q_res2),
            http_status=sc2,
            api_code=code2,
            first_http_status=sc1,
            first_api_code=code1,
            candles_count=len(closed_list2),
            min_candles_required=req_min,
            quality_detail=q_res2,
        )

    usdc_err = f"HTTP_{sc2}" if sc2 != 200 else (f"code={code2}: {msg2}" if code2 != "000000" else "empty_usdc_list")
    return [], KlineFetchMeta(
        interval=interval,
        requested_quote="USDT",
        fallback_triggered=True,
        fallback_reason=f"{usdt_reason} -> fallback_failed({usdc_err})",
        final_quote=None,
        fallback_attempts=1,
        quality_passed=False,
        http_status=sc2,
        api_code=code2,
        first_http_status=sc1,
        first_api_code=code1,
        candles_count=0,
        min_candles_required=req_min,
        quality_detail={},
    )


def apply_dexscreener_pool_to_snapshot(
    snap: TokenSnapshot,
    best_pool: Optional[Dict[str, Any]],
    batch_ok: bool,
    fetched_at: str,
    http_status: Optional[int] = None,
) -> None:
    """
    Reconcile DexScreener pool fields onto TokenSnapshot.
    - Rejects empty dict `{}` or pools missing pairAddress/matching baseToken as INVALID_POOL.
    - Requires snap.alpha_liquidity.status == "OK" before using Alpha liquidity.
    - Separates txns.m5=(0,0) + missing volume.m5 (ZERO_ACTIVITY) from MISSING_NA / API_ERROR / RATE_LIMITED_429.
    """
    snap.ds_fetched_at_utc = fetched_at
    alpha_liq = to_float(snap.alpha_liquidity.value) if snap.alpha_liquidity.status == "OK" else None

    if not batch_ok:
        err_status = "RATE_LIMITED_429" if http_status == 429 else "API_ERROR"
        snap.ds_status = err_status
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", err_status, fetched_at)
        snap.effective_liquidity = snap.alpha_liquidity
        return

    if best_pool is None:
        snap.ds_status = "NO_POOL"
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at)
        snap.effective_liquidity = snap.alpha_liquidity
        return

    if not isinstance(best_pool, dict) or not is_nonempty_str(best_pool.get("pairAddress")):
        snap.ds_status = "INVALID_POOL"
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at)
        snap.effective_liquidity = snap.alpha_liquidity
        return

    expected_chain = DS_CHAIN_MAP.get(str(snap.chain_id).strip())
    pool_chain = best_pool.get("chainId")
    if not expected_chain or not isinstance(pool_chain, str) or not pool_chain.strip() or pool_chain.strip().lower() != expected_chain:
        snap.ds_status = "INVALID_POOL"
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at)
        snap.effective_liquidity = snap.alpha_liquidity
        return

    bt = best_pool.get("baseToken")
    qt = best_pool.get("quoteToken")
    if snap.chain_family == "Solana":
        target_addr = snap.contract_address.strip()
        bt_addr = bt.get("address").strip() if isinstance(bt, dict) and is_nonempty_str(bt.get("address")) else None
        qt_addr = qt.get("address").strip() if isinstance(qt, dict) and is_nonempty_str(qt.get("address")) else None
    else:
        target_addr = snap.contract_address.strip().lower()
        bt_addr = bt.get("address").strip().lower() if isinstance(bt, dict) and is_nonempty_str(bt.get("address")) else None
        qt_addr = qt.get("address").strip().lower() if isinstance(qt, dict) and is_nonempty_str(qt.get("address")) else None
    if bt_addr != target_addr and qt_addr != target_addr:
        snap.ds_status = "INVALID_POOL"
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at)
        snap.effective_liquidity = snap.alpha_liquidity
        return

    snap.ds_status = "OK"
    snap.ds_pool_address = best_pool["pairAddress"].strip()

    liq_v = to_float((best_pool.get("liquidity") or {}).get("usd")) if isinstance(best_pool.get("liquidity"), dict) else None
    if liq_v is not None and liq_v > 0:
        snap.ds_liquidity_usd = FieldProvenance(liq_v, "dexscreener.liquidity.usd", "OK", fetched_at)
    else:
        snap.ds_liquidity_usd = FieldProvenance(None, "dexscreener.liquidity.usd", "MISSING_NA", fetched_at)
        liq_v = None

    txns_m5 = (best_pool.get("txns") or {}).get("m5") if isinstance(best_pool.get("txns"), dict) else {}
    buys = to_nonneg_int(txns_m5.get("buys")) if isinstance(txns_m5, dict) else None
    sells = to_nonneg_int(txns_m5.get("sells")) if isinstance(txns_m5, dict) else None
    snap.ds_txns_m5_buys = buys
    snap.ds_txns_m5_sells = sells

    vol_dict = best_pool.get("volume") if isinstance(best_pool.get("volume"), dict) else {}
    raw_m5 = vol_dict.get("m5")
    m5_present = "m5" in vol_dict and raw_m5 is not None and (not isinstance(raw_m5, str) or raw_m5.strip() != "")
    vol_m5 = to_float(raw_m5)
    if m5_present:
        if vol_m5 is not None and vol_m5 >= 0:
            snap.ds_volume_m5 = FieldProvenance(vol_m5, "dexscreener.volume.m5", "OK", fetched_at)
        else:
            snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at, note="invalid_volume_m5_value")
    elif buys == 0 and sells == 0:
        snap.ds_volume_m5 = FieldProvenance(
            0.0,
            "dexscreener.volume.m5",
            "ZERO_ACTIVITY",
            fetched_at,
            note="volume.m5 omitted while txns.m5=(0,0)",
        )
    else:
        snap.ds_volume_m5 = FieldProvenance(None, "dexscreener.volume.m5", "MISSING_NA", fetched_at)

    if alpha_liq is not None and alpha_liq > 0 and liq_v is not None and liq_v > 0:
        ratio = liq_v / alpha_liq
        if math.isfinite(ratio):
            snap.ds_vs_alpha_liq_ratio = round(ratio, 4)
            if snap.chain_family == "BSC" and ratio < BSC_SMALL_POOL_RATIO_THRESHOLD:
                snap.bsc_small_pool_anomalous = True
                snap.effective_liquidity = FieldProvenance(
                    alpha_liq,
                    "binance_alpha.liquidity",
                    "OK",
                    snap.alpha_liquidity.fetched_at_utc,
                    note=f"BSC DS batch small-pool anomaly (ratio={ratio:.3f} < {BSC_SMALL_POOL_RATIO_THRESHOLD})",
                )
                return
        else:
            snap.ds_vs_alpha_liq_ratio = None

    if alpha_liq is not None and alpha_liq > 0:
        snap.effective_liquidity = snap.alpha_liquidity
    elif liq_v is not None and liq_v > 0:
        snap.effective_liquidity = snap.ds_liquidity_usd
    else:
        snap.effective_liquidity = FieldProvenance(None, "reconciled.liquidity", "MISSING_NA", fetched_at)


def build_base_snapshot(raw_token: Dict[str, Any], fetched_at: str) -> Optional[TokenSnapshot]:
    if is_flag_true(raw_token.get("offline")) or is_flag_true(raw_token.get("offsell")):
        return None
    if is_flag_true(raw_token.get("listingCex")) or is_flag_true(raw_token.get("stockState")):
        return None
    cid = str(raw_token.get("chainId") or "").strip()
    fam = CHAIN_FAMILY_MAP.get(cid)
    if not fam:
        return None
    if not (is_nonempty_str(raw_token.get("alphaId")) and is_nonempty_str(raw_token.get("symbol")) and is_nonempty_str(raw_token.get("contractAddress"))):
        return None

    def make_pos_float(key: str) -> FieldProvenance:
        v = to_float(raw_token.get(key))
        if v is not None and v > 0:
            return FieldProvenance(v, f"binance_alpha.{key}", "OK", fetched_at)
        return FieldProvenance(None, f"binance_alpha.{key}", "MISSING_NA", fetched_at)

    def make_nonneg_float(key: str) -> FieldProvenance:
        v = to_float(raw_token.get(key))
        if v is not None and v >= 0:
            return FieldProvenance(v, f"binance_alpha.{key}", "OK", fetched_at)
        return FieldProvenance(None, f"binance_alpha.{key}", "MISSING_NA", fetched_at)

    def make_nonneg_int(key: str) -> FieldProvenance:
        v = to_nonneg_int(raw_token.get(key))
        if v is not None:
            return FieldProvenance(v, f"binance_alpha.{key}", "OK", fetched_at)
        return FieldProvenance(None, f"binance_alpha.{key}", "MISSING_NA", fetched_at)

    liq_prov = make_pos_float("liquidity")
    return TokenSnapshot(
        alpha_id=str(raw_token["alphaId"]).strip(),
        symbol=str(raw_token["symbol"]).strip(),
        chain_id=cid,
        chain_family=fam,
        contract_address=str(raw_token["contractAddress"]).strip(),
        fetched_at_utc=fetched_at,
        price=make_pos_float("price"),
        volume24h=make_nonneg_float("volume24h"),
        alpha_liquidity=liq_prov,
        alpha_holders=make_nonneg_int("holders"),
        market_cap=make_pos_float("marketCap"),
        effective_liquidity=liq_prov,
    )
