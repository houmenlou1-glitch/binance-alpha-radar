#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Phase 3 Step 1: Data Coverage & Quality Audit (v0.4.4)
Read-only, zero secrets, zero WxPusher, zero trading permissions.

v0.4.4 fixes (building on v0.4.3):
- Decomposes K-line transitions into gap_pairs, non_monotonic_pairs, invalid_timestamp_pairs, and valid_adjacent_pairs
- Computes gap_rate strictly as gap_pairs / valid_adjacent_pairs (with matching report definition)
- Separates non-200 2xx responses (http_unexpected_2xx) from invalid_struct in HTTP telemetry
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

TIMEOUT_SEC = 15
MAX_SAMPLE_LIMIT = 80
MAX_CLOCK_SKEW_MS = 60_000
MAX_ALLOWED_GAP_RATE = 0.05

HEADERS_DEFAULT = {
    "User-Agent": "binance-alpha-radar-coverage-audit/0.4.4",
    "Accept": "application/json",
}

HEADERS_BINANCE_WEB3 = {
    "User-Agent": "binance-web3/1.4 (Skill)",
    "Accept": "application/json",
    "Accept-Encoding": "identity",
    "Content-Type": "application/json",
    "source": "agent",
}

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")

CHAIN_FAMILY_MAP = {
    "56": "BSC",
    "CT_501": "Solana",
    "501": "Solana",
    "8453": "Base",
    "1": "Ethereum",
}

EVM_CHAIN_IDS = {"1", "56", "8453"}
SOL_CHAIN_IDS = {"CT_501", "501"}

GT_CHAIN_MAP = {
    "1": "eth",
    "56": "bsc",
    "8453": "base",
    "CT_501": "solana",
    "501": "solana",
}

DS_CHAIN_MAP = {
    "1": "ethereum",
    "56": "bsc",
    "8453": "base",
    "CT_501": "solana",
    "501": "solana",
}

INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

# Conservative rate-limit pacing (seconds)
SLEEP_BINANCE = 0.20
SLEEP_DEXSCREENER = 0.25
SLEEP_GOPLUS = 3.10         # <= 20 req/min (below 30 req/min free limit)
SLEEP_GECKOTERMINAL = 6.50  # ~9 req/min (below ~10 req/min keyless limit)


def parse_bounded_int_env(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for environment variable {name}={raw!r}") from exc
    return max(min_val, min(val, max_val))


def is_flag_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return False


def is_valid_goplus_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int):
        return val in (0, 1)
    if isinstance(val, str):
        return val.strip().lower() in ("0", "1", "true", "false")
    return False


def is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and val.strip() != "" and val.strip().lower() != "none"


def to_float(val: Any) -> Optional[float]:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_strict_int_ts(val: Any) -> Optional[int]:
    """Accept only native int (excluding bool) or pure-digit string; reject float inputs."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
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


def pct(num: int, den: int) -> str:
    if den <= 0:
        return "N/A (0/0)"
    return f"{(num / den) * 100:.1f}% ({num}/{den})"


def normalize_alpha_pair(alpha_id: str, quote: str = "USDT") -> str:
    symbol = str(alpha_id).strip().upper()
    if not symbol.startswith("ALPHA_"):
        symbol = f"ALPHA_{symbol}"
    if symbol.endswith(("USDT", "USDC")):
        return symbol
    return f"{symbol}{quote.upper()}"


def record_http_telemetry(telemetry: Counter, status_code: Optional[int], struct_ok: bool = True) -> None:
    telemetry["total_requests"] += 1
    if status_code is None:
        telemetry["network_err"] += 1
    elif status_code == 451:
        telemetry["http_451"] += 1
    elif status_code == 403:
        telemetry["http_403"] += 1
    elif status_code == 429:
        telemetry["http_429"] += 1
    elif 500 <= status_code < 600:
        telemetry["http_5xx"] += 1
    elif 400 <= status_code < 500:
        telemetry["http_4xx_other"] += 1
    elif 300 <= status_code < 400:
        telemetry["http_3xx"] += 1
    elif status_code == 200:
        if struct_ok:
            telemetry["http_2xx_ok"] += 1
        else:
            telemetry["invalid_struct"] += 1
    elif 200 < status_code < 300:
        telemetry["http_unexpected_2xx"] += 1
    else:
        telemetry["http_unexpected"] += 1


def do_request(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    telemetry: Optional[Counter] = None,
) -> Tuple[Optional[int], int, Optional[Any], Optional[str]]:
    start = time.perf_counter()
    try:
        resp = requests.request(
            method=method,
            url=url,
            headers=headers or HEADERS_DEFAULT,
            params=params,
            json=json_body,
            timeout=TIMEOUT_SEC,
        )
        if telemetry is not None and resp.history:
            telemetry["http_3xx_redirects"] += len(resp.history)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        try:
            data = resp.json()
        except Exception:
            data = None
        if resp.status_code >= 400:
            snippet = (resp.text or "")[:160].replace("\n", " ")
            return resp.status_code, elapsed_ms, data, f"HTTP {resp.status_code}: {snippet}"
        return resp.status_code, elapsed_ms, data, None
    except requests.RequestException as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return None, elapsed_ms, None, f"{type(exc).__name__}: {exc}"


def validate_klines(candles: Any, expected_interval_ms: int, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """
    Validate chronological (ascending) OHLCV (Unix ms timestamps) for numeric integrity,
    ms-epoch plausibility, interval boundary alignment, monotonicity, gaps, and freshness.
    """
    if not isinstance(candles, list):
        return {
            "valid_list": False, "count": 0, "numeric_ok": False, "ts_ms_ok": False,
            "aligned_ok": False, "monotonic_ok": False, "fresh": False,
            "gap_count": 0, "gap_pairs": 0, "non_monotonic_pairs": 0,
            "invalid_timestamp_pairs": 0, "valid_adjacent_pairs": 0, "gap_rate": 0.0,
        }
    if len(candles) == 0:
        return {
            "valid_list": True, "count": 0, "numeric_ok": False, "ts_ms_ok": False,
            "aligned_ok": False, "monotonic_ok": False, "fresh": False,
            "gap_count": 0, "gap_pairs": 0, "non_monotonic_pairs": 0,
            "invalid_timestamp_pairs": 0, "valid_adjacent_pairs": 0, "gap_rate": 0.0,
        }

    if now_ms is None:
        now_ms = int(time.time() * 1000)

    prev_ts: Optional[int] = None
    numeric_ok = True
    ts_ms_ok = True
    aligned_ok = True
    monotonic_ok = True
    all_ts_valid = True
    gap_pairs = 0
    non_monotonic_pairs = 0
    invalid_timestamp_pairs = 0
    valid_adjacent_pairs = 0
    last_ts: Optional[int] = None

    for idx, row in enumerate(candles):
        if not isinstance(row, list) or len(row) < 6:
            numeric_ok = False
            ts_ms_ok = False
            aligned_ok = False
            monotonic_ok = False
            all_ts_valid = False
            if idx > 0:
                invalid_timestamp_pairs += 1
            prev_ts = None
            continue
        ts = parse_strict_int_ts(row[0])
        o = to_float(row[1])
        h = to_float(row[2])
        l = to_float(row[3])
        c = to_float(row[4])
        v = to_float(row[5])
        if None in (o, h, l, c, v) or o <= 0 or h <= 0 or l <= 0 or c <= 0 or v < 0:
            numeric_ok = False
        elif h < max(o, c) or l > min(o, c):
            numeric_ok = False

        if ts is not None:
            if ts < 1_500_000_000_000 or ts > (now_ms + MAX_CLOCK_SKEW_MS):
                ts_ms_ok = False
            if ts % expected_interval_ms != 0:
                aligned_ok = False
            if idx > 0:
                if prev_ts is not None:
                    valid_adjacent_pairs += 1
                    if ts <= prev_ts:
                        monotonic_ok = False
                        non_monotonic_pairs += 1
                    elif (ts - prev_ts) > expected_interval_ms * 1.5:
                        gap_pairs += 1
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
    gap_rate = (gap_pairs / valid_adjacent_pairs) if valid_adjacent_pairs > 0 else 0.0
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
        "numeric_ok": numeric_ok,
        "ts_ms_ok": ts_ms_ok,
        "aligned_ok": aligned_ok,
        "monotonic_ok": monotonic_ok,
        "fresh": fresh,
        "gap_count": gap_pairs,
        "gap_pairs": gap_pairs,
        "non_monotonic_pairs": non_monotonic_pairs,
        "invalid_timestamp_pairs": invalid_timestamp_pairs,
        "valid_adjacent_pairs": valid_adjacent_pairs,
        "gap_rate": gap_rate,
    }


def validate_gt_ohlcv(ohlcv_list: Any, expected_interval_ms: int, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """
    GeckoTerminal returns newest-first (descending) Unix seconds timestamps.
    Reverse to chronological order and convert seconds -> ms before calling validate_klines().
    """
    if not isinstance(ohlcv_list, list):
        return validate_klines(ohlcv_list, expected_interval_ms, now_ms=now_ms)
    if now_ms is None:
        now_ms = int(time.time() * 1000)

    chronological = list(reversed(ohlcv_list))
    converted: List[Any] = []
    for row in chronological:
        if not isinstance(row, list) or len(row) < 6:
            converted.append(row)
            continue
        ts_sec = parse_strict_int_ts(row[0])
        if ts_sec is None or ts_sec < 1_500_000_000 or ts_sec > 10_000_000_000:
            converted.append([None, *row[1:]])
        else:
            converted.append([ts_sec * 1000, *row[1:]])
    return validate_klines(converted, expected_interval_ms, now_ms=now_ms)


def select_best_ds_pool(pairs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [p for p in pairs if isinstance(p, dict)]
    if not valid:
        return None

    def liq_key(p: Dict[str, Any]) -> float:
        liq = p.get("liquidity")
        if isinstance(liq, dict):
            v = to_float(liq.get("usd"))
            if v is not None and v >= 0:
                return v
        return -1.0

    return max(valid, key=liq_key)


def select_best_gt_pool(pools: Any) -> Tuple[Optional[str], str]:
    if not isinstance(pools, list) or len(pools) == 0:
        return None, "no_pool"

    valid_with_liq: List[Tuple[float, str]] = []
    any_valid_addr = False

    for pl in pools:
        if not isinstance(pl, dict):
            continue
        attrs = pl.get("attributes")
        if not isinstance(attrs, dict):
            continue
        addr = attrs.get("address")
        if not is_nonempty_str(addr):
            continue
        any_valid_addr = True
        res_usd = to_float(attrs.get("reserve_in_usd"))
        if res_usd is not None and res_usd > 0:
            valid_with_liq.append((res_usd, addr.strip()))

    if valid_with_liq:
        valid_with_liq.sort(key=lambda x: x[0], reverse=True)
        return valid_with_liq[0][1], "ok"
    if any_valid_addr:
        return None, "pool_found_but_liquidity_unknown"
    return None, "no_pool"


def stratified_volume_sample(candidates: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """
    Volume-ranked stratified sampling across 4 normalized chain families (BSC, Solana, Base, Ethereum).
    Note: Prioritizes top volume24h within each chain (not a random representative sample).
    """
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        fam = CHAIN_FAMILY_MAP.get(str(c["chainId"]).strip())
        if fam:
            by_family[fam].append(c)

    for fam in by_family:
        by_family[fam].sort(key=lambda x: to_float(x.get("volume24h")) or 0.0, reverse=True)

    picked: List[Dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        added_this_round = False
        for fam in CHAIN_FAMILIES:
            bucket = by_family.get(fam, [])
            if idx < len(bucket):
                picked.append(bucket[idx])
                added_this_round = True
                if len(picked) >= limit:
                    break
        if not added_this_round:
            break
        idx += 1
    return picked


def write_failure_report(reason: str, telemetry: Counter) -> None:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    payload = {
        "version": "0.4.4",
        "status": "FAILED",
        "tested_at_utc": now_utc,
        "failure_reason": reason,
        "telemetry": dict(telemetry),
    }
    with open("coverage_report.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    md_text = (
        "# Phase 3 Step 1: Data Coverage & Quality Audit (v0.4.4) — FAILED\n"
        f"- Tested at: `{now_utc}`\n"
        f"- Failure reason: `{reason}`\n"
        f"- Telemetry: `{dict(telemetry)}`\n"
    )
    with open("coverage_report.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)


def run_audit(telemetry: Counter) -> int:
    sample_limit = parse_bounded_int_env("SAMPLE_LIMIT", default=20, min_val=1, max_val=MAX_SAMPLE_LIMIT)
    gt_sample_limit = parse_bounded_int_env("GT_SAMPLE_LIMIT", default=8, min_val=1, max_val=MAX_SAMPLE_LIMIT)

    # Layer 1: Full Binance Alpha Token List Decomposition
    alpha_list_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    sc, _, data, err = do_request("GET", alpha_list_url, telemetry=telemetry)
    struct_list_ok = isinstance(data, dict) and data.get("code") == "000000" and isinstance(data.get("data"), list)
    record_http_telemetry(telemetry, sc, sc == 200 and struct_list_ok)
    if sc != 200 or not struct_list_ok:
        reason = f"FATAL: Alpha Token List unavailable (status={sc}, err={err})"
        print(reason)
        write_failure_report(reason, telemetry)
        return 1

    raw_tokens: List[Dict[str, Any]] = [t for t in data["data"] if isinstance(t, dict)]
    total_tokens = len(raw_tokens)

    offline_full_count = sum(1 for t in raw_tokens if is_flag_true(t.get("offline")) or is_flag_true(t.get("offsell")))
    cex_listed_full_count = sum(1 for t in raw_tokens if is_flag_true(t.get("listingCex")))
    stock_state_full_count = sum(1 for t in raw_tokens if is_flag_true(t.get("stockState")))

    unsupported_chain_count = 0
    missing_id_count = 0
    pre_cex_candidates: List[Dict[str, Any]] = []
    family_dist_pre_cex: Counter = Counter()

    for t in raw_tokens:
        cid = str(t.get("chainId") or "UNKNOWN").strip()
        if is_flag_true(t.get("offline")) or is_flag_true(t.get("offsell")):
            continue
        if is_flag_true(t.get("listingCex")):
            continue
        if is_flag_true(t.get("stockState")):
            continue
        fam = CHAIN_FAMILY_MAP.get(cid)
        if not fam:
            unsupported_chain_count += 1
            continue
        if not (is_nonempty_str(t.get("alphaId")) and is_nonempty_str(t.get("symbol")) and is_nonempty_str(t.get("contractAddress"))):
            missing_id_count += 1
            continue
        pre_cex_candidates.append(t)
        family_dist_pre_cex[fam] += 1

    pre_cex_total = len(pre_cex_candidates)
    ext_fields = ("price", "volume24h", "liquidity", "holders", "marketCap")
    ext_counts = {k: sum(1 for t in pre_cex_candidates if (v := to_float(t.get(k))) is not None and v >= 0) for k in ext_fields}

    # Layer 2: DexScreener Batch Audit (baseToken primary + deduplicated succeeded-batch denominator)
    ds_raw_by_chain: Dict[str, List[str]] = defaultdict(list)
    ds_unique_by_chain: Dict[str, List[str]] = defaultdict(list)
    ds_seen_keys: set = set()

    for t in pre_cex_candidates:
        cid = str(t["chainId"]).strip()
        ds_chain = DS_CHAIN_MAP.get(cid)
        if ds_chain:
            addr = str(t["contractAddress"]).strip()
            ds_raw_by_chain[ds_chain].append(addr)
            ukey = f"{ds_chain}:{addr.lower()}"
            if ukey not in ds_seen_keys:
                ds_seen_keys.add(ukey)
                ds_unique_by_chain[ds_chain].append(addr)

    ds_best_base_pool_by_key: Dict[str, Dict[str, Any]] = {}
    ds_quote_only_keys: set = set()
    ds_succeeded_unique_keys: List[str] = []
    ds_batch_requests = 0
    ds_batch_http200_struct_ok = 0
    ds_batch_failed = 0

    for ds_chain, unique_addrs in ds_unique_by_chain.items():
        for i in range(0, len(unique_addrs), 30):
            batch = unique_addrs[i : i + 30]
            batch_lower = {a.lower() for a in batch}
            url = f"https://api.dexscreener.com/tokens/v1/{ds_chain}/{','.join(batch)}"
            b_sc, _, b_data, _ = do_request("GET", url, telemetry=telemetry)
            ds_batch_requests += 1
            struct_ok_ds = isinstance(b_data, list)
            record_http_telemetry(telemetry, b_sc, b_sc == 200 and struct_ok_ds)

            if b_sc == 200 and struct_ok_ds:
                ds_batch_http200_struct_ok += 1
                for a in batch:
                    ds_succeeded_unique_keys.append(f"{ds_chain}:{a.lower()}")
                base_grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                quote_grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for p in b_data:
                    if not isinstance(p, dict):
                        continue
                    bt = p.get("baseToken") if isinstance(p.get("baseToken"), dict) else {}
                    qt = p.get("quoteToken") if isinstance(p.get("quoteToken"), dict) else {}
                    b_addr = bt.get("address").strip().lower() if is_nonempty_str(bt.get("address")) else None
                    q_addr = qt.get("address").strip().lower() if is_nonempty_str(qt.get("address")) else None
                    if b_addr and b_addr in batch_lower:
                        base_grouped[b_addr].append(p)
                    if q_addr and q_addr in batch_lower and q_addr != b_addr:
                        quote_grouped[q_addr].append(p)
                for addr_l, plist in base_grouped.items():
                    best = select_best_ds_pool(plist)
                    if best is not None:
                        ds_best_base_pool_by_key[f"{ds_chain}:{addr_l}"] = best
                for addr_l in quote_grouped:
                    if addr_l not in base_grouped:
                        ds_quote_only_keys.add(f"{ds_chain}:{addr_l}")
            else:
                ds_batch_failed += 1
            time.sleep(SLEEP_DEXSCREENER)

    ds_succeeded_unique_keys = sorted(set(ds_succeeded_unique_keys))

    def count_ds_metrics(keys: List[str]) -> Dict[str, int]:
        m = Counter()
        for k in keys:
            best = ds_best_base_pool_by_key.get(k)
            if best:
                m["found"] += 1
                liq = best.get("liquidity") if isinstance(best.get("liquidity"), dict) else {}
                vol = best.get("volume") if isinstance(best.get("volume"), dict) else {}
                txns = best.get("txns") if isinstance(best.get("txns"), dict) else {}
                liq_v = to_float(liq.get("usd"))
                vol_v = to_float(vol.get("m5"))
                m5_tx = txns.get("m5") if isinstance(txns.get("m5"), dict) else {}
                buys_v = to_nonneg_int(m5_tx.get("buys"))
                sells_v = to_nonneg_int(m5_tx.get("sells"))
                if liq_v is not None and liq_v >= 0:
                    m["liq_ok"] += 1
                if vol_v is not None and vol_v >= 0:
                    m["vol_m5_ok"] += 1
                if buys_v is not None and sells_v is not None:
                    m["txns_m5_ok"] += 1
            elif k in ds_quote_only_keys:
                m["quote_only_matched"] += 1
        return dict(m)

    ds_unique_keys = sorted(set(f"{c}:{a.lower()}" for c, addrs in ds_unique_by_chain.items() for a in addrs))
    ds_token_keys = [f"{c}:{a.lower()}" for c, addrs in ds_raw_by_chain.items() for a in addrs]
    ds_unique_denom = len(ds_unique_keys)
    ds_token_denom = len(ds_token_keys)
    ds_succ_denom = len(ds_succeeded_unique_keys)
    ds_unique_metrics = count_ds_metrics(ds_unique_keys)
    ds_succ_metrics = count_ds_metrics(ds_succeeded_unique_keys)
    ds_token_metrics = count_ds_metrics(ds_token_keys)

    # Layer 3 & 4: Volume-Ranked Stratified Deep Audit
    deep_samples = stratified_volume_sample(pre_cex_candidates, sample_limit)
    deep_n = len(deep_samples)

    kline_stats: Dict[str, Counter] = {iv: Counter() for iv in ("5m", "15m", "1h", "4h")}
    kline_gap_rates: Dict[str, List[float]] = {iv: [] for iv in ("5m", "15m", "1h", "4h")}
    kline_clean_gap_rates: Dict[str, List[float]] = {iv: [] for iv in ("5m", "15m", "1h", "4h")}
    web3_dyn_stats = Counter()
    web3_audit_stats = Counter()
    goplus_evm_stats = Counter()
    goplus_sol_stats = Counter()
    goplus_sol_keys: Counter = Counter()

    per_chain: Dict[str, Counter] = {fam: Counter() for fam in CHAIN_FAMILIES}

    for t in deep_samples:
        cid = str(t["chainId"]).strip()
        fam = CHAIN_FAMILY_MAP[cid]
        per_chain[fam]["sampled"] += 1

        alpha_id = str(t["alphaId"]).strip()
        contract = str(t["contractAddress"]).strip()
        pair_symbol = normalize_alpha_pair(alpha_id)

        for iv in ("5m", "15m", "1h", "4h"):
            k_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/klines"
            k_sc, _, k_data, _ = do_request("GET", k_url, params={"symbol": pair_symbol, "interval": iv, "limit": 100}, telemetry=telemetry)
            req_now_ms = int(time.time() * 1000)
            k_struct = isinstance(k_data, dict) and k_data.get("code") == "000000" and isinstance(k_data.get("data"), list)
            record_http_telemetry(telemetry, k_sc, k_sc == 200 and k_struct)
            if k_sc == 200 and k_struct:
                kline_stats[iv]["http200_struct_ok"] += 1
                v_res = validate_klines(k_data["data"], INTERVAL_MS[iv], now_ms=req_now_ms)
                if v_res["count"] > 0:
                    kline_stats[iv]["nonempty_resp"] += 1
                    kline_stats[iv]["gap_pairs_total"] += v_res["gap_pairs"]
                    kline_stats[iv]["non_monotonic_pairs_total"] += v_res["non_monotonic_pairs"]
                    kline_stats[iv]["invalid_timestamp_pairs_total"] += v_res["invalid_timestamp_pairs"]
                    kline_stats[iv]["valid_adjacent_pairs_total"] += v_res["valid_adjacent_pairs"]
                    if v_res["valid_adjacent_pairs"] > 0:
                        kline_gap_rates[iv].append(v_res["gap_rate"])
                    if v_res["ts_ms_ok"] and v_res["monotonic_ok"] and v_res["valid_adjacent_pairs"] > 0:
                        kline_clean_gap_rates[iv].append(v_res["gap_rate"])
                if v_res["numeric_ok"]:
                    kline_stats[iv]["numeric_ok"] += 1
                if v_res["ts_ms_ok"] and v_res["aligned_ok"]:
                    kline_stats[iv]["ts_aligned_ok"] += 1
                if v_res["monotonic_ok"]:
                    kline_stats[iv]["monotonic_ok"] += 1
                if v_res["fresh"]:
                    kline_stats[iv]["fresh"] += 1
                if v_res["gap_count"] == 0 and v_res["count"] > 0:
                    kline_stats[iv]["zero_gaps"] += 1
                if v_res["count"] >= 50:
                    kline_stats[iv]["candles_ge_50"] += 1
                if (
                    iv == "1h"
                    and v_res["numeric_ok"]
                    and v_res["ts_ms_ok"]
                    and v_res["aligned_ok"]
                    and v_res["monotonic_ok"]
                    and v_res["fresh"]
                    and v_res["count"] >= 50
                    and v_res["gap_rate"] <= MAX_ALLOWED_GAP_RATE
                ):
                    per_chain[fam]["kline_1h_quality_ok"] += 1
            time.sleep(SLEEP_BINANCE)

        d_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
        d_sc, _, d_data, _ = do_request("GET", d_url, headers=HEADERS_BINANCE_WEB3, params={"chainId": cid, "contractAddress": contract}, telemetry=telemetry)
        d_struct = isinstance(d_data, dict) and d_data.get("code") == "000000" and isinstance(d_data.get("data"), dict)
        record_http_telemetry(telemetry, d_sc, d_sc == 200 and d_struct)
        d_obj = d_data["data"] if d_sc == 200 and d_struct else None
        if isinstance(d_obj, dict) and len(d_obj) > 0:
            web3_dyn_stats["ok"] += 1
            if (hv := to_float(d_obj.get("holders"))) is not None and hv >= 0:
                web3_dyn_stats["holders"] += 1
                per_chain[fam]["holders_ok"] += 1
            if (sm := to_float(d_obj.get("smartMoneyHolders"))) is not None and sm >= 0:
                web3_dyn_stats["smartMoneyHolders"] += 1
            if (dv := to_float(d_obj.get("devHoldingPercent"))) is not None and dv >= 0:
                web3_dyn_stats["devHoldingPercent"] += 1
        time.sleep(SLEEP_BINANCE)

        a_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/security/token/audit"
        a_sc, _, a_data, _ = do_request(
            "POST",
            a_url,
            headers=HEADERS_BINANCE_WEB3,
            json_body={"binanceChainId": cid, "contractAddress": contract, "requestId": str(uuid.uuid4())},
            telemetry=telemetry,
        )
        a_struct = isinstance(a_data, dict) and a_data.get("code") == "000000" and isinstance(a_data.get("data"), dict)
        record_http_telemetry(telemetry, a_sc, a_sc == 200 and a_struct)
        a_obj = a_data["data"] if a_sc == 200 and a_struct else None
        if isinstance(a_obj, dict) and a_obj.get("hasResult") is True and a_obj.get("isSupported") is True:
            web3_audit_stats["valid_audit"] += 1
            per_chain[fam]["audit_ok"] += 1
        time.sleep(SLEEP_BINANCE)

        if cid in EVM_CHAIN_IDS:
            goplus_evm_stats["tested"] += 1
            per_chain[fam]["goplus_tested"] += 1
            gp_url = f"https://api.gopluslabs.io/api/v1/token_security/{cid}"
            g_sc, _, g_data, _ = do_request("GET", gp_url, params={"contract_addresses": contract}, telemetry=telemetry)
            g_struct = isinstance(g_data, dict) and isinstance(g_data.get("result"), dict)
            g_http200_struct = g_sc == 200 and g_struct
            record_http_telemetry(telemetry, g_sc, g_http200_struct)
            if g_sc == 200:
                goplus_evm_stats["http_200"] += 1
            if g_http200_struct:
                goplus_evm_stats["struct_ok"] += 1
            if g_http200_struct and isinstance(g_data, dict) and str(g_data.get("code")) == "1":
                goplus_evm_stats["api_code_1"] += 1
                lower_map = {str(k).lower(): v for k, v in g_data["result"].items()}
                entry = lower_map.get(contract.lower())
                if isinstance(entry, dict) and len(entry) > 0:
                    goplus_evm_stats["matched_contract"] += 1
                    hp_raw = entry.get("is_honeypot")
                    hc_raw = entry.get("holder_count")
                    hp_present = hp_raw not in (None, "")
                    hp_valid = hp_present and is_valid_goplus_bool(hp_raw)
                    hc_valid = to_nonneg_int(hc_raw) is not None
                    if hp_present:
                        goplus_evm_stats["honeypot_field_present"] += 1
                    if hp_valid:
                        goplus_evm_stats["honeypot_value_valid"] += 1
                    if hc_valid:
                        goplus_evm_stats["holder_count_valid"] += 1
                    if hp_valid and hc_valid:
                        goplus_evm_stats["fields_ok"] += 1
                        per_chain[fam]["goplus_ok"] += 1
        elif cid in SOL_CHAIN_IDS:
            goplus_sol_stats["tested"] += 1
            per_chain[fam]["goplus_tested"] += 1
            gp_url = "https://api.gopluslabs.io/api/v1/solana/token_security"
            g_sc, _, g_data, _ = do_request("GET", gp_url, params={"contract_addresses": contract}, telemetry=telemetry)
            g_struct = isinstance(g_data, dict) and isinstance(g_data.get("result"), dict)
            g_http200_struct = g_sc == 200 and g_struct
            record_http_telemetry(telemetry, g_sc, g_http200_struct)
            if g_sc == 200:
                goplus_sol_stats["http_200"] += 1
            if g_http200_struct:
                goplus_sol_stats["struct_ok"] += 1
            if g_http200_struct and isinstance(g_data, dict) and str(g_data.get("code")) == "1":
                goplus_sol_stats["api_code_1"] += 1
                entry = g_data["result"].get(contract)
                if isinstance(entry, dict) and len(entry) > 0:
                    goplus_sol_stats["matched_contract"] += 1
                    goplus_sol_stats["schema_review_pending"] += 1
                    for k in entry.keys():
                        goplus_sol_keys[k] += 1
        time.sleep(SLEEP_GOPLUS)

    # Layer 5: GeckoTerminal Cross-Chain Fallback (gt_sampled / gt_requested / gt_http200_struct_ok)
    gt_samples = stratified_volume_sample(pre_cex_candidates, gt_sample_limit)
    gt_sampled = len(gt_samples)
    gt_requested = 0
    gt_pools_http200_struct_ok = 0
    gt_pools_ok = 0
    gt_liq_unknown = 0
    gt_ohlcv_requested = 0
    gt_ohlcv_http200_struct_ok = 0
    gt_ohlcv_nonempty = 0
    gt_ohlcv_aligned_ok = 0
    gt_ohlcv_quality_ok = 0

    for t in gt_samples:
        cid = str(t["chainId"]).strip()
        gt_net = GT_CHAIN_MAP.get(cid)
        contract = str(t["contractAddress"]).strip()
        if not gt_net:
            continue
        gt_requested += 1
        p_url = f"https://api.geckoterminal.com/api/v2/networks/{gt_net}/tokens/{contract}/pools"
        p_sc, _, p_data, _ = do_request("GET", p_url, params={"page": 1}, telemetry=telemetry)
        p_struct = isinstance(p_data, dict) and isinstance(p_data.get("data"), list)
        record_http_telemetry(telemetry, p_sc, p_sc == 200 and p_struct)
        time.sleep(SLEEP_GECKOTERMINAL)

        if p_sc == 200 and p_struct:
            gt_pools_http200_struct_ok += 1
            top_pool, pool_status = select_best_gt_pool(p_data["data"])
        else:
            top_pool, pool_status = None, "no_pool"

        if pool_status == "pool_found_but_liquidity_unknown":
            gt_liq_unknown += 1
        elif pool_status == "ok" and top_pool:
            gt_pools_ok += 1
            gt_ohlcv_requested += 1
            o_url = f"https://api.geckoterminal.com/api/v2/networks/{gt_net}/pools/{top_pool}/ohlcv/minute"
            o_sc, _, o_data, _ = do_request("GET", o_url, params={"aggregate": 5, "limit": 20}, telemetry=telemetry)
            gt_now_ms = int(time.time() * 1000)
            d_obj = o_data.get("data") if o_sc == 200 and isinstance(o_data, dict) and isinstance(o_data.get("data"), dict) else None
            a_obj = d_obj.get("attributes") if isinstance(d_obj, dict) and isinstance(d_obj.get("attributes"), dict) else None
            ohlcv_list = a_obj.get("ohlcv_list") if isinstance(a_obj, dict) else None
            ohlcv_http200_struct = o_sc == 200 and isinstance(ohlcv_list, list)
            record_http_telemetry(telemetry, o_sc, ohlcv_http200_struct)
            time.sleep(SLEEP_GECKOTERMINAL)
            if ohlcv_http200_struct:
                gt_ohlcv_http200_struct_ok += 1
                gt_v = validate_gt_ohlcv(ohlcv_list, INTERVAL_MS["5m"], now_ms=gt_now_ms)
                if gt_v["count"] > 0:
                    gt_ohlcv_nonempty += 1
                if gt_v["count"] > 0 and gt_v["aligned_ok"]:
                    gt_ohlcv_aligned_ok += 1
                if (
                    gt_v["count"] >= 10
                    and gt_v["numeric_ok"]
                    and gt_v["ts_ms_ok"]
                    and gt_v["aligned_ok"]
                    and gt_v["monotonic_ok"]
                    and gt_v["fresh"]
                    and gt_v["gap_rate"] <= MAX_ALLOWED_GAP_RATE
                ):
                    gt_ohlcv_quality_ok += 1

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    avg_gap_stats = {
        iv: {
            "avg_gap_rate": (round(sum(vals) / len(vals), 4) if vals else None),
            "nonempty_resp_n": len(vals),
            "avg_gap_rate_ts_mono": (
                round(sum(kline_clean_gap_rates[iv]) / len(kline_clean_gap_rates[iv]), 4)
                if kline_clean_gap_rates[iv] else None
            ),
            "ts_mono_resp_n": len(kline_clean_gap_rates[iv]),
        }
        for iv, vals in kline_gap_rates.items()
    }

    payload = {
        "version": "0.4.4",
        "tested_at_utc": now_utc,
        "sampling_method": "volume24h_desc_stratified_across_4_chain_families (not random)",
        "denominators": {
            "total_alpha_tokens": total_tokens,
            "offline_or_offsell_full_list": offline_full_count,
            "cex_spot_listed_full_list": cex_listed_full_count,
            "stock_state_true_full_list": stock_state_full_count,
            "unsupported_chain_after_filters": unsupported_chain_count,
            "missing_identity_after_filters": missing_id_count,
            "active_pre_cex_candidates": pre_cex_total,
            "dexscreener_unique_contracts": ds_unique_denom,
            "dexscreener_contracts_in_successful_batches": ds_succ_denom,
            "dexscreener_tokens": ds_token_denom,
            "deep_sample_size": deep_n,
            "goplus_evm_tested": goplus_evm_stats["tested"],
            "goplus_sol_tested": goplus_sol_stats["tested"],
            "geckoterminal_sampled": gt_sampled,
            "geckoterminal_requested": gt_requested,
        },
        "family_dist_pre_cex": dict(family_dist_pre_cex),
        "alpha_ext_counts": ext_counts,
        "dexscreener": {
            "ds_batch_requests": ds_batch_requests,
            "ds_batch_http200_struct_ok": ds_batch_http200_struct_ok,
            "ds_batch_failed": ds_batch_failed,
            "unique_contract_metrics": ds_unique_metrics,
            "contracts_in_successful_batches_metrics": ds_succ_metrics,
            "token_metrics": ds_token_metrics,
        },
        "klines": {iv: dict(st) for iv, st in kline_stats.items()},
        "kline_avg_gap_stats": avg_gap_stats,
        "per_chain_quality": {fam: dict(st) for fam, st in per_chain.items()},
        "web3_dynamic": dict(web3_dyn_stats),
        "web3_audit": dict(web3_audit_stats),
        "goplus_evm": dict(goplus_evm_stats),
        "goplus_sol": dict(goplus_sol_stats),
        "goplus_sol_top_keys": dict(goplus_sol_keys.most_common(20)),
        "geckoterminal": {
            "gt_sampled": gt_sampled,
            "gt_requested": gt_requested,
            "gt_pools_http200_struct_ok": gt_pools_http200_struct_ok,
            "pools_ok": gt_pools_ok,
            "pool_found_but_liquidity_unknown": gt_liq_unknown,
            "gt_ohlcv_requested": gt_ohlcv_requested,
            "gt_ohlcv_http200_struct_ok": gt_ohlcv_http200_struct_ok,
            "gt_ohlcv_nonempty": gt_ohlcv_nonempty,
            "gt_ohlcv_aligned_ok": gt_ohlcv_aligned_ok,
            "gt_ohlcv_quality_ok": gt_ohlcv_quality_ok,
        },
        "telemetry": dict(telemetry),
    }
    with open("coverage_report.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# Phase 3 Step 1: Data Coverage & Quality Audit (v0.4.4)",
        f"- Tested at: `{now_utc}` | `sample_limit={sample_limit}` (actual={deep_n})",
        "- Sampling note: 深度样本采用**按 24h 成交量降序排列的四链分层抽样**（仅代表活跃候选样本的数据质量，不等同于全部 Alpha 代币的无偏覆盖率）。",
        "",
        "## 1. Alpha 清单拆解",
        f"- Total tokens in Alpha list: **{total_tokens}**",
        f"- Full-list flags (独立全量统计，可能存在重叠、不可直接相加): `offline/offsell`={offline_full_count} | `listingCex=true`={cex_listed_full_count} | `stockState=true`={stock_state_full_count}",
        f"- Sequential filter residual exclusions: Unsupported Chain={unsupported_chain_count} | Missing ID={missing_id_count}",
        f"- **Active Pre-CEX Candidates (Denominator)**: **{pre_cex_total}** (`{dict(family_dist_pre_cex)}`)",
        "",
        "| Alpha Field (Pre-CEX Pool) | Coverage |",
        "| --- | --- |",
    ]
    for k in ext_fields:
        lines.append(f"| `{k}` | {pct(ext_counts[k], pre_cex_total)} |")

    lines += [
        "",
        f"## 2. DexScreener 覆盖率（总批次={ds_batch_requests}，成功批次={ds_batch_http200_struct_ok}，失败批次={ds_batch_failed}）",
        f"| Metric | 全部唯一合约 ({ds_unique_denom}) | 成功响应批次覆盖的请求合约 ({ds_succ_denom}) | 候选代币口径 ({ds_token_denom}) |",
        "| --- | --- | --- | --- |",
        f"| Primary Pool Found (`baseToken`) | {pct(ds_unique_metrics.get('found', 0), ds_unique_denom)} | {pct(ds_succ_metrics.get('found', 0), ds_succ_denom)} | {pct(ds_token_metrics.get('found', 0), ds_token_denom)} |",
        f"| `liquidity.usd` (>=0) | {pct(ds_unique_metrics.get('liq_ok', 0), ds_unique_denom)} | {pct(ds_succ_metrics.get('liq_ok', 0), ds_succ_denom)} | {pct(ds_token_metrics.get('liq_ok', 0), ds_token_denom)} |",
        f"| `volume.m5` (>=0) | {pct(ds_unique_metrics.get('vol_m5_ok', 0), ds_unique_denom)} | {pct(ds_succ_metrics.get('vol_m5_ok', 0), ds_succ_denom)} | {pct(ds_token_metrics.get('vol_m5_ok', 0), ds_token_denom)} |",
        f"| `txns.m5` (non-neg int) | {pct(ds_unique_metrics.get('txns_m5_ok', 0), ds_unique_denom)} | {pct(ds_succ_metrics.get('txns_m5_ok', 0), ds_succ_denom)} | {pct(ds_token_metrics.get('txns_m5_ok', 0), ds_token_denom)} |",
        f"| Reverse-Only (`quoteToken` only) | {pct(ds_unique_metrics.get('quote_only_matched', 0), ds_unique_denom)} | {pct(ds_succ_metrics.get('quote_only_matched', 0), ds_succ_denom)} | {pct(ds_token_metrics.get('quote_only_matched', 0), ds_token_denom)} |",
        "",
        f"## 3. 分链数据质量总览（深度样本总数：{deep_n}）",
        "| 链族 | 深度样本 | 1h K线完整率 (数值/边界/新鲜/缺口<=5%) | holders 覆盖率 | Audit 覆盖率 | GoPlus 业务字段完整率 |",
        "| --- | ---: | --- | --- | --- | --- |",
    ]
    for fam in CHAIN_FAMILIES:
        st = per_chain[fam]
        n = st["sampled"]
        gn = st["goplus_tested"]
        gp_col = f"N/A (待结构审查, matched={goplus_sol_stats['matched_contract']}/{gn})" if fam == "Solana" else pct(st["goplus_ok"], gn)
        lines.append(
            f"| {fam} | {n} | {pct(st['kline_1h_quality_ok'], n)} | {pct(st['holders_ok'], n)} | {pct(st['audit_ok'], n)} | {gp_col} |"
        )

    lines += [
        "",
        f"## 4. K线数值与时间质量（分母：{deep_n}，limit=100；含成功响应条件质量率）",
        "| Interval | HTTP200 StructOK | Non-Empty Response | Numeric (总样本) | Numeric (\\|StructOK) | Numeric (\\|NonEmpty) | Fresh (总样本) | Fresh (\\|NonEmpty) | MS & Aligned | Avg Gap (NonEmpty) | Avg Gap (TS&Mono) | >=50 Candles |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for iv in ("5m", "15m", "1h", "4h"):
        st = kline_stats[iv]
        s_ok = st["http200_struct_ok"]
        gs = avg_gap_stats[iv]
        agr = f"{gs['avg_gap_rate'] * 100:.2f}% (n={gs['nonempty_resp_n']})" if gs["avg_gap_rate"] is not None else "N/A (n=0)"
        agr_clean = f"{gs['avg_gap_rate_ts_mono'] * 100:.2f}% (n={gs['ts_mono_resp_n']})" if gs["avg_gap_rate_ts_mono"] is not None else "N/A (n=0)"
        ne = st['nonempty_resp']
        lines.append(
            f"| `{iv}` | {pct(s_ok, deep_n)} | {pct(ne, deep_n)} | {pct(st['numeric_ok'], deep_n)} | {pct(st['numeric_ok'], s_ok)} | {pct(st['numeric_ok'], ne)} | {pct(st['fresh'], deep_n)} | {pct(st['fresh'], ne)} | {pct(st['ts_aligned_ok'], deep_n)} | {agr} | {agr_clean} | {pct(st['candles_ge_50'], deep_n)} |"
        )
    lines.extend([
        "> `Gap Rate` = `gap_pairs / valid_adjacent_pairs`（仅在双侧时间戳均有效的相邻 K 线对中，统计间隔超过 1.5 倍预期周期的比例；重复/倒退归入 `non_monotonic_pairs`，含无效时间戳的相邻对归入 `invalid_timestamp_pairs`，不纳入有效缺口率分母）。",
        "> `Avg Gap (NonEmpty)` 包含时间戳异常响应；`Avg Gap (TS&Mono)` 仅统计时间戳有效且单调递增的响应。两者均为响应级缺口率的算术平均值，不是全部 K 线的总体缺口比例。",
    ])

    evm_t = goplus_evm_stats["tested"]
    sol_t = goplus_sol_stats["tested"]
    lines += [
        "",
        "## 5. GoPlus 分层业务状态、GeckoTerminal 备用源 & 请求遥测",
        f"- **GoPlus EVM** (tested={evm_t}): HTTP200={pct(goplus_evm_stats['http_200'], evm_t)} | StructOK(200)={pct(goplus_evm_stats['struct_ok'], evm_t)} | Code=1={pct(goplus_evm_stats['api_code_1'], evm_t)} | Matched={pct(goplus_evm_stats['matched_contract'], evm_t)} | HoneypotValid={pct(goplus_evm_stats['honeypot_value_valid'], evm_t)} | HolderValid={pct(goplus_evm_stats['holder_count_valid'], evm_t)} | FieldsOK={pct(goplus_evm_stats['fields_ok'], evm_t)}",
        f"- **GoPlus Solana** (tested={sol_t}): HTTP200={pct(goplus_sol_stats['http_200'], sol_t)} | StructOK(200)={pct(goplus_sol_stats['struct_ok'], sol_t)} | Code=1={pct(goplus_sol_stats['api_code_1'], sol_t)} | Matched={pct(goplus_sol_stats['matched_contract'], sol_t)} | SchemaReviewPending={goplus_sol_stats['schema_review_pending']}",
        f"- **GoPlus Solana 实测键名（Top 12）**：`{list(dict(goplus_sol_keys.most_common(12)).keys())}`",
        f"- **GeckoTerminal**（`gt_sampled={gt_sampled}`，`gt_requested={gt_requested}`，`gt_pools_http200_struct_ok={gt_pools_http200_struct_ok}`；注意含缓存，非实时链上数据）：当前返回页内，按 `reserve_in_usd` 选择最高流动性池：{pct(gt_pools_ok, gt_requested)}；池存在但流动性未知 `pool_found_but_liquidity_unknown={gt_liq_unknown}`；OHLCV（分母 `gt_ohlcv_requested={gt_ohlcv_requested}`）：StructOK={pct(gt_ohlcv_http200_struct_ok, gt_ohlcv_requested)} | NonEmpty={pct(gt_ohlcv_nonempty, gt_ohlcv_requested)} | QualityOK={pct(gt_ohlcv_quality_ok, gt_ohlcv_requested)} | 5m边界对齐观测={gt_ohlcv_aligned_ok}/{gt_ohlcv_nonempty}",
        f"- **请求遥测**：`total={telemetry['total_requests']}`, `200_ok={telemetry['http_2xx_ok']}`, `unexpected_2xx={telemetry['http_unexpected_2xx']}`, `3xx_final={telemetry['http_3xx']}`, `3xx_redirects={telemetry['http_3xx_redirects']}`, `4xx_other={telemetry['http_4xx_other']}`, `429={telemetry['http_429']}`, `451={telemetry['http_451']}`, `403={telemetry['http_403']}`, `5xx={telemetry['http_5xx']}`, `unexpected={telemetry['http_unexpected']}`, `net_err={telemetry['network_err']}`, `invalid_struct={telemetry['invalid_struct']}`",
        "> 遥测口径说明：`3xx_final` 为最终响应状态为 3xx 的请求数；`3xx_redirects` 为跟随重定向过程中的中间跳数，不计入 `total` 独立请求总数，也不可与 `3xx_final` 相加。",
    ]

    md_text = "\n".join(lines) + "\n"
    with open("coverage_report.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)

    return 0


def main() -> int:
    telemetry = Counter()
    try:
        return run_audit(telemetry)
    except Exception as exc:
        write_failure_report(f"UNHANDLED_EXCEPTION: {type(exc).__name__}: {exc}", telemetry)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
