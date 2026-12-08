#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Phase 2 Connectivity Test (v0.4.1 - Frozen)
Read-only, zero secrets, no retries (records real failures/rate limits as-is).

Grading legend:
- A (ok=True) : Core endpoint structure valid with usable sample/data (Klines A = array shape >= 6 verified, not full numeric/timestamp validation)
- B (ok=True) : HTTP 200 + valid structure, but empty data or partial optional fields
- B (ok=False): HTTP 429 / 5xx transient failure
- C (ok=False): Network error, HTTP 451 (geo block), or HTTP 403
- D (ok=False): HTTP 4xx (other) or HTTP 200 with invalid/malformed structure
- N/A (ok=False): Skipped due to unmet prerequisite
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

TIMEOUT_SEC = 15

HEADERS_DEFAULT = {
    "User-Agent": "binance-alpha-radar-connectivity-test/0.4.1",
    "Accept": "application/json",
}

HEADERS_BINANCE_WEB3 = {
    "User-Agent": "binance-web3/1.4 (Skill)",
    "Accept": "application/json",
    "Accept-Encoding": "identity",
    "Content-Type": "application/json",
    "source": "agent",
}

SUPPORTED_CHAIN_IDS = {"1", "56", "8453", "CT_501", "501"}

# External fallback samples (ONLY used when Binance Alpha Token List yields no valid supported sample)
FALLBACK_EVM_CHAIN_ID = "56"
FALLBACK_EVM_CONTRACT = "0x0e09fabb73bd3ade0a17ecc321fd13a19e81ce82"  # CAKE on BSC
FALLBACK_EVM_SYMBOL = "CAKE"
FALLBACK_SOL_CONTRACT = "So11111111111111111111111111111111111111112"  # Wrapped SOL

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


@dataclass
class CheckResult:
    group: str
    name: str
    url: str
    method: str
    status_code: Optional[int]
    elapsed_ms: int
    bytes_size: int
    grade: str          # A / B / C / D / N/A (for SKIPPED)
    failure_type: str   # NONE | NETWORK_ERROR | GEO_BLOCK_451 | FORBIDDEN_403 | RATE_LIMIT_429 | UPSTREAM_5XX | PARAM_OR_CLIENT_4XX | INVALID_STRUCTURE | EMPTY_DATA | PARTIAL_FIELDS | SKIPPED
    ok: bool            # True when request succeeded with usable/valid structure (A, or B on HTTP 200)
    summary: str
    error: Optional[str] = None


def is_flag_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return False


def is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and val.strip() != "" and val.strip().lower() != "none"


def safe_cell(value: Any) -> str:
    text = str(value if value is not None else "-")
    return text.replace("|", "/").replace("\r", " ").replace("\n", " ").strip()


def normalize_alpha_pair(alpha_id: str, quote: str = "USDT") -> str:
    raw = str(alpha_id).strip()
    upper = raw.upper()
    if not upper.startswith("ALPHA_"):
        raw = f"ALPHA_{raw}"
        upper = raw.upper()
    if upper.endswith("USDT") or upper.endswith("USDC"):
        return raw
    return f"{raw}{quote}"


def evaluate_status(
    status_code: Optional[int],
    structure_ok: bool,
    has_data: bool = True,
    missing_fields: Optional[List[str]] = None,
) -> Tuple[str, str, bool]:
    """
    Unified (grade, failure_type, ok) evaluator:
    - C / ok=False: Network error, HTTP 451 (geo block), HTTP 403
    - D / ok=False: HTTP 4xx (other), or HTTP 200 with invalid JSON structure
    - B / ok=False: HTTP 429/5xx transient failure
    - B / ok=True : HTTP 200 + valid structure but empty data or missing optional fields
    - A / ok=True : HTTP 200 + valid structure + non-empty data + zero missing fields
    """
    if status_code is None:
        return "C", "NETWORK_ERROR", False
    if status_code == 451:
        return "C", "GEO_BLOCK_451", False
    if status_code == 403:
        return "C", "FORBIDDEN_403", False
    if status_code == 429:
        return "B", "RATE_LIMIT_429", False
    if status_code >= 500:
        return "B", "UPSTREAM_5XX", False
    if status_code >= 400:
        return "D", "PARAM_OR_CLIENT_4XX", False

    if not structure_ok:
        return "D", "INVALID_STRUCTURE", False
    if not has_data:
        return "B", "EMPTY_DATA", True
    if missing_fields:
        return "B", "PARTIAL_FIELDS", True
    return "A", "NONE", True


def evaluate_candle_list(status_code: Optional[int], raw_list: Any) -> Tuple[str, str, bool, bool]:
    """
    Distinguish invalid list/candle shape (INVALID_STRUCTURE) from empty list (EMPTY_DATA).
    Returns: (grade, failure_type, ok, valid_candles)
    """
    if not isinstance(raw_list, list):
        g, f, o = evaluate_status(status_code, False)
        return g, f, o, False
    if len(raw_list) == 0:
        g, f, o = evaluate_status(status_code, True, has_data=False)
        return g, f, o, False
    valid_candles = all(isinstance(c, list) and len(c) >= 6 for c in raw_list)
    if not valid_candles:
        g, f, o = evaluate_status(status_code, False)
        return g, f, o, False
    g, f, o = evaluate_status(status_code, True, has_data=True)
    return g, f, o, True


def do_request(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], int, int, Optional[Any], Optional[str]]:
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
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        raw_bytes = len(resp.content or b"")
        try:
            data = resp.json()
        except Exception:
            data = None
        if resp.status_code >= 400:
            snippet = (resp.text or "")[:180].replace("\n", " ")
            return resp.status_code, elapsed_ms, raw_bytes, data, f"HTTP {resp.status_code}: {snippet}"
        return resp.status_code, elapsed_ms, raw_bytes, data, None
    except requests.RequestException as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return None, elapsed_ms, 0, None, f"{type(exc).__name__}: {exc}"


def pick_valid_alpha_token(tokens: List[Any]) -> Optional[Dict[str, Any]]:
    """Select an active Alpha token on a supported chain with complete identity fields."""
    candidates: List[Dict[str, Any]] = []
    for item in tokens:
        if not isinstance(item, dict):
            continue
        if is_flag_true(item.get("offline")) or is_flag_true(item.get("offsell")):
            continue
        chain_str = str(item.get("chainId") or "").strip()
        if chain_str not in SUPPORTED_CHAIN_IDS:
            continue
        if not (
            is_nonempty_str(item.get("alphaId"))
            and is_nonempty_str(item.get("symbol"))
            and is_nonempty_str(item.get("contractAddress"))
        ):
            continue
        candidates.append(item)

    for c in candidates:
        if str(c.get("chainId")).strip() in ("56", "8453", "1"):
            return c
    return candidates[0] if candidates else None


def main() -> int:
    results: List[CheckResult] = []

    sample_source = "NON_ALPHA_FALLBACK"
    sample_alpha_id: Optional[str] = None
    sample_symbol: str = FALLBACK_EVM_SYMBOL
    sample_chain_id: str = FALLBACK_EVM_CHAIN_ID
    sample_contract: str = FALLBACK_EVM_CONTRACT
    sample_pool_gt: Optional[str] = None

    # Group 1: Binance Alpha (Token List, Ticker, Klines)
    alpha_list_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    sc, ms, bsz, data, err = do_request("GET", alpha_list_url)
    struct_ok = isinstance(data, dict) and data.get("code") == "000000" and isinstance(data.get("data"), list)
    tokens = data["data"] if struct_ok else []
    picked = pick_valid_alpha_token(tokens) if tokens else None

    if struct_ok and picked is not None:
        sample_source = "BINANCE_ALPHA"
        sample_alpha_id = str(picked["alphaId"]).strip()
        sample_symbol = str(picked["symbol"]).strip()
        sample_chain_id = str(picked["chainId"]).strip()
        sample_contract = str(picked["contractAddress"]).strip()

        ext_keys = ("price", "volume24h", "liquidity", "holders", "listingCex")
        present_ext = [k for k in ext_keys if picked.get(k) not in (None, "")]
        grade, ftype, ok = evaluate_status(sc, True, has_data=True)
        results.append(
            CheckResult(
                group="Binance Alpha",
                name="Token List",
                url=alpha_list_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=f"endpoint_ok=True, sample_ok=True, total={len(tokens)}, picked={sample_symbol} (alphaId={sample_alpha_id}, chain={sample_chain_id}), ext_coverage={len(present_ext)}/{len(ext_keys)}",
                error=err,
            )
        )
    elif struct_ok:
        grade, ftype, ok = evaluate_status(sc, True, has_data=False)
        results.append(
            CheckResult(
                group="Binance Alpha",
                name="Token List",
                url=alpha_list_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=f"endpoint_ok=True, sample_ok=False, total={len(tokens)}, 0 valid active samples on supported chains; using NON_ALPHA_FALLBACK ({FALLBACK_EVM_SYMBOL}).",
                error=err,
            )
        )
    else:
        grade, ftype, ok = evaluate_status(sc, False, has_data=False)
        results.append(
            CheckResult(
                group="Binance Alpha",
                name="Token List",
                url=alpha_list_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=f"Token List failed; switching downstream EVM checks to NON_ALPHA_FALLBACK ({FALLBACK_EVM_SYMBOL}).",
                error=err or "Invalid JSON structure",
            )
        )

    ticker_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/ticker"
    if sample_source == "BINANCE_ALPHA" and sample_alpha_id:
        pair_symbol = normalize_alpha_pair(sample_alpha_id)
        sc, ms, bsz, data, err = do_request("GET", ticker_url, params={"symbol": pair_symbol})
        td = data.get("data") if isinstance(data, dict) and data.get("code") == "000000" else None
        struct_ok_t = isinstance(td, dict)
        req_t = ("lastPrice", "volume", "quoteVolume")
        missing_t = [k for k in req_t if not struct_ok_t or td.get(k) in (None, "")]
        has_data_t = struct_ok_t and len(td) > 0
        grade, ftype, ok = evaluate_status(sc, struct_ok_t, has_data=has_data_t, missing_fields=missing_t if struct_ok_t else None)
        summary = f"symbol={pair_symbol}, lastPrice={td.get('lastPrice')}, quoteVol={td.get('quoteVolume')}, missing={missing_t}" if struct_ok_t else f"symbol={pair_symbol} invalid/empty"
        results.append(
            CheckResult(
                group="Binance Alpha",
                name="Ticker",
                url=ticker_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=summary,
                error=err,
            )
        )
    else:
        results.append(
            CheckResult(
                group="Binance Alpha",
                name="Ticker",
                url=ticker_url,
                method="GET",
                status_code=None,
                elapsed_ms=0,
                bytes_size=0,
                grade="N/A",
                failure_type="SKIPPED",
                ok=False,
                summary="Skipped: no valid BINANCE_ALPHA sample available",
                error="No valid Alpha sample",
            )
        )

    klines_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/klines"
    for iv in ("5m", "15m", "1h", "4h"):
        if sample_source == "BINANCE_ALPHA" and sample_alpha_id:
            pair_symbol = normalize_alpha_pair(sample_alpha_id)
            sc, ms, bsz, data, err = do_request("GET", klines_url, params={"symbol": pair_symbol, "interval": iv, "limit": 5})
            raw_list = data.get("data") if isinstance(data, dict) and data.get("code") == "000000" else None
            grade, ftype, ok, valid_candles = evaluate_candle_list(sc, raw_list)
            summary = f"symbol={pair_symbol}, candles={len(raw_list) if isinstance(raw_list, list) else 0}, shape_ok={valid_candles}"
            results.append(
                CheckResult(
                    group="Binance Alpha",
                    name=f"Klines ({iv})",
                    url=klines_url,
                    method="GET",
                    status_code=sc,
                    elapsed_ms=ms,
                    bytes_size=bsz,
                    grade=grade,
                    failure_type=ftype,
                    ok=ok,
                    summary=summary,
                    error=err,
                )
            )
        else:
            results.append(
                CheckResult(
                    group="Binance Alpha",
                    name=f"Klines ({iv})",
                    url=klines_url,
                    method="GET",
                    status_code=None,
                    elapsed_ms=0,
                    bytes_size=0,
                    grade="N/A",
                    failure_type="SKIPPED",
                    ok=False,
                    summary="Skipped: no valid BINANCE_ALPHA sample available",
                    error="No valid Alpha sample",
                )
            )

    # Group 2: Binance Web3 (Dynamic Info, Audit, Global BSC Feed)
    tag = f"[{sample_source}:{sample_symbol}]"

    dyn_url = "https://web3.binance.com/bapi/defi/v4/public/wallet-direct/buw/wallet/market/token/dynamic/info"
    sc, ms, bsz, data, err = do_request(
        "GET",
        dyn_url,
        headers=HEADERS_BINANCE_WEB3,
        params={"chainId": sample_chain_id, "contractAddress": sample_contract},
    )
    d = data.get("data") if isinstance(data, dict) and data.get("code") == "000000" else None
    struct_ok_d = isinstance(d, dict)
    observed_dyn_keys = ("price", "holders", "liquidity", "smartMoneyHolders", "devHoldingPercent")
    missing_dyn = [k for k in observed_dyn_keys if not struct_ok_d or d.get(k) in (None, "")]
    grade, ftype, ok = evaluate_status(sc, struct_ok_d, has_data=bool(d), missing_fields=missing_dyn if struct_ok_d and d else None)
    summary = (
        f"{tag} keys_present={len(observed_dyn_keys) - len(missing_dyn)}/{len(observed_dyn_keys)}, holders={d.get('holders')}, smartMoney={d.get('smartMoneyHolders')}, dev%={d.get('devHoldingPercent')}, missing={missing_dyn}"
        if struct_ok_d
        else f"{tag} Dynamic Info failed"
    )
    results.append(
        CheckResult(
            group="Binance Web3",
            name="Token Dynamic Info",
            url=dyn_url,
            method="GET",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=summary,
            error=err,
        )
    )

    audit_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/security/token/audit"
    sc, ms, bsz, data, err = do_request(
        "POST",
        audit_url,
        headers=HEADERS_BINANCE_WEB3,
        json_body={
            "binanceChainId": sample_chain_id,
            "contractAddress": sample_contract,
            "requestId": str(uuid.uuid4()),
        },
    )
    ad = data.get("data") if isinstance(data, dict) and data.get("code") == "000000" else None
    struct_ok_a = isinstance(ad, dict)
    grade, ftype, ok = evaluate_status(sc, struct_ok_a, has_data=bool(ad))
    summary = (
        f"{tag} keys={sorted(list(ad.keys()))[:8]}, hasResult={ad.get('hasResult')}, isSupported={ad.get('isSupported')}, riskLevel={ad.get('riskLevel')}"
        if struct_ok_a
        else f"{tag} Audit call failed"
    )
    results.append(
        CheckResult(
            group="Binance Web3",
            name="Token Audit",
            url=audit_url,
            method="POST",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=summary,
            error=err,
        )
    )

    sig_url = "https://web3.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/web/signal/smart-money/ai"
    sc, ms, bsz, data, err = do_request(
        "POST",
        sig_url,
        headers=HEADERS_BINANCE_WEB3,
        json_body={"smartSignalType": "", "page": 1, "pageSize": 10, "chainId": "56"},
    )
    sig_data = data.get("data") if isinstance(data, dict) and data.get("code") == "000000" else None
    struct_ok_s = isinstance(sig_data, list)
    has_sig = struct_ok_s and len(sig_data) > 0
    grade, ftype, ok = evaluate_status(sc, struct_ok_s, has_data=has_sig)
    summary = (
        f"[GLOBAL_BSC_FEED] valid_list=True, signals={len(sig_data)}"
        if struct_ok_s
        else "[GLOBAL_BSC_FEED] Signal feed failed"
    )
    results.append(
        CheckResult(
            group="Binance Web3",
            name="BSC Smart Money Feed (Global)",
            url=sig_url,
            method="POST",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=summary,
            error=err,
        )
    )

    # Group 3: GeckoTerminal (Networks, Token Pools, OHLCV)
    gt_net_url = "https://api.geckoterminal.com/api/v2/networks"
    sc, ms, bsz, data, err = do_request("GET", gt_net_url, params={"page": 1})
    nets = data.get("data") if isinstance(data, dict) else None
    struct_ok_gn = isinstance(nets, list)
    grade, ftype, ok = evaluate_status(sc, struct_ok_gn, has_data=bool(nets))
    results.append(
        CheckResult(
            group="GeckoTerminal",
            name="Networks",
            url=gt_net_url,
            method="GET",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=f"networks={len(nets)}" if struct_ok_gn else "Networks failed",
            error=err,
        )
    )

    gt_net = GT_CHAIN_MAP.get(sample_chain_id)
    if gt_net:
        gt_pools_url = f"https://api.geckoterminal.com/api/v2/networks/{gt_net}/tokens/{sample_contract}/pools"
        sc, ms, bsz, data, err = do_request("GET", gt_pools_url, params={"page": 1})
        pools = data.get("data") if isinstance(data, dict) else None
        struct_ok_gp = isinstance(pools, list)
        if struct_ok_gp:
            for pool in pools:
                if not isinstance(pool, dict):
                    continue
                attrs = pool.get("attributes")
                if not isinstance(attrs, dict):
                    continue
                addr = attrs.get("address")
                if is_nonempty_str(addr):
                    sample_pool_gt = addr.strip()
                    break
        grade, ftype, ok = evaluate_status(sc, struct_ok_gp, has_data=bool(sample_pool_gt))
        results.append(
            CheckResult(
                group="GeckoTerminal",
                name="Token Pools",
                url=gt_pools_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=f"{tag} pools={len(pools) if struct_ok_gp else 0} on {gt_net}, top_pool={sample_pool_gt}",
                error=err,
            )
        )
    else:
        results.append(
            CheckResult(
                group="GeckoTerminal",
                name="Token Pools",
                url="N/A",
                method="GET",
                status_code=None,
                elapsed_ms=0,
                bytes_size=0,
                grade="N/A",
                failure_type="SKIPPED",
                ok=False,
                summary=f"{tag} Skipped: unsupported chainId={sample_chain_id}",
                error="Unsupported chain",
            )
        )

    if sample_pool_gt and gt_net:
        gt_ohlcv_url = f"https://api.geckoterminal.com/api/v2/networks/{gt_net}/pools/{sample_pool_gt}/ohlcv/minute"
        sc, ms, bsz, data, err = do_request("GET", gt_ohlcv_url, params={"aggregate": 5, "limit": 5})
        d_obj = data.get("data") if isinstance(data, dict) and isinstance(data.get("data"), dict) else None
        a_obj = d_obj.get("attributes") if isinstance(d_obj, dict) and isinstance(d_obj.get("attributes"), dict) else None
        ohlcv_list = a_obj.get("ohlcv_list") if isinstance(a_obj, dict) else None
        grade, ftype, ok, valid_go = evaluate_candle_list(sc, ohlcv_list)
        results.append(
            CheckResult(
                group="GeckoTerminal",
                name="Pool OHLCV (5m)",
                url=gt_ohlcv_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=f"{tag} candles={len(ohlcv_list) if isinstance(ohlcv_list, list) else 0}, shape_ok={valid_go}",
                error=err,
            )
        )
    else:
        results.append(
            CheckResult(
                group="GeckoTerminal",
                name="Pool OHLCV (5m)",
                url="N/A",
                method="GET",
                status_code=None,
                elapsed_ms=0,
                bytes_size=0,
                grade="N/A",
                failure_type="SKIPPED",
                ok=False,
                summary=f"{tag} Skipped: no valid pool address returned",
                error="Missing pool address",
            )
        )

    # Group 4: DexScreener (Token Pairs & Search)
    ds_chain = DS_CHAIN_MAP.get(sample_chain_id)
    if ds_chain:
        ds_token_url = f"https://api.dexscreener.com/token-pairs/v1/{ds_chain}/{sample_contract}"
        sc, ms, bsz, data, err = do_request("GET", ds_token_url)
        struct_ok_ds = isinstance(data, list)
        valid_pairs = [p for p in data if isinstance(p, dict)] if struct_ok_ds else []
        p0 = valid_pairs[0] if valid_pairs else None
        missing_ds: List[str] = []
        if p0 is not None:
            liq_obj = p0.get("liquidity") if isinstance(p0.get("liquidity"), dict) else {}
            vol_obj = p0.get("volume") if isinstance(p0.get("volume"), dict) else {}
            txns_obj = p0.get("txns") if isinstance(p0.get("txns"), dict) else {}
            liq = liq_obj.get("usd")
            vol_m5 = vol_obj.get("m5")
            txns_m5 = txns_obj.get("m5")
            missing_ds = [k for k, v in (("liquidity.usd", liq), ("volume.m5", vol_m5), ("txns.m5", txns_m5)) if v is None]
            summary_ds = f"{tag} pairs={len(valid_pairs)}, liq_usd={liq}, vol_m5={vol_m5}, txns_m5={txns_m5}, missing={missing_ds}"
        else:
            summary_ds = f"{tag} pairs=0 on {ds_chain}"
        grade, ftype, ok = evaluate_status(sc, struct_ok_ds, has_data=(p0 is not None), missing_fields=missing_ds if p0 else None)
        results.append(
            CheckResult(
                group="DexScreener",
                name="Token Pairs",
                url=ds_token_url,
                method="GET",
                status_code=sc,
                elapsed_ms=ms,
                bytes_size=bsz,
                grade=grade,
                failure_type=ftype,
                ok=ok,
                summary=summary_ds,
                error=err,
            )
        )
    else:
        results.append(
            CheckResult(
                group="DexScreener",
                name="Token Pairs",
                url="N/A",
                method="GET",
                status_code=None,
                elapsed_ms=0,
                bytes_size=0,
                grade="N/A",
                failure_type="SKIPPED",
                ok=False,
                summary=f"{tag} Skipped: unsupported chainId={sample_chain_id}",
                error="Unsupported chain",
            )
        )

    ds_search_url = "https://api.dexscreener.com/latest/dex/search"
    sc, ms, bsz, data, err = do_request("GET", ds_search_url, params={"q": sample_symbol})
    pairs = data.get("pairs") if isinstance(data, dict) else None
    struct_ok_dss = isinstance(pairs, list)
    valid_search = [p for p in pairs if isinstance(p, dict)] if struct_ok_dss else []
    grade, ftype, ok = evaluate_status(sc, struct_ok_dss, has_data=bool(valid_search))
    results.append(
        CheckResult(
            group="DexScreener",
            name="Search",
            url=ds_search_url,
            method="GET",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=f"{tag} pairs={len(valid_search)}",
            error=err,
        )
    )

    # Group 5: GoPlus Security (EVM and Solana tested separately)
    evm_chain = sample_chain_id if sample_chain_id in ("1", "56", "8453") else FALLBACK_EVM_CHAIN_ID
    evm_contract = sample_contract if sample_chain_id in ("1", "56", "8453") else FALLBACK_EVM_CONTRACT
    evm_tag = tag if sample_chain_id in ("1", "56", "8453") else f"[NON_ALPHA_FALLBACK:{FALLBACK_EVM_SYMBOL}]"

    gp_evm_url = f"https://api.gopluslabs.io/api/v1/token_security/{evm_chain}"
    sc, ms, bsz, data, err = do_request("GET", gp_evm_url, params={"contract_addresses": evm_contract})
    api_code_ge = data.get("code") if isinstance(data, dict) else None
    api_msg_ge = data.get("message") if isinstance(data, dict) else None
    res_map = data.get("result") if isinstance(data, dict) and isinstance(data.get("result"), dict) else None
    token_sec = (res_map.get(evm_contract.lower()) or res_map.get(evm_contract)) if isinstance(res_map, dict) else None
    struct_ok_ge = isinstance(res_map, dict)
    has_ge = isinstance(token_sec, dict) and len(token_sec) > 0
    missing_ge = [k for k in ("is_honeypot", "holder_count") if not has_ge or token_sec.get(k) in (None, "")]
    grade, ftype, ok = evaluate_status(sc, struct_ok_ge, has_data=has_ge, missing_fields=missing_ge if has_ge else None)
    summary_ge = (
        f"{evm_tag} api_code={api_code_ge}, api_msg={api_msg_ge}, is_honeypot={token_sec.get('is_honeypot')}, buy_tax={token_sec.get('buy_tax')}, sell_tax={token_sec.get('sell_tax')}, holders={token_sec.get('holder_count')}, missing={missing_ge}"
        if has_ge
        else f"{evm_tag} api_code={api_code_ge}, api_msg={api_msg_ge}, GoPlus EVM empty/failed"
    )
    results.append(
        CheckResult(
            group="GoPlus",
            name="Token Security (EVM)",
            url=gp_evm_url,
            method="GET",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=summary_ge,
            error=err,
        )
    )

    sol_contract = sample_contract if sample_chain_id in ("CT_501", "501") else FALLBACK_SOL_CONTRACT
    sol_tag = tag if sample_chain_id in ("CT_501", "501") else "[SOLANA_FALLBACK:WSOL]"
    gp_sol_url = "https://api.gopluslabs.io/api/v1/solana/token_security"
    sc, ms, bsz, data, err = do_request("GET", gp_sol_url, params={"contract_addresses": sol_contract})
    api_code_gs = data.get("code") if isinstance(data, dict) else None
    api_msg_gs = data.get("message") if isinstance(data, dict) else None
    sol_res = data.get("result") if isinstance(data, dict) and isinstance(data.get("result"), dict) else None
    sol_entry = sol_res.get(sol_contract) if isinstance(sol_res, dict) else None
    struct_ok_gs = isinstance(data, dict) and isinstance(sol_res, dict)
    has_gs = isinstance(sol_entry, dict) and len(sol_entry) > 0
    grade, ftype, ok = evaluate_status(sc, struct_ok_gs, has_data=has_gs)
    summary_gs = (
        f"{sol_tag} [NEEDS_SCHEMA_REVIEW] api_code={api_code_gs}, api_msg={api_msg_gs}, keys={sorted(list(sol_entry.keys()))[:6]}"
        if has_gs
        else f"{sol_tag} api_code={api_code_gs}, api_msg={api_msg_gs}, GoPlus Solana empty/failed for exact key"
    )
    results.append(
        CheckResult(
            group="GoPlus",
            name="Token Security (Solana)",
            url=gp_sol_url,
            method="GET",
            status_code=sc,
            elapsed_ms=ms,
            bytes_size=bsz,
            grade=grade,
            failure_type=ftype,
            ok=ok,
            summary=summary_gs,
            error=err,
        )
    )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    report_payload = {
        "version": "0.4.1",
        "tested_at_utc": now_utc,
        "sample_context": {
            "sample_source": sample_source,
            "alpha_id": sample_alpha_id,
            "symbol": sample_symbol,
            "chain_id": sample_chain_id,
            "contract": sample_contract,
        },
        "results": [asdict(r) for r in results],
    }
    with open("connectivity_report.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# Phase 2 Connectivity Report (v0.4.1)",
        f"- Tested at: `{now_utc}`",
        f"- Sample source: **`{sample_source}`** (`{sample_symbol}`, `alphaId={sample_alpha_id}`, `chainId={sample_chain_id}`, `contract={sample_contract}`)",
        "- Grade legend: `A` = 核心接口结构有效且具备可用样本/数据（K 线仅验证数组形状，未做数值与时间序列清洗）；`B` = HTTP 200 空数据/部分字段缺失（`ok=True`）或 429/5xx 暂态失败（`ok=False`）；`C` = 网络/403/451 阻断；`D` = 结构异常/参数错误；`N/A` = 前置跳过。",
        "",
        "| Group | Check | Grade | OK | HTTP | Failure Type | Time (ms) | Bytes | Summary | Error |",
        "| --- | --- | :---: | :---: | :---: | --- | ---: | ---: | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {safe_cell(r.group)} | {safe_cell(r.name)} | **{safe_cell(r.grade)}** | `{r.ok}` | {r.status_code or 'ERR'} | `{safe_cell(r.failure_type)}` | {r.elapsed_ms} | {r.bytes_size} | {safe_cell(r.summary)} | {safe_cell(r.error)} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open("connectivity_report.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
