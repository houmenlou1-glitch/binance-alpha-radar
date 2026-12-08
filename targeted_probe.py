#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Phase 3 Step 1.5: Targeted P0 Probe
Read-only, zero secrets, zero WxPusher, zero trading permissions.

Investigates ONLY two P0 questions before Phase 3 Step 2:
1. Probe A: Why Base chain Alpha K-lines returned 0/5 (20x invalid_struct)
2. Probe B: DexScreener vs GeckoTerminal pool/liquidity/volume.m5 cross-validation
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

TIMEOUT_SEC = 15
HEADERS_DEFAULT = {
    "User-Agent": "binance-alpha-radar-targeted-probe/1.0",
    "Accept": "application/json",
}

CHAIN_FAMILY_MAP = {
    "56": "BSC",
    "CT_501": "Solana",
    "501": "Solana",
    "8453": "Base",
    "1": "Ethereum",
}
CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")
DS_CHAIN_MAP = {"1": "ethereum", "56": "bsc", "8453": "base", "CT_501": "solana", "501": "solana"}
GT_CHAIN_MAP = {"1": "eth", "56": "bsc", "8453": "base", "CT_501": "solana", "501": "solana"}

SLEEP_BINANCE = 0.25
SLEEP_DS = 0.30
SLEEP_GT = 7.00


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


def to_float(val: Any) -> Optional[float]:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def normalize_alpha_pair(alpha_id: str, quote: str = "USDT") -> str:
    symbol = str(alpha_id).strip().upper()
    if not symbol.startswith("ALPHA_"):
        symbol = f"ALPHA_{symbol}"
    if symbol.endswith(("USDT", "USDC")):
        return symbol
    return f"{symbol}{quote.upper()}"


def do_request(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    retry_429_wait: float = 0.0,
) -> Dict[str, Any]:
    attempts = 2 if retry_429_wait > 0 else 1
    last_res: Dict[str, Any] = {}
    for attempt in range(attempts):
        start = time.perf_counter()
        try:
            resp = requests.get(url, headers=HEADERS_DEFAULT, params=params, timeout=TIMEOUT_SEC)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            try:
                data = resp.json()
            except Exception:
                data = None
            raw_preview = (resp.text or "")[:300].replace("\n", " ")
            last_res = {
                "status_code": resp.status_code,
                "elapsed_ms": elapsed_ms,
                "content_type": resp.headers.get("Content-Type"),
                "data": data,
                "raw_preview": raw_preview,
                "error": None if resp.status_code < 400 else f"HTTP {resp.status_code}",
                "attempts": attempt + 1,
            }
            if resp.status_code == 429 and attempt + 1 < attempts:
                time.sleep(retry_429_wait)
                continue
            return last_res
        except requests.RequestException as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            last_res = {
                "status_code": None,
                "elapsed_ms": elapsed_ms,
                "content_type": None,
                "data": None,
                "raw_preview": "",
                "error": f"{type(exc).__name__}: {exc}",
                "attempts": attempt + 1,
            }
            return last_res
    return last_res


def summarize_binance_resp(res: Dict[str, Any]) -> Dict[str, Any]:
    data = res.get("data")
    out: Dict[str, Any] = {
        "status_code": res.get("status_code"),
        "elapsed_ms": res.get("elapsed_ms"),
        "content_type": res.get("content_type"),
        "error": res.get("error"),
    }
    if isinstance(data, dict):
        out["json_keys"] = sorted(list(data.keys()))[:12]
        out["code"] = data.get("code")
        out["message"] = data.get("message")
        out["messageDetail"] = data.get("messageDetail")
        d_val = data.get("data")
        out["data_type"] = type(d_val).__name__
        if isinstance(d_val, list):
            out["data_len"] = len(d_val)
            out["sample_item"] = d_val[0] if d_val else None
        elif isinstance(d_val, dict):
            out["data_keys"] = sorted(list(d_val.keys()))[:15]
        else:
            out["data_val"] = d_val
    else:
        out["raw_preview"] = res.get("raw_preview")
    return out


def select_best_ds_pool(pairs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [p for p in pairs if isinstance(p, dict)]
    if not valid:
        return None
    return max(valid, key=lambda p: to_float((p.get("liquidity") or {}).get("usd")) or -1.0)


def select_best_gt_pool(pools: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(pools, list) or not pools:
        return None
    best = None
    best_res = -1.0
    for pl in pools:
        if not isinstance(pl, dict):
            continue
        attrs = pl.get("attributes") if isinstance(pl.get("attributes"), dict) else {}
        res_usd = to_float(attrs.get("reserve_in_usd"))
        if res_usd is not None and res_usd > best_res and is_nonempty_str(attrs.get("address")):
            best_res = res_usd
            best = pl
    return best


def run_probe() -> int:
    alpha_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    alpha_res = do_request(alpha_url)
    alpha_data = alpha_res.get("data")
    if alpha_res.get("status_code") != 200 or not isinstance(alpha_data, dict) or not isinstance(alpha_data.get("data"), list):
        err_payload = {"status": "FAILED", "reason": "Alpha Token List unavailable", "res": summarize_binance_resp(alpha_res)}
        with open("probe_report.json", "w", encoding="utf-8") as f:
            json.dump(err_payload, f, ensure_ascii=False, indent=2)
        with open("probe_report.md", "w", encoding="utf-8") as f:
            f.write(f"# Phase 3 Step 1.5 Probe — FAILED\n`{err_payload}`\n")
        return 1

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in alpha_data["data"]:
        if not isinstance(t, dict):
            continue
        if is_flag_true(t.get("offline")) or is_flag_true(t.get("offsell")) or is_flag_true(t.get("listingCex")) or is_flag_true(t.get("stockState")):
            continue
        fam = CHAIN_FAMILY_MAP.get(str(t.get("chainId") or "").strip())
        if not fam:
            continue
        if not (is_nonempty_str(t.get("alphaId")) and is_nonempty_str(t.get("symbol")) and is_nonempty_str(t.get("contractAddress"))):
            continue
        by_family[fam].append(t)

    for fam in by_family:
        by_family[fam].sort(key=lambda x: to_float(x.get("volume24h")) or 0.0, reverse=True)

    # --- PROBE A: Base Chain K-line Diagnosis (5 Base + 1 BSC + 1 Solana controls) ---
    probe_a_tokens: List[Tuple[str, Dict[str, Any]]] = [("Base", t) for t in by_family["Base"][:5]]
    if by_family["BSC"]:
        probe_a_tokens.append(("BSC_CTRL", by_family["BSC"][0]))
    if by_family["Solana"]:
        probe_a_tokens.append(("SOL_CTRL", by_family["Solana"][0]))

    kline_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/klines"
    ticker_url = "https://www.binance.com/bapi/defi/v1/public/alpha-trade/ticker"
    probe_a_results: List[Dict[str, Any]] = []

    for label, t in probe_a_tokens:
        alpha_id = str(t["alphaId"]).strip()
        usdt_sym = normalize_alpha_pair(alpha_id, "USDT")
        usdc_sym = normalize_alpha_pair(alpha_id, "USDC")

        r_k_usdt = do_request(kline_url, params={"symbol": usdt_sym, "interval": "1h", "limit": 5})
        time.sleep(SLEEP_BINANCE)
        r_k_usdc = do_request(kline_url, params={"symbol": usdc_sym, "interval": "1h", "limit": 5})
        time.sleep(SLEEP_BINANCE)
        r_tick = do_request(ticker_url, params={"symbol": usdt_sym})
        time.sleep(SLEEP_BINANCE)

        probe_a_results.append({
            "group": label,
            "symbol": t.get("symbol"),
            "alphaId": alpha_id,
            "chainId": str(t.get("chainId")),
            "contractAddress": t.get("contractAddress"),
            "volume24h": to_float(t.get("volume24h")),
            "usdt_pair": usdt_sym,
            "klines_1h_usdt": summarize_binance_resp(r_k_usdt),
            "klines_1h_usdc": summarize_binance_resp(r_k_usdc),
            "ticker_usdt": summarize_binance_resp(r_tick),
        })

    # --- PROBE B: DexScreener vs GeckoTerminal Cross-Validation ---
    # Fetch 1 DexScreener batch per chain (up to 7 top tokens per chain) to inspect volume.m5 coverage + pick 8 tokens for GT cross-check
    ds_inspected: List[Dict[str, Any]] = []
    for fam in CHAIN_FAMILIES:
        subset = by_family[fam][:7]
        if not subset:
            continue
        ds_chain = DS_CHAIN_MAP[str(subset[0]["chainId"]).strip()]
        addrs = [str(x["contractAddress"]).strip() for x in subset]
        ds_res = do_request(f"https://api.dexscreener.com/tokens/v1/{ds_chain}/{','.join(addrs)}")
        time.sleep(SLEEP_DS)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        if ds_res.get("status_code") == 200 and isinstance(ds_res.get("data"), list):
            for p in ds_res["data"]:
                if not isinstance(p, dict):
                    continue
                bt = p.get("baseToken") if isinstance(p.get("baseToken"), dict) else {}
                b_addr = bt.get("address").strip().lower() if is_nonempty_str(bt.get("address")) else None
                if b_addr:
                    grouped[b_addr].append(p)
        for t in subset:
            c_addr = str(t["contractAddress"]).strip()
            plist = grouped.get(c_addr.lower(), [])
            best = select_best_ds_pool(plist)
            vol_dict = best.get("volume") if best and isinstance(best.get("volume"), dict) else {}
            txns_m5 = (best.get("txns") or {}).get("m5") if best and isinstance(best.get("txns"), dict) else {}
            ds_inspected.append({
                "family": fam,
                "chainId": str(t["chainId"]).strip(),
                "symbol": t["symbol"],
                "contractAddress": c_addr,
                "alpha_vol24h": to_float(t.get("volume24h")),
                "alpha_liq": to_float(t.get("liquidity")),
                "ds_pool_count": len(plist),
                "ds_best_pool": best.get("pairAddress") if best else None,
                "ds_dex_id": best.get("dexId") if best else None,
                "ds_quote_symbol": ((best.get("quoteToken") or {}).get("symbol")) if best else None,
                "ds_liq_usd": to_float((best.get("liquidity") or {}).get("usd")) if best else None,
                "ds_vol_m5": to_float(vol_dict.get("m5")) if vol_dict else None,
                "ds_vol_keys": sorted(list(vol_dict.keys())) if vol_dict else [],
                "ds_vol_h1": to_float(vol_dict.get("h1")) if vol_dict else None,
                "ds_vol_h24": to_float(vol_dict.get("h24")) if vol_dict else None,
                "ds_txns_m5_buys": (txns_m5 or {}).get("buys"),
                "ds_txns_m5_sells": (txns_m5 or {}).get("sells"),
            })

    # Select up to 8 tokens (2 per chain: 1 with vol_m5 present if available + 1 with vol_m5 missing if available)
    gt_cross_targets: List[Dict[str, Any]] = []
    for fam in CHAIN_FAMILIES:
        fam_items = [x for x in ds_inspected if x["family"] == fam and x["ds_best_pool"]]
        with_m5 = [x for x in fam_items if x["ds_vol_m5"] is not None]
        no_m5 = [x for x in fam_items if x["ds_vol_m5"] is None]
        chosen: List[Dict[str, Any]] = []
        if with_m5:
            chosen.append(with_m5[0])
        if no_m5:
            chosen.append(no_m5[0])
        for x in fam_items:
            if len(chosen) >= 2:
                break
            if x not in chosen:
                chosen.append(x)
        gt_cross_targets.extend(chosen[:2])

    probe_b_cross: List[Dict[str, Any]] = []
    for item in gt_cross_targets:
        gt_net = GT_CHAIN_MAP[item["chainId"]]
        p_url = f"https://api.geckoterminal.com/api/v2/networks/{gt_net}/tokens/{item['contractAddress']}/pools"
        gt_res = do_request(p_url, params={"page": 1}, retry_429_wait=15.0)
        time.sleep(SLEEP_GT)

        sc = gt_res.get("status_code")
        gt_status = "OK" if sc == 200 else ("RATE_LIMITED_429" if sc == 429 else f"ERR_{sc}")
        best_gt = None
        gt_pool_count = 0
        if sc == 200 and isinstance(gt_res.get("data"), dict) and isinstance(gt_res["data"].get("data"), list):
            pools = gt_res["data"]["data"]
            gt_pool_count = len(pools)
            best_gt = select_best_gt_pool(pools)

        attrs = best_gt.get("attributes") if best_gt and isinstance(best_gt.get("attributes"), dict) else {}
        gt_addr = attrs.get("address")
        gt_liq = to_float(attrs.get("reserve_in_usd"))
        gt_vol_obj = attrs.get("volume_usd") if isinstance(attrs.get("volume_usd"), dict) else {}
        gt_vol_m5 = to_float(gt_vol_obj.get("m5"))
        gt_vol_h24 = to_float(gt_vol_obj.get("h24"))

        same_pool = (
            is_nonempty_str(item["ds_best_pool"])
            and is_nonempty_str(gt_addr)
            and item["ds_best_pool"].strip().lower() == gt_addr.strip().lower()
        )
        liq_ratio = (
            round(item["ds_liq_usd"] / gt_liq, 3)
            if (item["ds_liq_usd"] is not None and gt_liq is not None and gt_liq > 0)
            else None
        )
        probe_b_cross.append({
            **item,
            "gt_status": gt_status,
            "gt_attempts": gt_res.get("attempts"),
            "gt_pool_count": gt_pool_count,
            "gt_best_pool": gt_addr,
            "gt_pool_name": attrs.get("name"),
            "gt_liq_usd": gt_liq,
            "gt_vol_m5": gt_vol_m5,
            "gt_vol_h24": gt_vol_h24,
            "same_top_pool": same_pool,
            "ds_gt_liq_ratio": liq_ratio,
        })

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    payload = {
        "version": "step1.5-probe-1.0",
        "tested_at_utc": now_utc,
        "probe_a_base_klines": probe_a_results,
        "probe_b_ds_sample": ds_inspected,
        "probe_b_ds_vs_gt": probe_b_cross,
    }
    with open("probe_report.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# Phase 3 Step 1.5: Targeted P0 Probe Report",
        f"- Tested at: `{now_utc}`",
        "",
        "## Probe A: Base 链 Binance Alpha K 线故障诊断",
        "| Group | Symbol | AlphaID | USDT 1h HTTP/Code/Type | USDC 1h HTTP/Code/Type | Ticker HTTP/Code |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in probe_a_results:
        ku = r["klines_1h_usdt"]
        kc = r["klines_1h_usdc"]
        tk = r["ticker_usdt"]
        ku_str = f"{ku['status_code']} / {ku.get('code')} / {ku.get('data_type')} (len={ku.get('data_len', '-')}, msg={ku.get('message')})"
        kc_str = f"{kc['status_code']} / {kc.get('code')} / {kc.get('data_type')} (len={kc.get('data_len', '-')})"
        tk_str = f"{tk['status_code']} / {tk.get('code')} / {tk.get('data_type')}"
        lines.append(f"| {r['group']} | `{r['symbol']}` | `{r['alphaId']}` | {ku_str} | {kc_str} | {tk_str} |")

    lines += [
        "",
        "## Probe B: DexScreener vs GeckoTerminal 交叉验证",
        "| Chain | Symbol | DS PoolCount | DS Liq($) | GT Status | GT Liq($) | SamePool | DS/GT LiqRatio | DS vol.m5 | DS txns.m5 (B/S) | GT vol.m5 |",
        "| --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | ---: |",
    ]
    for c in probe_b_cross:
        ds_l = f"{c['ds_liq_usd']:,.0f}" if c["ds_liq_usd"] is not None else "N/A"
        gt_l = f"{c['gt_liq_usd']:,.0f}" if c["gt_liq_usd"] is not None else "N/A"
        d_m5 = f"{c['ds_vol_m5']:,.1f}" if c["ds_vol_m5"] is not None else "None"
        g_m5 = f"{c['gt_vol_m5']:,.1f}" if c["gt_vol_m5"] is not None else "None"
        tx_str = f"{c['ds_txns_m5_buys']}/{c['ds_txns_m5_sells']}"
        ratio_str = f"{c['ds_gt_liq_ratio']:.2f}x" if c["ds_gt_liq_ratio"] is not None else "N/A"
        lines.append(
            f"| {c['family']} | `{c['symbol']}` | {c['ds_pool_count']} | {ds_l} | {c['gt_status']} | {gt_l} | {c['same_top_pool']} | {ratio_str} | {d_m5} | {tx_str} | {g_m5} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open("probe_report.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    print(md_text)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_probe())
