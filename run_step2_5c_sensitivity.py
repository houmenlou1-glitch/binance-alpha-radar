#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.5-C Read-Only Sensitivity Analysis Runner
Fetches stratified 4-chain 1h and 4h historical K-lines and runs full exploratory
cost, wash-threshold, momentum-threshold, and outlier-dependence sensitivity grids.

Strictly read-only; does NOT modify frozen Step 2.1–2.5-B baselines.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List

import requests

from radar.backtest import BacktestSpecConfig
from radar.ingestion import HEADERS_DEFAULT, TIMEOUT_SEC, build_base_snapshot, fetch_alpha_klines_with_fallback, utc_now_str
from radar.sensitivity import SENSITIVITY_VERSION, run_interval_sensitivity

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    return max(4, min(int(raw), 20))


def main() -> int:
    sample_limit = parse_sample_limit()
    now_ms = int(time.time() * 1000)
    tested_at_utc = utc_now_str()

    list_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    resp = requests.get(list_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
    resp.raise_for_status()
    raw_list = resp.json().get("data", [])

    per_chain = max(1, sample_limit // 4)
    buckets: Dict[str, List[Any]] = defaultdict(list)
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        s = build_base_snapshot(item, fetched_at=tested_at_utc)
        if s is not None and s.chain_family in CHAIN_FAMILIES:
            buckets[s.chain_family].append(s)

    samples = []
    for c in CHAIN_FAMILIES:
        samples.extend(buckets[c][:per_chain])

    series_1h: List[Dict[str, Any]] = []
    series_4h: List[Dict[str, Any]] = []
    for s in samples:
        rows_1h, _ = fetch_alpha_klines_with_fallback(s.alpha_id, "1h", limit=500, now_ms=now_ms)
        series_1h.append({"alpha_id": s.alpha_id, "symbol": s.symbol, "chain_family": s.chain_family, "candles": rows_1h})
        time.sleep(0.10)
        rows_4h, _ = fetch_alpha_klines_with_fallback(s.alpha_id, "4h", limit=500, now_ms=now_ms)
        series_4h.append({"alpha_id": s.alpha_id, "symbol": s.symbol, "chain_family": s.chain_family, "candles": rows_4h})
        time.sleep(0.10)

    res_1h = run_interval_sensitivity(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms)
    res_4h = run_interval_sensitivity(series_4h, interval="4h", horizon_hours=72, now_ms=now_ms)

    spec_cfg = BacktestSpecConfig()
    report = {
        "sensitivity_version": SENSITIVITY_VERSION,
        "tested_at_utc": tested_at_utc,
        "read_only": True,
        "analysis_type": "EXPLORATORY_SENSITIVITY_ONLY",
        "is_independent_validation": False,
        "config_status": "INITIAL_UNBACKTESTED_BASELINE",
        "frozen_spec_baseline": {"version": spec_cfg.config_version, "hash": spec_cfg.config_hash()},
        "momentum_definition": "frozen_baseline_24bar_close_return",
        "sample_tokens_count": len(samples),
        "intervals": [res_1h, res_4h],
    }

    with open("step2_5c_sensitivity_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.5-C Exploratory Sensitivity Analysis Report",
        f"- Tested At: `{tested_at_utc}` | Type: `EXPLORATORY_SENSITIVITY_ONLY` (`is_independent_validation: false`)",
        f"- Frozen Baseline: `Spec {spec_cfg.config_version}` (`{spec_cfg.config_hash()}`) | Momentum: `frozen_baseline_24bar_close_return`",
        f"- Sample Tokens: `{len(samples)}` across 4 chains",
    ]
    for iv in report["intervals"]:
        lines.append(f"\n## Interval `{iv['interval']}` (Horizon `{iv['horizon_hours']}h`)")
        lines.append("### Cost Sensitivity")
        for r in iv["cost_sensitivity"]:
            lines.append(
                f"- `{r['label']}` ({r['roundtrip_cost_bps']} bps RT): OOS `{r['oos_count']}`, "
                f"Net Mean `{r['net_mean_return_pct']}%`, Win `{r['net_win_rate_pct']}%`, "
                f"Portfolio Cum `{r['non_overlapping_net_cum_return_pct']}%`, MaxDD `{r['non_overlapping_net_max_drawdown_pct']}%`"
            )
        lines.append("### Wash Threshold Sensitivity")
        for r in iv["wash_threshold_sensitivity"]:
            lines.append(
                f"- `{r['label']}` ({r['spike_vol_ratio_threshold']}x): Flagged `{r['wash_flagged_oos_count']}`, "
                f"Clean `{r['wash_clean_oos_count']}`, Clean Net Mean `{r['wash_clean_net_mean_return_pct']}%`, "
                f"MaxDD `{r['wash_clean_max_dd_pct']}%`"
            )
        lines.append("### Momentum Filter (Frozen 24-Bar Window) & Outlier Dependence")
        for r in iv["momentum_filter_and_outlier_sensitivity"]:
            od = r["outlier_dependence"]
            lines.append(
                f"- `{r['label']}`: OOS `{r['oos_count']}`, Net Mean `{r['net_mean_return_pct']}%`, "
                f"Top1 Share `{od['top1_share_of_positive_pnl_pct']}%`, Top5%-Trimmed Net Mean `{od['top5pct_trimmed_net_mean_pct']}%`"
            )

    with open("step2_5c_sensitivity_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
