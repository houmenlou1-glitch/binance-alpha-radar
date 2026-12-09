#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.5-B Read-Only Walk-Forward Backtest Runner
Read-only, public endpoints only, zero secrets, zero trading permissions.
Replays ONLY TRUE_HISTORICAL_SERIES (1h and 4h Alpha K-lines) without lookahead.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List

import requests

from radar.backtest import build_backtest_report_payload, run_walk_forward_backtest
from radar.backtest_spec import BacktestSpecConfig
from radar.ingestion import (
    HEADERS_DEFAULT,
    TIMEOUT_SEC,
    build_base_snapshot,
    fetch_alpha_klines_with_fallback,
    to_float,
    utc_now_str,
)
from radar.models import TokenSnapshot
from radar.risk_wash import WashTradingConfig
from radar.scoring import ScoringConfig

CHAIN_FAMILIES = ("BSC", "Solana", "Base", "Ethereum")


def parse_sample_limit() -> int:
    raw = os.environ.get("SAMPLE_LIMIT", "").strip()
    if not raw:
        return 16
    val = int(raw)
    return max(4, min(val, 20))


def main() -> int:
    sample_limit = parse_sample_limit()
    spec_cfg = BacktestSpecConfig()
    scoring_cfg = ScoringConfig()
    wash_cfg = WashTradingConfig()
    fetched_at = utc_now_str()
    now_ms = int(time.time() * 1000)

    alpha_url = "https://www.binance.com/bapi/defi/v1/public/wallet-direct/buw/wallet/cex/alpha/all/token/list"
    resp = requests.get(alpha_url, headers=HEADERS_DEFAULT, timeout=TIMEOUT_SEC)
    data = resp.json() if resp.status_code == 200 else None
    if resp.status_code != 200 or not isinstance(data, dict) or data.get("code") != "000000" or not isinstance(data.get("data"), list):
        print(f"FATAL: Alpha Token List failed status={resp.status_code}")
        return 1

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

    series_1h: List[Dict[str, Any]] = []
    series_4h: List[Dict[str, Any]] = []
    for s in samples:
        r1h, _ = fetch_alpha_klines_with_fallback(s.alpha_id, "1h", limit=500, now_ms=now_ms)
        series_1h.append({"alpha_id": s.alpha_id, "symbol": s.symbol, "chain_family": s.chain_family, "candles": r1h})
        time.sleep(0.20)

        r4h, _ = fetch_alpha_klines_with_fallback(s.alpha_id, "4h", limit=500, now_ms=now_ms)
        series_4h.append({"alpha_id": s.alpha_id, "symbol": s.symbol, "chain_family": s.chain_family, "candles": r4h})
        time.sleep(0.20)

    summaries = [
        run_walk_forward_backtest(series_1h, interval="1h", horizon_hours=24, now_ms=now_ms, spec_cfg=spec_cfg, wash_cfg=wash_cfg),
        run_walk_forward_backtest(series_4h, interval="4h", horizon_hours=72, now_ms=now_ms, spec_cfg=spec_cfg, wash_cfg=wash_cfg),
    ]

    report = build_backtest_report_payload(
        summaries=summaries,
        spec_cfg=spec_cfg,
        scoring_cfg=scoring_cfg,
        wash_cfg=wash_cfg,
        tested_at_utc=utc_now_str(),
    )
    with open("step2_5_backtest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.5-B Walk-Forward Backtest Report (No-Lookahead)",
        f"- Tested at: `{report['tested_at_utc']}` | Spec: `{spec_cfg.config_version}` (`{spec_cfg.config_hash()}`)",
        f"- Cost Model: `30 bps` fee + `50 bps` slippage per side (`160 bps` round-trip, deducted once)",
        f"- Excluded (`POINT_IN_TIME_ONLY`): `{', '.join(report['point_in_time_only_excluded'])}`",
        f"- Portfolio Risk Note: `{report['methodology_revision_note']}`",
        "",
    ]
    for iv in report["intervals"]:
        om = iv["oos_metrics"]
        lines.extend([
            f"## Interval `{iv['interval']}` (Horizon `{iv['horizon_hours']}h`) — Status: `{iv['status']}`",
            f"- Tokens: total `{iv['total_tokens']}`, valid `{iv['valid_tokens']}`, excluded `{iv['excluded_tokens']}`",
            f"- Observations: total `{iv['total_observations']}` (Train `{iv['train_count']}` / OOS `{iv['oos_count']}`, overlapping=`{om['overlapping_observations']}`)",
            f"- Train Window: `{iv['train_window_utc']}` | OOS Window: `{iv['oos_window_utc']}`",
            f"- Trade-Level OOS: Gross Mean `{om['gross_mean_return_pct']}%` | Net Mean `{om['net_mean_return_pct']}%` | Token-Clustered Net Mean `{om['token_clustered_net_mean_pct']}%` | Net Win Rate `{om['net_win_rate_pct']}%` | P/L Ratio `{om['net_profit_loss_ratio']}`",
            f"- Non-Overlapping Equal-Weight Portfolio OOS: Steps `{om['non_overlapping_rebalance_steps']}` | Cum Return `{om['non_overlapping_net_cum_return_pct']}%` | Max DD `{om['non_overlapping_net_max_drawdown_pct']}%`",
            f"- FPR / Miss Rate / Lead Time: `{iv['false_positive_rate']}` / `{iv['miss_rate']}` / `{iv['risk_lead_time']}`",
            "",
        ])

    with open("step2_5_backtest_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("STEP 2.5-B BACKTEST COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
