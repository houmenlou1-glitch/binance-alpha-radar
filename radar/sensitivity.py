#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.5-C Exploratory Sensitivity Analysis
Strictly read-only, no-lookahead, and NEVER modifies frozen Step 2.1–2.5-B baselines.

Labels all outputs EXPLORATORY_SENSITIVITY_ONLY (not independent OOS validation).
Separates 1h (24h horizon) and 4h (72h horizon), evaluates full cost/threshold grids
without cherry-picking, and measures outlier dependence on extreme tail winners.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from radar.backtest import (
    INTERVAL_MS,
    BacktestObservation,
    BacktestSpecConfig,
    compute_roundtrip_net_return,
    run_walk_forward_backtest,
    summarize_returns,
    validate_and_clean_candles,
)
from radar.risk_wash import WashTradingConfig

SENSITIVITY_VERSION = "2.5C-1.0"
COST_GRID_BPS: Tuple[Tuple[float, float, str], ...] = (
    (10.0, 20.0, "low_cost_60bps_rt"),
    (30.0, 50.0, "frozen_baseline_160bps_rt"),
    (50.0, 100.0, "high_stress_300bps_rt"),
)
WASH_SPIKE_GRID: Tuple[Tuple[float, str], ...] = (
    (3.0, "strict_3x"),
    (5.0, "frozen_baseline_5x"),
    (8.0, "loose_8x"),
)
MOMENTUM_FILTER_GRID: Tuple[Tuple[float, str], ...] = (
    (0.0, "all_observations_baseline"),
    (50.0, "momentum_ge_50"),
    (70.0, "momentum_ge_70"),
)


def compute_outlier_dependence(net_returns_pct: List[float]) -> Dict[str, Any]:
    """
    Measures whether OOS net return relies heavily on a few extreme winning trades.
    """
    if not net_returns_pct:
        return {
            "count": 0,
            "top1_trade_net_return_pct": "NOT_EVALUABLE",
            "top1_share_of_positive_pnl_pct": "NOT_EVALUABLE",
            "top5pct_trimmed_net_mean_pct": "NOT_EVALUABLE",
        }
    sorted_desc = sorted(net_returns_pct, reverse=True)
    pos_sum = sum(x for x in sorted_desc if x > 0)
    top1 = sorted_desc[0]
    top1_share: Any = round((top1 / pos_sum) * 100.0, 2) if (pos_sum > 0 and top1 > 0) else "NOT_EVALUABLE"

    trim_n = max(1, int(len(sorted_desc) * 0.05))
    trimmed = sorted_desc[trim_n:]
    trimmed_mean: Any = round(sum(trimmed) / len(trimmed), 4) if trimmed else "NOT_EVALUABLE"

    return {
        "count": len(net_returns_pct),
        "top1_trade_net_return_pct": round(top1, 4),
        "top1_share_of_positive_pnl_pct": top1_share,
        "top5pct_trimmed_net_mean_pct": trimmed_mean,
    }


def _extract_oos_observations(
    token_series: List[Dict[str, Any]],
    *,
    interval: str,
    horizon_hours: int,
    now_ms: int,
    spec_cfg: BacktestSpecConfig,
) -> List[BacktestObservation]:
    """
    Reconstructs OOS BacktestObservation list using the exact frozen Step 2.5-B
    no-lookahead rules for momentum-threshold & outlier-dependence slicing.
    """
    interval_ms = INTERVAL_MS[interval]
    horizon_bars = max(1, (horizon_hours * 3_600_000) // interval_ms)
    min_hist = 25

    all_obs: List[BacktestObservation] = []
    for item in token_series:
        ok_c, candles, _ = validate_and_clean_candles(item.get("candles", []), interval, now_ms)
        if not ok_c or len(candles) < min_hist + horizon_bars + 2:
            continue
        for idx in range(min_hist - 1, len(candles) - horizon_bars):
            entry_c = candles[idx]
            exit_c = candles[idx + horizon_bars]
            entry_p = float(entry_c[4])
            exit_p = float(exit_c[4])
            if entry_p <= 0 or exit_p <= 0:
                continue
            hist = candles[max(0, idx - 24) : idx + 1]
            c_prev6 = float(hist[-7][4]) if len(hist) >= 7 else float(hist[0][4])
            ret_6 = ((entry_p - c_prev6) / c_prev6) * 100.0 if c_prev6 > 0 else 0.0
            mom_score = max(0.0, min(100.0, 50.0 + ret_6 * 2.0))
            gross_pct = ((exit_p - entry_p) / entry_p) * 100.0
            _, net_pct = compute_roundtrip_net_return(
                entry_p,
                exit_p,
                fee_bps_per_side=spec_cfg.fee_bps_per_side,
                slippage_bps_per_side=spec_cfg.slippage_bps_per_side,
            )
            all_obs.append(
                BacktestObservation(
                    alpha_id=str(item["alpha_id"]),
                    symbol=str(item["symbol"]),
                    chain_family=str(item["chain_family"]),
                    interval=interval,
                    decision_ts_ms=int(entry_c[6]),
                    decision_utc="",
                    horizon_hours=horizon_hours,
                    entry_price=entry_p,
                    exit_price=exit_p,
                    momentum_score=round(mom_score, 2),
                    continuity_score=0.0,
                    wash_1h_spike_ratio=None,
                    wash_1h_flagged=False,
                    gross_return_pct=round(gross_pct, 4),
                    net_return_pct=round(net_pct, 4),
                    split="ALL",
                )
            )
    if not all_obs:
        return []
    all_obs.sort(key=lambda o: (o.decision_ts_ms, o.alpha_id))
    split_idx = int(len(all_obs) * spec_cfg.train_ratio)
    return all_obs[split_idx:]


def run_interval_sensitivity(
    token_series: List[Dict[str, Any]],
    *,
    interval: str,
    horizon_hours: int,
    now_ms: int,
) -> Dict[str, Any]:
    """
    Runs full exploratory sensitivity grids for a single interval (1h or 4h):
      - Cost grid (fee + slippage)
      - Wash spike threshold grid
      - Momentum filter grid + outlier dependence
    """
    base_spec = BacktestSpecConfig()
    base_wash = WashTradingConfig()

    cost_rows: List[Dict[str, Any]] = []
    for fee_bps, slip_bps, label in COST_GRID_BPS:
        scfg = BacktestSpecConfig(fee_bps_per_side=fee_bps, slippage_bps_per_side=slip_bps)
        summ = run_walk_forward_backtest(
            token_series,
            interval=interval,
            horizon_hours=horizon_hours,
            now_ms=now_ms,
            spec_cfg=scfg,
            wash_cfg=base_wash,
        )
        oos = summ.oos_metrics
        cost_rows.append({
            "label": label,
            "is_frozen_baseline": (fee_bps == base_spec.fee_bps_per_side and slip_bps == base_spec.slippage_bps_per_side),
            "roundtrip_cost_bps": 2.0 * (fee_bps + slip_bps),
            "oos_count": oos.get("count", 0),
            "gross_mean_return_pct": oos.get("gross_mean_return_pct"),
            "net_mean_return_pct": oos.get("net_mean_return_pct"),
            "net_win_rate_pct": oos.get("net_win_rate_pct"),
            "non_overlapping_net_cum_return_pct": oos.get("non_overlapping_net_cum_return_pct"),
            "non_overlapping_net_max_drawdown_pct": oos.get("non_overlapping_net_max_drawdown_pct"),
        })

    wash_rows: List[Dict[str, Any]] = []
    for spike_thr, label in WASH_SPIKE_GRID:
        wcfg = WashTradingConfig(spike_vol_ratio_threshold=spike_thr)
        summ = run_walk_forward_backtest(
            token_series,
            interval=interval,
            horizon_hours=horizon_hours,
            now_ms=now_ms,
            spec_cfg=base_spec,
            wash_cfg=wcfg,
        )
        clean = summ.wash_clean_oos_metrics
        flagged = summ.wash_flagged_oos_metrics
        wash_rows.append({
            "label": label,
            "is_frozen_baseline": (spike_thr == base_wash.spike_vol_ratio_threshold),
            "spike_vol_ratio_threshold": spike_thr,
            "wash_flagged_oos_count": flagged.get("count", 0),
            "wash_clean_oos_count": clean.get("count", 0),
            "wash_clean_net_mean_return_pct": clean.get("net_mean_return_pct"),
            "wash_clean_non_overlapping_cum_return_pct": clean.get("non_overlapping_net_cum_return_pct"),
            "wash_clean_max_dd_pct": clean.get("non_overlapping_net_max_drawdown_pct"),
        })

    oos_obs = _extract_oos_observations(
        token_series,
        interval=interval,
        horizon_hours=horizon_hours,
        now_ms=now_ms,
        spec_cfg=base_spec,
    )
    momentum_rows: List[Dict[str, Any]] = []
    for min_mom, label in MOMENTUM_FILTER_GRID:
        subset = [o for o in oos_obs if o.momentum_score >= min_mom]
        m = summarize_returns(subset)
        outliers = compute_outlier_dependence([o.net_return_pct for o in subset])
        momentum_rows.append({
            "label": label,
            "is_frozen_baseline": (min_mom == 0.0),
            "min_momentum_score": min_mom,
            "oos_count": m.get("count", 0),
            "net_mean_return_pct": m.get("net_mean_return_pct"),
            "net_win_rate_pct": m.get("net_win_rate_pct"),
            "non_overlapping_net_cum_return_pct": m.get("non_overlapping_net_cum_return_pct"),
            "non_overlapping_net_max_drawdown_pct": m.get("non_overlapping_net_max_drawdown_pct"),
            "outlier_dependence": outliers,
        })

    return {
        "interval": interval,
        "horizon_hours": horizon_hours,
        "analysis_type": "EXPLORATORY_SENSITIVITY_ONLY",
        "is_independent_validation": False,
        "cost_sensitivity": cost_rows,
        "wash_threshold_sensitivity": wash_rows,
        "momentum_filter_and_outlier_sensitivity": momentum_rows,
    }
