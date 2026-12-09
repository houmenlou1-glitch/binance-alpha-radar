#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.5-C Exploratory Sensitivity Analysis
Strictly read-only, no-lookahead, and NEVER modifies frozen Step 2.1–2.5-B baselines.

Labels all outputs EXPLORATORY_SENSITIVITY_ONLY (not independent OOS validation).
Separates 1h (24h horizon) and 4h (72h horizon), evaluates full cost/threshold grids
without cherry-picking, and measures outlier dependence on extreme tail winners.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from radar.backtest import (
    INTERVAL_MS,
    BacktestObservation,
    BacktestSpecConfig,
    _compute_history_features,
    compute_roundtrip_net_return,
    run_walk_forward_backtest,
    slice_klines_no_lookahead,
    summarize_returns,
    validate_and_clean_candles,
)
from radar.risk_wash import WashTradingConfig

SENSITIVITY_VERSION = "2.5C-1.1"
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
    wash_cfg: WashTradingConfig | None = None,
) -> List[BacktestObservation]:
    """
    Reconstructs OOS BacktestObservation list using the exact frozen Step 2.5-B
    no-lookahead rules and `_compute_history_features()` (24-bar momentum window)
    for momentum-threshold & outlier-dependence slicing.
    """
    wcfg = wash_cfg or WashTradingConfig()
    interval_ms = INTERVAL_MS[interval]
    horizon_bars = max(1, (horizon_hours * 3_600_000) // interval_ms)
    min_needed = 24 + horizon_bars + 1
    step_bars = max(1, (spec_cfg.decision_interval_sec * 1000) // interval_ms)

    all_obs: List[BacktestObservation] = []
    for item in token_series:
        ok_c, closed, _ = validate_and_clean_candles(item.get("candles") or [], interval, now_ms)
        if not ok_c or len(closed) < min_needed:
            continue
        for idx in range(23, len(closed) - horizon_bars, step_bars):
            decision_ts_ms = int(closed[idx][6])
            sliced = slice_klines_no_lookahead(closed, decision_ts_ms)
            entry_price = float(sliced[-1][4])
            exit_price = float(closed[idx + horizon_bars][4])
            if entry_price <= 0 or exit_price <= 0:
                continue

            mom, cont, spike, flagged = _compute_history_features(sliced, wcfg)
            gross_pct, net_pct = compute_roundtrip_net_return(
                entry_price,
                exit_price,
                spec_cfg.fee_bps_per_side,
                spec_cfg.slippage_bps_per_side,
            )
            all_obs.append(
                BacktestObservation(
                    alpha_id=str(item["alpha_id"]),
                    symbol=str(item["symbol"]),
                    chain_family=str(item["chain_family"]),
                    interval=interval,
                    decision_ts_ms=decision_ts_ms,
                    decision_utc="",
                    horizon_hours=horizon_hours,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    momentum_score=mom,
                    continuity_score=cont,
                    wash_1h_spike_ratio=spike,
                    wash_1h_flagged=flagged,
                    gross_return_pct=gross_pct,
                    net_return_pct=net_pct,
                    split="ALL",
                )
            )
    if len(all_obs) < (spec_cfg.min_train_samples + spec_cfg.min_oos_samples):
        return []
    all_obs.sort(key=lambda o: (o.decision_ts_ms, o.alpha_id))
    split_idx = int(len(all_obs) * spec_cfg.train_ratio)
    oos = all_obs[split_idx:]
    for o in oos:
        o.split = "OOS"
    return oos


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
      - Momentum filter grid (frozen 24-bar `_compute_history_features` window) + outlier dependence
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
        wash_cfg=base_wash,
    )
    momentum_rows: List[Dict[str, Any]] = []
    for min_mom, label in MOMENTUM_FILTER_GRID:
        subset = [o for o in oos_obs if o.momentum_score is not None and o.momentum_score >= min_mom]
        m = summarize_returns(subset)
        outliers = compute_outlier_dependence([o.net_return_pct for o in subset])
        momentum_rows.append({
            "label": label,
            "is_frozen_baseline": (min_mom == 0.0),
            "min_momentum_score": min_mom,
            "momentum_definition": "frozen_baseline_24bar_close_return",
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
        "momentum_window_bars": 24,
        "cost_sensitivity": cost_rows,
        "wash_threshold_sensitivity": wash_rows,
        "momentum_filter_and_outlier_sensitivity": momentum_rows,
    }
