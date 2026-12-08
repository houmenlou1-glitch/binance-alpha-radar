from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .backtest_spec import (
    DATA_AVAILABILITY_CLASSIFICATION,
    BacktestSpecConfig,
    slice_klines_no_lookahead,
)
from .ingestion import INTERVAL_MS, to_float
from .risk_wash import WashTradingConfig
from .scoring import ScoringConfig

POINT_IN_TIME_EXCLUDED_FIELDS: List[str] = sorted(
    k for k, v in DATA_AVAILABILITY_CLASSIFICATION.items() if v == "POINT_IN_TIME_ONLY"
)


@dataclass
class BacktestObservation:
    alpha_id: str
    symbol: str
    chain_family: str
    interval: str
    decision_ts_ms: int
    decision_utc: str
    horizon_hours: int
    entry_price: float
    exit_price: float
    momentum_score: Optional[float]
    continuity_score: Optional[float]
    wash_1h_spike_ratio: Optional[float]
    wash_1h_flagged: bool
    gross_return_pct: float
    net_return_pct: float
    split: str  # "TRAIN" | "OOS"


@dataclass
class IntervalBacktestSummary:
    interval: str
    horizon_hours: int
    total_tokens: int
    valid_tokens: int
    excluded_tokens: int
    excluded_reasons: Dict[str, str]
    total_observations: int
    train_count: int
    oos_count: int
    train_window_utc: Optional[Tuple[str, str]]
    oos_window_utc: Optional[Tuple[str, str]]
    per_chain_observations: Dict[str, int]
    train_metrics: Dict[str, Any]
    oos_metrics: Dict[str, Any]
    wash_flagged_oos_metrics: Dict[str, Any]
    wash_clean_oos_metrics: Dict[str, Any]
    false_positive_rate: str
    miss_rate: str
    risk_lead_time: str
    status: str  # "OK" | "INSUFFICIENT_DATA"


def _ms_to_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def validate_and_clean_candles(
    candles: List[List[Any]],
    interval: str,
    now_ms: int,
) -> Tuple[bool, List[List[Any]], str]:
    """
    Strictly validates candle ordering, duplicates, interval alignment, finite OHLCV,
    and excludes any unclosed candle (close_time >= now_ms).
    """
    if interval not in INTERVAL_MS:
        return False, [], f"unsupported_interval:{interval}"
    interval_ms = INTERVAL_MS[interval]
    if not isinstance(candles, list) or not candles:
        return False, [], "empty_candles"

    closed: List[List[Any]] = []
    prev_open: Optional[int] = None
    for row in candles:
        if not isinstance(row, list) or len(row) < 8:
            return False, [], "malformed_candle_row"
        try:
            open_ms = int(row[0])
            close_ms = int(row[6])
            o = float(row[1])
            h = float(row[2])
            l = float(row[3])
            c = float(row[4])
            qv = float(row[7])
        except (TypeError, ValueError, OverflowError):
            return False, [], "non_numeric_candle_fields"

        if not all(math.isfinite(x) for x in (o, h, l, c, qv)) or o <= 0 or c <= 0 or qv < 0:
            return False, [], "non_finite_or_non_positive_ohlcv"
        if close_ms != open_ms + interval_ms - 1:
            return False, [], "close_time_alignment_mismatch"
        if prev_open is not None:
            if open_ms <= prev_open:
                return False, [], "duplicate_or_out_of_order_timestamp"
            if open_ms - prev_open != interval_ms:
                return False, [], "missing_candle_gap"
        prev_open = open_ms
        if close_ms < now_ms:
            closed.append(row)

    if not closed:
        return False, [], "no_closed_candles"
    return True, closed, "OK"


def compute_roundtrip_net_return(
    entry_price: float,
    exit_price: float,
    fee_bps_per_side: float,
    slippage_bps_per_side: float,
) -> Tuple[float, float]:
    """
    Computes (gross_return_pct, net_return_pct) with explicit single-pass round-trip
    cost deduction (entry side + exit side, never double-counted).
    """
    if entry_price <= 0 or exit_price <= 0:
        raise ValueError("Prices must be positive")
    gross = (exit_price - entry_price) / entry_price
    one_side_cost = (fee_bps_per_side + slippage_bps_per_side) / 10_000.0
    if one_side_cost >= 1.0:
        raise ValueError("One-side cost cannot be >= 100%")
    net = ((1.0 + gross) * (1.0 - one_side_cost) * (1.0 - one_side_cost)) - 1.0
    return round(gross * 100.0, 4), round(net * 100.0, 4)


def _compute_history_features(
    sliced_candles: List[List[Any]],
    wash_cfg: WashTradingConfig,
) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """
    Computes strictly historical K-line features from closed candles <= decision_ts_ms:
      - momentum_score (0-100 proxy from recent return & quote volume expansion)
      - continuity_score (0-100 proxy from positive close ratio & non-zero volume bars)
      - wash_spike_ratio (latest quote vol / prior baseline mean)
      - wash_flagged (True if churning spike + flat abs return triggers 2.3-A rule)
    """
    if len(sliced_candles) < 24:
        return None, None, None, False

    recent = sliced_candles[-24:]
    closes = [float(r[4]) for r in recent]
    vols = [float(r[7]) for r in recent]

    ret_24 = ((closes[-1] - closes[0]) / closes[0]) * 100.0 if closes[0] > 0 else 0.0
    mom_raw = max(0.0, min(100.0, 50.0 + ret_24 * 2.0))

    pos_bars = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i - 1])
    active_bars = sum(1 for v in vols if v > 0)
    cont_raw = max(0.0, min(100.0, ((pos_bars / (len(closes) - 1)) * 60.0) + ((active_bars / len(vols)) * 40.0)))

    baseline = vols[:-1]
    base_mean = sum(baseline) / len(baseline) if baseline else 0.0
    latest_v = vols[-1]
    latest_open = float(recent[-1][1])
    latest_close = closes[-1]
    abs_ret_pct = abs((latest_close - latest_open) / latest_open) * 100.0 if latest_open > 0 else 0.0

    if base_mean > 0:
        spike_ratio = latest_v / base_mean
        flagged = (
            spike_ratio >= wash_cfg.spike_vol_ratio_threshold
            and abs_ret_pct <= wash_cfg.flat_price_max_abs_ret_pct
        )
    else:
        spike_ratio = None
        flagged = False

    return round(mom_raw, 2), round(cont_raw, 2), (round(spike_ratio, 4) if spike_ratio is not None else None), flagged


def summarize_returns(obs_list: List[BacktestObservation]) -> Dict[str, Any]:
    if not obs_list:
        return {
            "count": 0,
            "gross_mean_return_pct": None,
            "net_mean_return_pct": None,
            "gross_win_rate_pct": None,
            "net_win_rate_pct": None,
            "net_profit_loss_ratio": "NOT_EVALUABLE",
            "net_max_drawdown_pct": None,
        }
    gross_vals = [o.gross_return_pct for o in obs_list]
    net_vals = [o.net_return_pct for o in obs_list]

    wins = [x for x in net_vals if x > 0]
    losses = [abs(x) for x in net_vals if x < 0]
    if wins and losses:
        avg_win = sum(wins) / len(wins)
        avg_loss = sum(losses) / len(losses)
        pl_ratio: Any = round(avg_win / avg_loss, 4) if avg_loss > 0 else "NOT_EVALUABLE"
    else:
        pl_ratio = "NOT_EVALUABLE"

    # Chronological equity curve (1-unit equal-weight step) for drawdown
    ordered = sorted(obs_list, key=lambda o: o.decision_ts_ms)
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for o in ordered:
        equity *= (1.0 + o.net_return_pct / 100.0)
        if equity > peak:
            peak = equity
        dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return {
        "count": len(obs_list),
        "gross_mean_return_pct": round(sum(gross_vals) / len(gross_vals), 4),
        "net_mean_return_pct": round(sum(net_vals) / len(net_vals), 4),
        "gross_win_rate_pct": round((sum(1 for x in gross_vals if x > 0) / len(gross_vals)) * 100.0, 2),
        "net_win_rate_pct": round((len(wins) / len(net_vals)) * 100.0, 2),
        "net_profit_loss_ratio": pl_ratio,
        "net_max_drawdown_pct": round(max_dd, 4),
    }


def run_walk_forward_backtest(
    token_series: List[Dict[str, Any]],
    *,
    interval: str,
    horizon_hours: int,
    now_ms: int,
    spec_cfg: Optional[BacktestSpecConfig] = None,
    wash_cfg: Optional[WashTradingConfig] = None,
) -> IntervalBacktestSummary:
    """
    Strictly chronological, no-lookahead Walk-Forward Backtest for a single interval ("1h" or "4h").
    - Never mixes 1h and 4h series.
    - Never uses POINT_IN_TIME_ONLY snapshot fields.
    - Splits 60% train / 40% out-of-sample chronologically with zero shuffling.
    """
    cfg = spec_cfg or BacktestSpecConfig()
    wcfg = wash_cfg or WashTradingConfig()
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval!r}")
    interval_ms = INTERVAL_MS[interval]
    horizon_ms = horizon_hours * 3_600_000
    horizon_bars = max(1, horizon_ms // interval_ms)

    valid_tokens = 0
    excluded_reasons: Dict[str, str] = {}
    all_obs: List[BacktestObservation] = []
    per_chain_obs: Dict[str, int] = {}

    for item in token_series:
        alpha_id = str(item["alpha_id"])
        symbol = str(item["symbol"])
        chain_family = str(item["chain_family"])
        raw_candles = item.get("candles") or []

        ok, closed, err = validate_and_clean_candles(raw_candles, interval, now_ms)
        if not ok:
            excluded_reasons[alpha_id] = err
            continue

        min_needed = 24 + horizon_bars + 1
        if len(closed) < min_needed:
            excluded_reasons[alpha_id] = f"insufficient_closed_candles:{len(closed)}<{min_needed}"
            continue

        valid_tokens += 1
        step_bars = max(1, (cfg.decision_interval_sec * 1000) // interval_ms)

        for idx in range(23, len(closed) - horizon_bars, step_bars):
            decision_ts_ms = int(closed[idx][6])
            sliced = slice_klines_no_lookahead(closed, decision_ts_ms)
            entry_price = float(sliced[-1][4])
            exit_price = float(closed[idx + horizon_bars][4])

            mom, cont, spike, flagged = _compute_history_features(sliced, wcfg)
            gross_pct, net_pct = compute_roundtrip_net_return(
                entry_price,
                exit_price,
                cfg.fee_bps_per_side,
                cfg.slippage_bps_per_side,
            )
            all_obs.append(BacktestObservation(
                alpha_id=alpha_id,
                symbol=symbol,
                chain_family=chain_family,
                interval=interval,
                decision_ts_ms=decision_ts_ms,
                decision_utc=_ms_to_utc(decision_ts_ms),
                horizon_hours=horizon_hours,
                entry_price=entry_price,
                exit_price=exit_price,
                momentum_score=mom,
                continuity_score=cont,
                wash_1h_spike_ratio=spike,
                wash_1h_flagged=flagged,
                gross_return_pct=gross_pct,
                net_return_pct=net_pct,
                split="UNASSIGNED",
            ))
            per_chain_obs[chain_family] = per_chain_obs.get(chain_family, 0) + 1

    # Strict chronological ordering before 60% / 40% split (never shuffle)
    all_obs.sort(key=lambda o: (o.decision_ts_ms, o.alpha_id))
    total_obs = len(all_obs)
    if total_obs < (cfg.min_train_samples + cfg.min_oos_samples):
        return IntervalBacktestSummary(
            interval=interval,
            horizon_hours=horizon_hours,
            total_tokens=len(token_series),
            valid_tokens=valid_tokens,
            excluded_tokens=len(excluded_reasons),
            excluded_reasons=excluded_reasons,
            total_observations=total_obs,
            train_count=0,
            oos_count=0,
            train_window_utc=None,
            oos_window_utc=None,
            per_chain_observations=per_chain_obs,
            train_metrics=summarize_returns([]),
            oos_metrics=summarize_returns([]),
            wash_flagged_oos_metrics=summarize_returns([]),
            wash_clean_oos_metrics=summarize_returns([]),
            false_positive_rate="NOT_EVALUABLE",
            miss_rate="NOT_EVALUABLE",
            risk_lead_time="NOT_EVALUABLE",
            status="INSUFFICIENT_DATA",
        )

    split_idx = int(total_obs * cfg.train_ratio)
    train_obs = all_obs[:split_idx]
    oos_obs = all_obs[split_idx:]
    for o in train_obs:
        o.split = "TRAIN"
    for o in oos_obs:
        o.split = "OOS"

    train_win = (train_obs[0].decision_utc, train_obs[-1].decision_utc) if train_obs else None
    oos_win = (oos_obs[0].decision_utc, oos_obs[-1].decision_utc) if oos_obs else None

    oos_flagged = [o for o in oos_obs if o.wash_1h_flagged]
    oos_clean = [o for o in oos_obs if not o.wash_1h_flagged]

    return IntervalBacktestSummary(
        interval=interval,
        horizon_hours=horizon_hours,
        total_tokens=len(token_series),
        valid_tokens=valid_tokens,
        excluded_tokens=len(excluded_reasons),
        excluded_reasons=excluded_reasons,
        total_observations=total_obs,
        train_count=len(train_obs),
        oos_count=len(oos_obs),
        train_window_utc=train_win,
        oos_window_utc=oos_win,
        per_chain_observations=per_chain_obs,
        train_metrics=summarize_returns(train_obs),
        oos_metrics=summarize_returns(oos_obs),
        wash_flagged_oos_metrics=summarize_returns(oos_flagged),
        wash_clean_oos_metrics=summarize_returns(oos_clean),
        false_positive_rate="NOT_EVALUABLE",
        miss_rate="NOT_EVALUABLE",
        risk_lead_time="NOT_EVALUABLE",
        status="OK",
    )


def build_backtest_report_payload(
    *,
    summaries: List[IntervalBacktestSummary],
    spec_cfg: BacktestSpecConfig,
    scoring_cfg: ScoringConfig,
    wash_cfg: WashTradingConfig,
    tested_at_utc: str,
) -> Dict[str, Any]:
    return {
        "tested_at_utc": tested_at_utc,
        "read_only": True,
        "config_status": spec_cfg.config_status,
        "spec_version": spec_cfg.config_version,
        "spec_hash": spec_cfg.config_hash(),
        "frozen_baselines": {
            "scoring": {"version": scoring_cfg.config_version, "hash": scoring_cfg.config_hash()},
            "wash": {"version": wash_cfg.config_version, "hash": wash_cfg.config_hash()},
        },
        "cost_assumptions": {
            "fee_bps_per_side": spec_cfg.fee_bps_per_side,
            "slippage_bps_per_side": spec_cfg.slippage_bps_per_side,
            "roundtrip_total_bps": 2.0 * (spec_cfg.fee_bps_per_side + spec_cfg.slippage_bps_per_side),
            "deduction_method": "multiplicative_once_per_side_no_double_count",
        },
        "point_in_time_only_excluded": POINT_IN_TIME_EXCLUDED_FIELDS,
        "limitations": [
            "Only TRUE_HISTORICAL_SERIES (1h and 4h Alpha K-lines) are replayed.",
            "External ground-truth rug/wash labels are absent; false_positive_rate, miss_rate, and risk_lead_time are marked NOT_EVALUABLE.",
            "Solana concentration proxy (2.3-B) and LP lock thresholds (2.3-C) remain uncalibrated pending prospective snapshot accumulation.",
        ],
        "intervals": [asdict(s) for s in summaries],
    }
