from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from .ingestion import to_float, to_nonneg_int
from .models import DimensionScore, ScoreBreakdown, TokenSnapshot
from .quality import assess_data_quality, is_kline_meta_and_data_valid


@dataclass
class ScoringConfig:
    """
    Configurable initial baseline weights (unverified until historical backtest in Step 2.5).
    Total configured weight = 100.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.2.0"
    w_liquidity_expansion: float = 20.0
    w_volume_price_momentum: float = 25.0
    w_trend_continuity: float = 15.0
    w_holder_structure: float = 15.0
    w_smart_money: float = 15.0
    w_narrative_activity: float = 10.0
    minimum_active_weight: float = 60.0
    min_zero_start_recent_vol_usd: float = 5_000.0

    def __post_init__(self) -> None:
        weights = (
            self.w_liquidity_expansion,
            self.w_volume_price_momentum,
            self.w_trend_continuity,
            self.w_holder_structure,
            self.w_smart_money,
            self.w_narrative_activity,
        )
        for w in weights:
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w < 0:
                raise ValueError(f"Invalid scoring weight: {w!r}")
        total = self.total_weight()
        if not math.isfinite(total) or abs(total - 100.0) > 1e-6:
            raise ValueError(f"Total scoring weights must equal 100.0, got {total}")
        if (
            not isinstance(self.minimum_active_weight, (int, float))
            or isinstance(self.minimum_active_weight, bool)
            or not math.isfinite(self.minimum_active_weight)
            or self.minimum_active_weight <= 0
            or self.minimum_active_weight > total
        ):
            raise ValueError(f"Invalid minimum_active_weight: {self.minimum_active_weight!r}")
        if (
            not isinstance(self.min_zero_start_recent_vol_usd, (int, float))
            or isinstance(self.min_zero_start_recent_vol_usd, bool)
            or not math.isfinite(self.min_zero_start_recent_vol_usd)
            or self.min_zero_start_recent_vol_usd <= 0
        ):
            raise ValueError(f"Invalid min_zero_start_recent_vol_usd: {self.min_zero_start_recent_vol_usd!r}")

    def total_weight(self) -> float:
        return (
            self.w_liquidity_expansion
            + self.w_volume_price_momentum
            + self.w_trend_continuity
            + self.w_holder_structure
            + self.w_smart_money
            + self.w_narrative_activity
        )

    def config_hash(self) -> str:
        snapshot = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "w_liquidity_expansion": self.w_liquidity_expansion,
            "w_volume_price_momentum": self.w_volume_price_momentum,
            "w_trend_continuity": self.w_trend_continuity,
            "w_holder_structure": self.w_holder_structure,
            "w_smart_money": self.w_smart_money,
            "w_narrative_activity": self.w_narrative_activity,
            "minimum_active_weight": self.minimum_active_weight,
            "min_zero_start_recent_vol_usd": self.min_zero_start_recent_vol_usd,
        }
        return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _log_scale(val: float, low: float, high: float) -> float:
    if val <= low:
        return 0.0
    if val >= high:
        return 100.0
    return _clamp(((math.log10(val) - math.log10(low)) / (math.log10(high) - math.log10(low))) * 100.0)


def _score_liquidity_expansion(snap: TokenSnapshot, weight: float) -> DimensionScore:
    if not snap.effective_liquidity or snap.effective_liquidity.status != "OK":
        return DimensionScore("liquidity_expansion", weight, False, None, "invalid_or_non_ok_liquidity")
    if snap.market_cap.status != "OK":
        return DimensionScore("liquidity_expansion", weight, False, None, "invalid_or_non_ok_mcap")

    liq = to_float(snap.effective_liquidity.value)
    mcap = to_float(snap.market_cap.value)
    if liq is None or mcap is None or liq <= 0 or mcap <= 0:
        return DimensionScore("liquidity_expansion", weight, False, None, "missing_liquidity_or_mcap")

    liq_pts = _log_scale(liq, 30_000.0, 3_000_000.0)
    mcap_headroom = 100.0 - _log_scale(mcap, 1_000_000.0, 300_000_000.0)
    depth_ratio = liq / mcap
    depth_pts = _clamp((depth_ratio / 0.15) * 100.0)

    raw = round(_clamp(0.45 * liq_pts + 0.35 * mcap_headroom + 0.20 * depth_pts), 2)
    return DimensionScore(
        name="liquidity_expansion",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={
            "effective_liquidity": liq,
            "liquidity_source": snap.effective_liquidity.source,
            "market_cap": mcap,
            "depth_ratio": round(depth_ratio, 4),
            "bsc_small_pool_anomalous": snap.bsc_small_pool_anomalous,
        },
    )


def _extract_strict_quote_volumes(candles: List[List[object]]) -> Optional[List[float]]:
    """Require explicit, valid, non-negative quote asset volume row[7]; never silently estimate."""
    qvols: List[float] = []
    for c in candles:
        if not isinstance(c, list) or len(c) <= 7 or c[7] is None:
            return None
        qv = to_float(c[7])
        if qv is None or qv < 0:
            return None
        qvols.append(qv)
    return qvols


def _score_volume_price_momentum(snap: TokenSnapshot, cfg: ScoringConfig) -> DimensionScore:
    weight = cfg.w_volume_price_momentum
    meta_1h = snap.kline_meta.get("1h")
    candles_1h = snap.klines.get("1h", [])
    if not is_kline_meta_and_data_valid(meta_1h, candles_1h):
        return DimensionScore("volume_price_momentum", weight, False, None, "missing_or_unverified_1h_klines")
    if snap.volume24h.status != "OK" or not snap.effective_liquidity or snap.effective_liquidity.status != "OK":
        return DimensionScore("volume_price_momentum", weight, False, None, "non_ok_volume24h_or_liquidity")

    vol24 = to_float(snap.volume24h.value)
    liq = to_float(snap.effective_liquidity.value)
    if vol24 is None or vol24 < 0 or liq is None or liq <= 0:
        return DimensionScore("volume_price_momentum", weight, False, None, "invalid_volume24h_or_liquidity")

    last_6 = candles_1h[-6:]
    closes = [to_float(c[4]) for c in last_6]
    if any(x is None or x <= 0 for x in closes):
        return DimensionScore("volume_price_momentum", weight, False, None, "invalid_close_prices")

    qvols = _extract_strict_quote_volumes(last_6)
    if qvols is None:
        return DimensionScore("volume_price_momentum", weight, False, None, "missing_or_invalid_quote_volume")

    recent_vol = sum(qvols[-3:])
    prior_vol = sum(qvols[:3])
    if recent_vol == 0:
        vol_accel: Optional[float] = 0.0
        accel_mode = "zero_volume"
        accel_pts = 0.0
    elif prior_vol > 0:
        vol_accel = round(recent_vol / prior_vol, 3)
        raw_ratio_pts = _clamp((vol_accel - 0.5) / 2.0 * 100.0)
        if recent_vol < cfg.min_zero_start_recent_vol_usd:
            accel_mode = "ratio_low_abs_vol"
            accel_pts = _clamp(raw_ratio_pts * (recent_vol / cfg.min_zero_start_recent_vol_usd))
        else:
            accel_mode = "ratio"
            accel_pts = raw_ratio_pts
    elif recent_vol >= cfg.min_zero_start_recent_vol_usd:
        vol_accel = None
        accel_mode = "zero_start_surge"
        accel_pts = _clamp(35.0 + _log_scale(recent_vol, cfg.min_zero_start_recent_vol_usd, cfg.min_zero_start_recent_vol_usd * 20.0) * 0.50)
    else:
        vol_accel = None
        accel_mode = "zero_start_micro"
        accel_pts = _clamp((recent_vol / cfg.min_zero_start_recent_vol_usd) * 35.0)

    ret_3h = (closes[-1] - closes[-4]) / closes[-4]
    turnover = vol24 / liq
    turnover_pts = _log_scale(max(turnover, 0.05), 0.1, 3.0) if turnover <= 8.0 else max(30.0, 100.0 - (turnover - 8.0) * 4.0)
    ret_pts = _clamp(50.0 + ret_3h * 250.0)

    raw = round(_clamp(0.45 * accel_pts + 0.35 * ret_pts + 0.20 * turnover_pts), 2)
    return DimensionScore(
        name="volume_price_momentum",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={
            "kline_1h_quote": meta_1h.final_quote if meta_1h else None,
            "recent_3h_vol": round(recent_vol, 2),
            "prior_3h_vol": round(prior_vol, 2),
            "accel_mode": accel_mode,
            "vol_accel": vol_accel,
            "ret_3h_pct": round(ret_3h * 100.0, 2),
            "turnover_24h": round(turnover, 3),
        },
    )


def _score_trend_continuity(snap: TokenSnapshot, weight: float) -> DimensionScore:
    meta_4h = snap.kline_meta.get("4h")
    candles_4h = snap.klines.get("4h", [])
    if not is_kline_meta_and_data_valid(meta_4h, candles_4h):
        return DimensionScore("trend_continuity", weight, False, None, "missing_or_unverified_4h_klines")

    closes = [to_float(c[4]) for c in candles_4h[-6:]]
    if any(x is None or x <= 0 for x in closes):
        return DimensionScore("trend_continuity", weight, False, None, "invalid_4h_closes")

    lows = [to_float(c[3]) for c in candles_4h[-4:]]
    if any(x is None or x <= 0 for x in lows):
        return DimensionScore("trend_continuity", weight, False, None, "invalid_4h_lows")

    up_bars = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i - 1])
    up_ratio = up_bars / (len(closes) - 1)
    higher_lows = sum(1 for i in range(1, len(lows)) if lows[i] >= lows[i - 1]) / (len(lows) - 1)

    raw = round(_clamp(0.60 * (up_ratio * 100.0) + 0.40 * (higher_lows * 100.0)), 2)
    return DimensionScore(
        name="trend_continuity",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={
            "kline_4h_quote": meta_4h.final_quote if meta_4h else None,
            "up_bars_ratio": round(up_ratio, 3),
            "higher_lows_ratio": round(higher_lows, 3),
        },
    )


def _score_holder_structure(snap: TokenSnapshot, weight: float) -> DimensionScore:
    if not snap.web3_holders or snap.web3_holders.status != "OK":
        return DimensionScore("holder_structure", weight, False, None, "missing_web3_holders")
    holders = to_nonneg_int(snap.web3_holders.value)
    if holders is None or holders <= 0:
        return DimensionScore("holder_structure", weight, False, None, "invalid_web3_holders")

    holder_pts = _log_scale(float(holders), 300.0, 50_000.0)
    dev_pct: Optional[float] = None
    if snap.web3_dev_holding_pct and snap.web3_dev_holding_pct.status == "OK":
        dv = to_float(snap.web3_dev_holding_pct.value)
        if dv is not None and 0.0 <= dv <= 100.0:
            dev_pct = dv

    if dev_pct is not None:
        dev_pts = _clamp(100.0 - dev_pct * 4.0)
        raw = round(_clamp(0.75 * holder_pts + 0.25 * dev_pts), 2)
    else:
        raw = round(holder_pts, 2)

    return DimensionScore(
        name="holder_structure",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={
            "web3_holders": holders,
            "dev_holding_pct": dev_pct,
            "dev_holding_status": snap.web3_dev_holding_pct.status if snap.web3_dev_holding_pct else "MISSING_NA",
        },
    )


def _score_smart_money(snap: TokenSnapshot, weight: float) -> DimensionScore:
    if not snap.web3_smart_money_holders or snap.web3_smart_money_holders.status != "OK":
        return DimensionScore("smart_money", weight, False, None, "missing_smart_money_holders")
    sm = to_nonneg_int(snap.web3_smart_money_holders.value)
    if sm is None or sm < 0:
        return DimensionScore("smart_money", weight, False, None, "invalid_smart_money_holders")

    raw = round(0.0 if sm == 0 else _log_scale(float(sm), 1.0, 40.0), 2)
    return DimensionScore(
        name="smart_money",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={"smart_money_holders": sm, "source": snap.web3_smart_money_holders.source},
    )


def _score_narrative_activity(snap: TokenSnapshot, weight: float) -> DimensionScore:
    if not snap.narrative_score_input or snap.narrative_score_input.status != "OK":
        return DimensionScore("narrative_activity", weight, False, None, "missing_optional_narrative_excluded")
    val = to_float(snap.narrative_score_input.value)
    if val is None or val < 0 or val > 100:
        return DimensionScore("narrative_activity", weight, False, None, "invalid_narrative_value")

    raw = round(_clamp(val), 2)
    return DimensionScore(
        name="narrative_activity",
        weight=weight,
        included=True,
        raw_score=raw,
        formula_inputs={"narrative_input": val, "source": snap.narrative_score_input.source},
    )


def score_token(snap: TokenSnapshot, config: Optional[ScoringConfig] = None) -> ScoreBreakdown:
    """
    Step 2.2: Compute opportunity_score (0-100) normalized over active weights when
    active_weight_sum >= config.minimum_active_weight; otherwise return
    opportunity_score=None with score_status="INSUFFICIENT_SCORE_COVERAGE".
    """
    cfg = config or ScoringConfig()
    quality = assess_data_quality(snap)

    dims: Dict[str, DimensionScore] = {
        "liquidity_expansion": _score_liquidity_expansion(snap, cfg.w_liquidity_expansion),
        "volume_price_momentum": _score_volume_price_momentum(snap, cfg),
        "trend_continuity": _score_trend_continuity(snap, cfg.w_trend_continuity),
        "holder_structure": _score_holder_structure(snap, cfg.w_holder_structure),
        "smart_money": _score_smart_money(snap, cfg.w_smart_money),
        "narrative_activity": _score_narrative_activity(snap, cfg.w_narrative_activity),
    }

    active_weight_sum = sum(d.weight for d in dims.values() if d.included and d.raw_score is not None)
    if active_weight_sum >= cfg.minimum_active_weight and active_weight_sum > 0:
        weighted_sum = sum(d.raw_score * d.weight for d in dims.values() if d.included and d.raw_score is not None)
        opportunity_score: Optional[float] = round(weighted_sum / active_weight_sum, 2)
        score_status = "OK"
    else:
        opportunity_score = None
        score_status = "INSUFFICIENT_SCORE_COVERAGE"

    return ScoreBreakdown(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        config_status=cfg.config_status,
        config_version=cfg.config_version,
        config_hash=cfg.config_hash(),
        score_status=score_status,
        opportunity_score=opportunity_score,
        data_confidence=quality.data_confidence,
        active_weight_sum=round(active_weight_sum, 2),
        minimum_active_weight=cfg.minimum_active_weight,
        total_configured_weight=round(cfg.total_weight(), 2),
        dimensions=dims,
        quality_report=quality,
    )
