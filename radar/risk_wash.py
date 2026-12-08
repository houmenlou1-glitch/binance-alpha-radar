from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional, Tuple

from .ingestion import parse_strict_int_ts, to_float, to_nonneg_int
from .models import TokenSnapshot
from .quality import is_kline_meta_and_data_valid

WASH_LEVELS = ("HIGH_RISK", "MEDIUM_RISK", "LOW_RISK", "UNKNOWN")
ALLOWED_CONFIG_STATUSES = ("INITIAL_UNBACKTESTED_BASELINE", "BACKTEST_VERIFIED")
MAX_FUTURE_CLOCK_SKEW_SEC = 60
MAX_1H_KLINE_LAG_SEC = 3 * 3600


@dataclass
class WashTradingConfig:
    """
    Configurable initial baseline thresholds for Step 2.3-A Suspected Wash-Trading Risk Screening.
    Thresholds are unverified until historical backtest in Step 2.5.
    Note: BACKTEST_VERIFIED is only an allowed label; setting it must be governed by backtest/release process.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3A-1.0"
    high_turnover_24h: float = 20.0
    medium_turnover_24h: float = 8.0
    min_txns_m5_for_imbalance: int = 20
    high_imbalance_ratio: float = 0.95
    medium_imbalance_ratio: float = 0.85
    spike_vol_ratio_threshold: float = 5.0
    flat_price_max_abs_ret_pct: float = 1.5
    max_ds_age_sec: int = 900

    def __post_init__(self) -> None:
        if (
            not isinstance(self.config_version, str)
            or not self.config_version.strip()
            or self.config_version != self.config_version.strip()
        ):
            raise ValueError(f"config_version must be a trimmed non-empty string, got {self.config_version!r}")
        if not isinstance(self.config_status, str) or self.config_status not in ALLOWED_CONFIG_STATUSES:
            raise ValueError(f"config_status must be one of {ALLOWED_CONFIG_STATUSES}, got {self.config_status!r}")

        float_fields = (
            ("high_turnover_24h", self.high_turnover_24h),
            ("medium_turnover_24h", self.medium_turnover_24h),
            ("high_imbalance_ratio", self.high_imbalance_ratio),
            ("medium_imbalance_ratio", self.medium_imbalance_ratio),
            ("spike_vol_ratio_threshold", self.spike_vol_ratio_threshold),
            ("flat_price_max_abs_ret_pct", self.flat_price_max_abs_ret_pct),
        )
        for name, val in float_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Invalid finite number for {name}: {val!r}")

        if self.medium_turnover_24h <= 0 or self.high_turnover_24h <= self.medium_turnover_24h:
            raise ValueError("Turnover thresholds must satisfy 0 < medium_turnover_24h < high_turnover_24h")
        if not (0.5 <= self.medium_imbalance_ratio <= 1.0) or not (self.medium_imbalance_ratio < self.high_imbalance_ratio <= 1.0):
            raise ValueError("Imbalance thresholds must satisfy 0.5 <= medium_imbalance_ratio < high_imbalance_ratio <= 1.0")
        if isinstance(self.min_txns_m5_for_imbalance, bool) or not isinstance(self.min_txns_m5_for_imbalance, int) or self.min_txns_m5_for_imbalance <= 0:
            raise ValueError(f"min_txns_m5_for_imbalance must be a positive int, got {self.min_txns_m5_for_imbalance!r}")
        if self.spike_vol_ratio_threshold <= 0:
            raise ValueError(f"spike_vol_ratio_threshold must be > 0, got {self.spike_vol_ratio_threshold!r}")
        if self.flat_price_max_abs_ret_pct < 0:
            raise ValueError(f"flat_price_max_abs_ret_pct must be >= 0, got {self.flat_price_max_abs_ret_pct!r}")
        if isinstance(self.max_ds_age_sec, bool) or not isinstance(self.max_ds_age_sec, int) or self.max_ds_age_sec <= 0:
            raise ValueError(f"max_ds_age_sec must be a positive int, got {self.max_ds_age_sec!r}")

    def config_hash(self) -> str:
        payload = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "high_turnover_24h": self.high_turnover_24h,
            "medium_turnover_24h": self.medium_turnover_24h,
            "min_txns_m5_for_imbalance": self.min_txns_m5_for_imbalance,
            "high_imbalance_ratio": self.high_imbalance_ratio,
            "medium_imbalance_ratio": self.medium_imbalance_ratio,
            "spike_vol_ratio_threshold": self.spike_vol_ratio_threshold,
            "flat_price_max_abs_ret_pct": self.flat_price_max_abs_ret_pct,
            "max_ds_age_sec": self.max_ds_age_sec,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class RiskSignal:
    check_name: str
    level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    source: str
    fetched_at_utc: Optional[str]
    observed_value: Any
    threshold: Any
    reason: str
    confidence: str = "HIGH"  # HIGH | LOW | UNKNOWN
    signal_tag: Optional[str] = None


@dataclass
class WashTradingAssessment:
    alpha_id: str
    symbol: str
    chain_family: str
    overall_level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    check_coverage_pct: float  # % of risk checks with non-UNKNOWN verdict (检测覆盖率, not data reliability)
    evidence_completeness: float  # Backward-compatible alias for check_coverage_pct
    risk_flags: List[str] = field(default_factory=list)
    low_confidence_signals: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    signals: List[RiskSignal] = field(default_factory=list)
    disclaimer: str = "Heuristic suspected wash-trading risk screening only (not confirmed manipulation)."
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3A-1.0"
    config_hash: str = ""


def _parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _safe_abs_ret_pct(prev_close: float, curr_close: float) -> Optional[float]:
    if not (math.isfinite(prev_close) and math.isfinite(curr_close)) or prev_close <= 0 or curr_close <= 0:
        return None
    diff = curr_close - prev_close
    if not math.isfinite(diff):
        return None
    ratio = diff / prev_close
    if not math.isfinite(ratio):
        return None
    ret_pct = abs(ratio) * 100.0
    if not math.isfinite(ret_pct):
        return None
    return ret_pct


def _validate_ds_m5_evidence(snap: TokenSnapshot, max_age_sec: int) -> Tuple[bool, Optional[str]]:
    """
    Strictly validate DexScreener 5m evidence:
    - snap.ds_status must be "OK"
    - snap.ds_fetched_at_utc must be present, <= MAX_FUTURE_CLOCK_SKEW_SEC ahead, and <= max_age_sec behind snap.fetched_at_utc
    - snap.ds_volume_m5 must exist, have status == "OK" (ZERO_ACTIVITY remains conservative UNKNOWN), and carry a finite non-negative value
    - snap.ds_volume_m5.fetched_at_utc must be present and match snap.ds_fetched_at_utc within 5s
    """
    if snap.ds_status != "OK":
        return False, f"ds_status={snap.ds_status}"

    ds_ts = _parse_utc_ts(snap.ds_fetched_at_utc)
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    if ds_ts is None:
        return False, "missing_ds_fetched_at_utc"
    if snap_ts is None:
        return False, "missing_or_invalid_snapshot_timestamp"

    delta = ds_ts - snap_ts
    if delta > MAX_FUTURE_CLOCK_SKEW_SEC:
        return False, "future_ds_timestamp"
    if delta < -max_age_sec:
        return False, "stale_ds_timestamp"

    if snap.ds_volume_m5 is None:
        return False, "missing_ds_volume_m5"
    if snap.ds_volume_m5.status != "OK":
        return False, f"ds_volume_m5_status={snap.ds_volume_m5.status}"

    vol_m5 = to_float(snap.ds_volume_m5.value)
    if vol_m5 is None or not math.isfinite(vol_m5) or vol_m5 < 0:
        return False, "invalid_ds_volume_m5_value"

    vol_ts = _parse_utc_ts(snap.ds_volume_m5.fetched_at_utc)
    if vol_ts is None:
        return False, "missing_ds_volume_m5_timestamp"
    if abs(vol_ts - ds_ts) > 5.0:
        return False, "ds_txns_and_volume_timestamp_mismatch"

    return True, None


def _validate_1h_kline_snapshot_alignment(snap: TokenSnapshot, candles_1h: List[List[Any]]) -> Tuple[bool, Optional[str]]:
    """
    Verify latest closed 1h candle close_time (row[6]) against snap.fetched_at_utc:
    - Distinguishes open_time (row[0]) from close_time (row[6])
    - Rejects missing/invalid timestamps or close_time <= open_time
    - Rejects close_time > snap.fetched_at_utc + MAX_FUTURE_CLOCK_SKEW_SEC (60s)
    - Rejects snap.fetched_at_utc - close_time > MAX_1H_KLINE_LAG_SEC (3 * 1h)
    """
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    if snap_ts is None:
        return False, "missing_or_invalid_snapshot_timestamp"

    if not candles_1h or not isinstance(candles_1h[-1], list) or len(candles_1h[-1]) < 7:
        return False, "missing_kline_close_time"

    last_candle = candles_1h[-1]
    open_ms = parse_strict_int_ts(last_candle[0])
    close_ms = parse_strict_int_ts(last_candle[6])
    if open_ms is None or close_ms is None or close_ms <= open_ms:
        return False, "invalid_kline_timestamp"

    close_ts = close_ms / 1000.0
    if close_ts - snap_ts > MAX_FUTURE_CLOCK_SKEW_SEC:
        return False, "future_1h_kline_close_time"
    if snap_ts - close_ts > MAX_1H_KLINE_LAG_SEC:
        return False, "stale_1h_kline_vs_snapshot"

    return True, None


def assess_wash_trading(snap: TokenSnapshot, config: Optional[WashTradingConfig] = None) -> WashTradingAssessment:
    """
    Step 2.3-A: Read-only heuristic suspected wash-trading risk screening.
    - Respects BSC small-pool anomaly by using snap.effective_liquidity.
    - Requires independent DexScreener timestamp (asymmetric future/stale bounds), OK ds_volume_m5, and consistent txns/volume timestamps.
    - Requires latest closed 1h kline close_time to align with snap.fetched_at_utc.
    - Isolates LOW_CONFIDENCE_IGNITION so it does not drive overall HIGH/MEDIUM or mask UNKNOWN evidence.
    - Guards all inputs and intermediate calculations (including huge-int division) against non-finite overflow.
    """
    cfg = config or WashTradingConfig()
    signals: List[RiskSignal] = []
    missing_evidence: List[str] = []
    risk_flags: List[str] = []
    low_confidence_signals: List[str] = []

    # Check 1: 24h Turnover (volume24h / effective_liquidity)
    liq_ok = snap.effective_liquidity is not None and snap.effective_liquidity.status == "OK"
    vol_ok = snap.volume24h.status == "OK"
    liq_v = to_float(snap.effective_liquidity.value) if liq_ok else None
    vol_v = to_float(snap.volume24h.value) if vol_ok else None

    if (
        liq_v is not None
        and vol_v is not None
        and math.isfinite(liq_v)
        and math.isfinite(vol_v)
        and liq_v > 0
        and vol_v >= 0
    ):
        turnover = vol_v / liq_v
        if not math.isfinite(turnover):
            missing_evidence.append("turnover_24h")
            signals.append(RiskSignal(
                check_name="turnover_24h",
                level="UNKNOWN",
                source=f"{snap.volume24h.source} / {snap.effective_liquidity.source}",
                fetched_at_utc=snap.fetched_at_utc,
                observed_value=None,
                threshold={"medium": cfg.medium_turnover_24h, "high": cfg.high_turnover_24h},
                reason="non_finite_turnover_overflow",
                confidence="UNKNOWN",
            ))
        else:
            if turnover >= cfg.high_turnover_24h:
                lvl = "HIGH_RISK"
                risk_flags.append("WASH_EXTREME_TURNOVER_24H")
                reason = f"suspected high 24h turnover {turnover:.2f}x >= {cfg.high_turnover_24h}x"
            elif turnover >= cfg.medium_turnover_24h:
                lvl = "MEDIUM_RISK"
                risk_flags.append("WASH_ELEVATED_TURNOVER_24H")
                reason = f"suspected elevated 24h turnover {turnover:.2f}x >= {cfg.medium_turnover_24h}x"
            else:
                lvl = "LOW_RISK"
                reason = f"24h turnover {turnover:.2f}x within normal range"
            signals.append(RiskSignal(
                check_name="turnover_24h",
                level=lvl,
                source=f"{snap.volume24h.source} / {snap.effective_liquidity.source}",
                fetched_at_utc=snap.fetched_at_utc,
                observed_value=round(turnover, 3),
                threshold={"medium": cfg.medium_turnover_24h, "high": cfg.high_turnover_24h},
                reason=reason,
                confidence="HIGH",
            ))
    else:
        missing_evidence.append("turnover_24h")
        signals.append(RiskSignal(
            check_name="turnover_24h",
            level="UNKNOWN",
            source="binance_alpha",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value=None,
            threshold={"medium": cfg.medium_turnover_24h, "high": cfg.high_turnover_24h},
            reason="invalid_or_non_finite_turnover_inputs",
            confidence="UNKNOWN",
        ))

    # Check 2: On-chain 5m buy/sell imbalance (strict non-neg int + strict DS m5 evidence & timestamps)
    buys = to_nonneg_int(snap.ds_txns_m5_buys)
    sells = to_nonneg_int(snap.ds_txns_m5_sells)
    ds_ok, ds_err = _validate_ds_m5_evidence(snap, cfg.max_ds_age_sec)

    if ds_ok and buys is not None and sells is not None:
        total_tx = buys + sells
        if total_tx == 0:
            signals.append(RiskSignal(
                check_name="ds_m5_imbalance",
                level="LOW_RISK",
                source="dexscreener.txns.m5",
                fetched_at_utc=snap.ds_fetched_at_utc,
                observed_value={"buys": 0, "sells": 0},
                threshold={"min_tx": cfg.min_txns_m5_for_imbalance},
                reason="zero_5m_onchain_txns_with_ok_volume",
                confidence="HIGH",
            ))
        elif total_tx < cfg.min_txns_m5_for_imbalance:
            signals.append(RiskSignal(
                check_name="ds_m5_imbalance",
                level="LOW_RISK",
                source="dexscreener.txns.m5",
                fetched_at_utc=snap.ds_fetched_at_utc,
                observed_value={"buys": buys, "sells": sells, "total": total_tx},
                threshold={"min_tx": cfg.min_txns_m5_for_imbalance},
                reason=f"txns.m5 total {total_tx} < {cfg.min_txns_m5_for_imbalance} sample floor",
                confidence="HIGH",
            ))
        else:
            try:
                dom_ratio = float(max(buys, sells)) / float(total_tx)
            except OverflowError:
                dom_ratio = float("nan")

            if not math.isfinite(dom_ratio):
                missing_evidence.append("ds_m5_imbalance")
                signals.append(RiskSignal(
                    check_name="ds_m5_imbalance",
                    level="UNKNOWN",
                    source="dexscreener.txns.m5",
                    fetched_at_utc=snap.ds_fetched_at_utc,
                    observed_value=None,
                    threshold={"medium": cfg.medium_imbalance_ratio, "high": cfg.high_imbalance_ratio},
                    reason="non_finite_tx_imbalance",
                    confidence="UNKNOWN",
                ))
            else:
                if dom_ratio >= cfg.high_imbalance_ratio:
                    lvl = "HIGH_RISK"
                    risk_flags.append("WASH_M5_EXTREME_IMBALANCE")
                    reason = f"suspected 5m buy/sell dominance {dom_ratio:.2%} >= {cfg.high_imbalance_ratio:.0%}"
                elif dom_ratio >= cfg.medium_imbalance_ratio:
                    lvl = "MEDIUM_RISK"
                    risk_flags.append("WASH_M5_IMBALANCE")
                    reason = f"suspected 5m buy/sell dominance {dom_ratio:.2%} >= {cfg.medium_imbalance_ratio:.0%}"
                else:
                    lvl = "LOW_RISK"
                    reason = f"5m buy/sell dominance {dom_ratio:.2%} balanced"
                signals.append(RiskSignal(
                    check_name="ds_m5_imbalance",
                    level=lvl,
                    source="dexscreener.txns.m5",
                    fetched_at_utc=snap.ds_fetched_at_utc,
                    observed_value={"buys": buys, "sells": sells, "dominance_ratio": round(dom_ratio, 4)},
                    threshold={"medium": cfg.medium_imbalance_ratio, "high": cfg.high_imbalance_ratio},
                    reason=reason,
                    confidence="HIGH",
                ))
    else:
        missing_evidence.append("ds_m5_imbalance")
        why = ds_err if not ds_ok else "invalid_ds_txns_m5_counts"
        signals.append(RiskSignal(
            check_name="ds_m5_imbalance",
            level="UNKNOWN",
            source="dexscreener.txns.m5",
            fetched_at_utc=snap.ds_fetched_at_utc,
            observed_value=None,
            threshold={"medium": cfg.medium_imbalance_ratio, "high": cfg.high_imbalance_ratio},
            reason=why,
            confidence="UNKNOWN",
        ))

    # Check 3: 1h K-line volume spike with flat price (churning signature)
    meta_1h = snap.kline_meta.get("1h")
    candles_1h = snap.klines.get("1h", [])
    if is_kline_meta_and_data_valid(meta_1h, candles_1h):
        k_align_ok, k_align_err = _validate_1h_kline_snapshot_alignment(snap, candles_1h)
        if not k_align_ok:
            missing_evidence.append("kline_1h_churning")
            signals.append(RiskSignal(
                check_name="kline_1h_churning",
                level="UNKNOWN",
                source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                fetched_at_utc=snap.fetched_at_utc,
                observed_value=None,
                threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                reason=k_align_err or "kline_snapshot_time_mismatch",
                confidence="UNKNOWN",
            ))
        else:
            qvols = [to_float(c[7]) if len(c) > 7 else None for c in candles_1h[-6:]]
            closes = [to_float(c[4]) for c in candles_1h[-6:]]
            if all(q is not None and math.isfinite(q) and q >= 0 for q in qvols) and all(cl is not None and math.isfinite(cl) and cl > 0 for cl in closes):
                prior_avg = sum(qvols[:-1]) / max(len(qvols) - 1, 1)
                last_qv = qvols[-1]
                last_ret_pct = _safe_abs_ret_pct(closes[-2], closes[-1])

                if not (math.isfinite(prior_avg) and math.isfinite(last_qv)) or last_ret_pct is None:
                    missing_evidence.append("kline_1h_churning")
                    signals.append(RiskSignal(
                        check_name="kline_1h_churning",
                        level="UNKNOWN",
                        source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                        fetched_at_utc=snap.fetched_at_utc,
                        observed_value=None,
                        threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                        reason="non_finite_kline_metric_overflow",
                        confidence="UNKNOWN",
                    ))
                elif prior_avg <= 0:
                    if last_qv > 0 and last_ret_pct <= cfg.flat_price_max_abs_ret_pct:
                        risk_flags.append("LOW_CONFIDENCE_IGNITION")
                        low_confidence_signals.append("kline_1h_churning:LOW_CONFIDENCE_IGNITION")
                        signals.append(RiskSignal(
                            check_name="kline_1h_churning",
                            level="MEDIUM_RISK",
                            source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                            fetched_at_utc=snap.fetched_at_utc,
                            observed_value={"spike_ratio": None, "last_ret_pct": round(last_ret_pct, 2)},
                            threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                            reason=(
                                f"low-confidence abnormal ignition: zero 1h baseline vol with {last_qv:.2f} vol "
                                f"and flat price ({last_ret_pct:.2f}%); requires inspection, not confirmed wash trading"
                            ),
                            confidence="LOW",
                            signal_tag="LOW_CONFIDENCE_IGNITION",
                        ))
                    else:
                        missing_evidence.append("kline_1h_churning")
                        signals.append(RiskSignal(
                            check_name="kline_1h_churning",
                            level="UNKNOWN",
                            source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                            fetched_at_utc=snap.fetched_at_utc,
                            observed_value={"spike_ratio": None, "last_ret_pct": round(last_ret_pct, 2)},
                            threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                            reason="zero_baseline_volume_uncomputable_spike",
                            confidence="UNKNOWN",
                        ))
                else:
                    spike_ratio = last_qv / prior_avg
                    if not math.isfinite(spike_ratio):
                        missing_evidence.append("kline_1h_churning")
                        signals.append(RiskSignal(
                            check_name="kline_1h_churning",
                            level="UNKNOWN",
                            source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                            fetched_at_utc=snap.fetched_at_utc,
                            observed_value=None,
                            threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                            reason="non_finite_spike_ratio_overflow",
                            confidence="UNKNOWN",
                        ))
                    else:
                        if spike_ratio >= cfg.spike_vol_ratio_threshold and last_ret_pct <= cfg.flat_price_max_abs_ret_pct:
                            lvl = "HIGH_RISK"
                            risk_flags.append("WASH_CHURNING_SPIKE_FLAT_PRICE")
                            reason = f"suspected 1h vol spike {spike_ratio:.2f}x with flat price ({last_ret_pct:.2f}%)"
                        else:
                            lvl = "LOW_RISK"
                            reason = "no_churning_spike_detected"
                        signals.append(RiskSignal(
                            check_name="kline_1h_churning",
                            level=lvl,
                            source=f"binance_alpha.klines.1h.{meta_1h.final_quote}",
                            fetched_at_utc=snap.fetched_at_utc,
                            observed_value={"spike_ratio": round(spike_ratio, 3), "last_ret_pct": round(last_ret_pct, 2)},
                            threshold={"spike_ratio": cfg.spike_vol_ratio_threshold, "flat_ret_pct": cfg.flat_price_max_abs_ret_pct},
                            reason=reason,
                            confidence="HIGH",
                        ))
            else:
                missing_evidence.append("kline_1h_churning")
                signals.append(RiskSignal(
                    check_name="kline_1h_churning",
                    level="UNKNOWN",
                    source="binance_alpha.klines.1h",
                    fetched_at_utc=snap.fetched_at_utc,
                    observed_value=None,
                    threshold={},
                    reason="missing_quote_volume_or_close",
                    confidence="UNKNOWN",
                ))
    else:
        missing_evidence.append("kline_1h_churning")
        signals.append(RiskSignal(
            check_name="kline_1h_churning",
            level="UNKNOWN",
            source="binance_alpha.klines.1h",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value=None,
            threshold={},
            reason="unverified_or_missing_1h_klines",
            confidence="UNKNOWN",
        ))

    all_levels = [s.level for s in signals]
    known_levels = [lv for lv in all_levels if lv != "UNKNOWN"]
    cov_pct = round((len(known_levels) / len(signals)) * 100.0, 2) if signals else 0.0

    # Only HIGH-confidence signals drive overall HIGH_RISK / MEDIUM_RISK;
    # LOW-confidence signals are isolated and never mask UNKNOWN missing evidence.
    high_conf_levels = [s.level for s in signals if s.confidence == "HIGH"]
    if "HIGH_RISK" in high_conf_levels:
        overall = "HIGH_RISK"
    elif "MEDIUM_RISK" in high_conf_levels:
        overall = "MEDIUM_RISK"
    elif "UNKNOWN" in all_levels or not signals:
        overall = "UNKNOWN"
    else:
        overall = "LOW_RISK"

    return WashTradingAssessment(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        overall_level=overall,
        check_coverage_pct=cov_pct,
        evidence_completeness=cov_pct,
        risk_flags=risk_flags,
        low_confidence_signals=low_confidence_signals,
        missing_evidence=missing_evidence,
        signals=signals,
        config_status=cfg.config_status,
        config_version=cfg.config_version,
        config_hash=cfg.config_hash(),
    )
