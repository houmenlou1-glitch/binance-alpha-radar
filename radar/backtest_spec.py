from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ALLOWED_CONFIG_STATUSES = ("INITIAL_UNBACKTESTED_BASELINE", "BACKTEST_VERIFIED")
SUPPORTED_CHAINS = ("BSC", "Solana", "Base", "Ethereum")

# Explicit lookahead classification of every data domain
DATA_AVAILABILITY_CLASSIFICATION: Dict[str, str] = {
    "alpha_klines_1h": "TRUE_HISTORICAL_SERIES",       # Sliceable strictly by close_time <= decision_ts
    "alpha_klines_5m": "TRUE_HISTORICAL_SERIES",       # Sliceable strictly by close_time <= decision_ts
    "alpha_klines_1d": "TRUE_HISTORICAL_SERIES",       # Sliceable strictly by close_time <= decision_ts
    "dexscreener_pool": "POINT_IN_TIME_ONLY",          # Free public API has no historical snapshots
    "web3_dynamic": "POINT_IN_TIME_ONLY",              # Free public API has no historical snapshots
    "web3_audit": "POINT_IN_TIME_ONLY",                # Free public API has no historical snapshots
    "goplus_security": "POINT_IN_TIME_ONLY",           # Free public API has no historical snapshots
    "prospective_archive": "PROSPECTIVE_RECORDED",     # Validated only when archive_ts <= decision_ts
}


@dataclass
class BacktestSpecConfig:
    """
    Step 2.5-A: Historical Data Schema, No-Lookahead Rules & Acceptance Criteria.
    Does NOT modify any frozen Step 2.1 - Step 2.4 logic or thresholds.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.5A-1.0"
    decision_interval_sec: int = 3_600       # 1h decision cadence
    forward_horizon_hours: Tuple[int, ...] = (24, 72, 168)  # 1d, 3d, 7d outcome windows
    train_ratio: float = 0.60                # 60% calibration / 40% out-of-sample walk-forward
    min_train_samples: int = 30
    min_oos_samples: int = 20
    fee_bps_per_side: float = 30.0           # 0.30% DEX swap fee per side
    slippage_bps_per_side: float = 50.0      # 0.50% baseline slippage per side
    min_tradable_liquidity_usd: float = 20_000.0
    max_acceptable_false_positive_rate: float = 0.25
    max_acceptable_miss_rate: float = 0.20

    def __post_init__(self) -> None:
        if (
            not isinstance(self.config_version, str)
            or not self.config_version.strip()
            or self.config_version != self.config_version.strip()
        ):
            raise ValueError(f"config_version must be trimmed non-empty string, got {self.config_version!r}")
        if self.config_status not in ALLOWED_CONFIG_STATUSES:
            raise ValueError(f"config_status must be in {ALLOWED_CONFIG_STATUSES}, got {self.config_status!r}")
        if self.decision_interval_sec <= 0 or not self.forward_horizon_hours:
            raise ValueError("Invalid decision_interval_sec or forward_horizon_hours")
        if any(h <= 0 for h in self.forward_horizon_hours):
            raise ValueError("forward_horizon_hours must be positive integers")
        if not (0.4 <= self.train_ratio <= 0.85):
            raise ValueError("train_ratio must be in [0.4, 0.85]")
        if self.min_train_samples <= 0 or self.min_oos_samples <= 0:
            raise ValueError("Sample minimums must be positive")
        if self.fee_bps_per_side < 0 or self.slippage_bps_per_side < 0 or self.min_tradable_liquidity_usd <= 0:
            raise ValueError("Invalid cost or liquidity constraints")

    def config_hash(self) -> str:
        payload = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "decision_interval_sec": self.decision_interval_sec,
            "forward_horizon_hours": list(self.forward_horizon_hours),
            "train_ratio": self.train_ratio,
            "min_train_samples": self.min_train_samples,
            "min_oos_samples": self.min_oos_samples,
            "fee_bps_per_side": self.fee_bps_per_side,
            "slippage_bps_per_side": self.slippage_bps_per_side,
            "min_tradable_liquidity_usd": self.min_tradable_liquidity_usd,
            "max_acceptable_false_positive_rate": self.max_acceptable_false_positive_rate,
            "max_acceptable_miss_rate": self.max_acceptable_miss_rate,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class HistoricalObservationSpec:
    """
    Canonical historical sample record enforcing strict no-lookahead boundaries:
      - feature_cutoff_ms <= decision_ts_ms
      - outcome_start_ms >= decision_ts_ms
      - outcome_end_ms > outcome_start_ms
    """
    alpha_id: str
    symbol: str
    chain_family: str
    decision_ts_ms: int
    feature_cutoff_ms: int
    available_sources: Dict[str, str]  # source_name -> classification
    outcome_start_ms: int
    outcome_end_ms: int
    delisted_or_illiquid: bool = False
    forward_return_net_pct: Optional[float] = None
    max_drawdown_pct: Optional[float] = None


def validate_no_lookahead(
    obs: HistoricalObservationSpec,
    *,
    source_timestamps_ms: Dict[str, int],
) -> Tuple[bool, List[str]]:
    """
    Strict no-lookahead gate:
      1. feature_cutoff_ms <= decision_ts_ms
      2. outcome_start_ms >= decision_ts_ms and outcome_end_ms > outcome_start_ms
      3. Every historical/archived source timestamp <= decision_ts_ms
      4. POINT_IN_TIME_ONLY sources are forbidden for past decision_ts_ms unless archived at <= decision_ts_ms
    """
    violations: List[str] = []
    if obs.chain_family not in SUPPORTED_CHAINS:
        violations.append(f"unsupported_chain:{obs.chain_family}")
    if obs.feature_cutoff_ms > obs.decision_ts_ms:
        violations.append("lookahead_feature_cutoff_after_decision")
    if obs.outcome_start_ms < obs.decision_ts_ms:
        violations.append("lookahead_outcome_starts_before_decision")
    if obs.outcome_end_ms <= obs.outcome_start_ms:
        violations.append("invalid_outcome_window")

    for src, ts_ms in source_timestamps_ms.items():
        if not isinstance(ts_ms, int) or ts_ms <= 0:
            violations.append(f"invalid_source_ts:{src}")
            continue
        if ts_ms > obs.decision_ts_ms:
            violations.append(f"lookahead_source_ts:{src}")
        cls = DATA_AVAILABILITY_CLASSIFICATION.get(src, "UNKNOWN_SOURCE")
        if cls == "POINT_IN_TIME_ONLY":
            violations.append(f"point_in_time_source_prohibited_in_history:{src}")

    if obs.forward_return_net_pct is not None and not math.isfinite(obs.forward_return_net_pct):
        violations.append("non_finite_forward_return")
    if obs.max_drawdown_pct is not None and not math.isfinite(obs.max_drawdown_pct):
        violations.append("non_finite_max_drawdown")

    return len(violations) == 0, violations


def slice_klines_no_lookahead(
    candles: List[List[Any]],
    decision_ts_ms: int,
) -> List[List[Any]]:
    """
    Returns only closed candles whose close_time (index 6) <= decision_ts_ms.
    """
    out: List[List[Any]] = []
    for row in candles:
        if not isinstance(row, list) or len(row) < 7:
            continue
        try:
            close_ms = int(row[6])
        except (TypeError, ValueError):
            continue
        if close_ms <= decision_ts_ms:
            out.append(row)
    return out
