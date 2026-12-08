from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FieldProvenance:
    """Traceable wrapper for any normalized metric."""
    value: Any
    source: str
    status: str  # "OK" | "MISSING_NA" | "RATE_LIMITED_429" | "API_ERROR" | "ZERO_ACTIVITY"
    fetched_at_utc: str
    note: Optional[str] = None


@dataclass
class KlineFetchMeta:
    """Explicit audit trail for USDT -> USDC fallback and K-line quality validation."""
    interval: str
    requested_quote: str
    fallback_triggered: bool
    fallback_reason: Optional[str]
    final_quote: Optional[str]
    fallback_attempts: int
    quality_passed: bool
    http_status: Optional[int] = None
    api_code: Optional[str] = None
    first_http_status: Optional[int] = None
    first_api_code: Optional[str] = None
    candles_count: int = 0
    min_candles_required: int = 6
    quality_detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenSnapshot:
    """Unified read-only snapshot for a single Pre-CEX Alpha candidate (Step 2.1)."""
    alpha_id: str
    symbol: str
    chain_id: str
    chain_family: str  # BSC | Solana | Base | Ethereum
    contract_address: str
    fetched_at_utc: str

    # Alpha base fields (100% expected coverage)
    price: FieldProvenance
    volume24h: FieldProvenance
    alpha_liquidity: FieldProvenance
    alpha_holders: FieldProvenance
    market_cap: FieldProvenance

    # K-lines by interval ("5m", "15m", "1h", "4h")
    klines: Dict[str, List[List[Any]]] = field(default_factory=dict)
    kline_meta: Dict[str, KlineFetchMeta] = field(default_factory=dict)

    # DexScreener on-chain pool fields
    # "OK" | "INVALID_POOL" | "NO_POOL" | "API_ERROR" | "RATE_LIMITED_429" | "MISSING_NA"
    ds_status: str = "MISSING_NA"
    ds_fetched_at_utc: Optional[str] = None
    ds_pool_address: Optional[str] = None
    ds_liquidity_usd: Optional[FieldProvenance] = None
    ds_volume_m5: Optional[FieldProvenance] = None
    ds_txns_m5_buys: Optional[int] = None
    ds_txns_m5_sells: Optional[int] = None
    ds_vs_alpha_liq_ratio: Optional[float] = None
    bsc_small_pool_anomalous: bool = False

    # Effective reconciled liquidity (Alpha primary, cross-checked with DS)
    effective_liquidity: Optional[FieldProvenance] = None

    # Binance Web3 dynamic & audit
    web3_holders: Optional[FieldProvenance] = None
    web3_smart_money_holders: Optional[FieldProvenance] = None
    web3_dev_holding_pct: Optional[FieldProvenance] = None  # Optional; MISSING_NA when absent
    web3_audit_status: str = "MISSING_NA"  # "OK" | "NO_RESULT" | "API_ERROR" | "MISSING_NA"
    web3_audit_has_result: Optional[bool] = None
    web3_audit_risk_level: Optional[int] = None

    # GoPlus security (EVM vs Solana native)
    # "OK" | "INCOMPLETE" | "RATE_LIMITED_429" | "HTTP_ERROR" | "API_ERROR" | "UNSUPPORTED_CHAIN" | "NO_MATCHING_CONTRACT" | "MISSING_NA"
    goplus_status: str = "MISSING_NA"
    goplus_fetched_at_utc: Optional[str] = None
    goplus_raw: Dict[str, Any] = field(default_factory=dict)

    # Optional narrative / external activity signal (excluded from denominator if MISSING_NA)
    narrative_score_input: Optional[FieldProvenance] = None


@dataclass
class DataQualityReport:
    """Independent data confidence assessment (separated from opportunity_score)."""
    data_confidence: float  # 0.0 - 100.0
    required_fields_present: int
    required_fields_total: int
    kline_intervals_passed: int
    kline_intervals_total: int
    liquidity_cross_consistent: Optional[bool]
    ds_activity_5m_status: str = "MISSING_NA"
    goplus_fields_complete: Optional[bool] = None
    quote_volume_complete: Optional[bool] = None
    required_missing_fields: List[str] = field(default_factory=list)
    optional_missing_fields: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    rate_limited_sources: List[str] = field(default_factory=list)
    anomalies: List[str] = field(default_factory=list)


@dataclass
class DimensionScore:
    name: str
    weight: float
    included: bool
    raw_score: Optional[float]  # 0.0 - 100.0 when included, None when excluded
    exclude_reason: Optional[str] = None
    formula_inputs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoreBreakdown:
    """Step 2.2 output: opportunity_score and data_confidence strictly separated."""
    alpha_id: str
    symbol: str
    chain_family: str
    config_status: str  # "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str
    config_hash: str
    score_status: str  # "OK" | "INSUFFICIENT_SCORE_COVERAGE"
    opportunity_score: Optional[float]  # 0.0 - 100.0 normalized over active weights; None if insufficient
    data_confidence: float  # 0.0 - 100.0
    active_weight_sum: float
    minimum_active_weight: float
    total_configured_weight: float
    dimensions: Dict[str, DimensionScore]
    quality_report: DataQualityReport
    risk_flags: List[str] = field(default_factory=list)
    hard_reject: bool = False
