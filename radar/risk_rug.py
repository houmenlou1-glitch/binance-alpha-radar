from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .ingestion import is_flag_true, is_valid_goplus_bool, to_float, to_nonneg_int
from .models import TokenSnapshot
from .risk_concentration import ConcentrationAssessment, ConcentrationConfig, assess_concentration
from .risk_wash import WashTradingAssessment, WashTradingConfig, assess_wash_trading

RUG_LEVELS = ("HIGH_RISK", "MEDIUM_RISK", "LOW_RISK", "UNKNOWN")
ALLOWED_CONFIG_STATUSES = ("INITIAL_UNBACKTESTED_BASELINE", "BACKTEST_VERIFIED")
SUPPORTED_CHAINS = frozenset({"BSC", "Base", "Ethereum", "Solana"})
MAX_FUTURE_CLOCK_SKEW_SEC = 60

CRITICAL_HARD_REJECT_FLAGS = frozenset({
    "RUG_HONEYPOT",
    "RUG_TRADING_BLOCKED",
    "RUG_NON_TRANSFERABLE",
    "RUG_SOL_CRITICAL_AUTHORITY",
    "RUG_EVM_CRITICAL_AUTHORITY",
    "RUG_EXTREME_TAX",
    "RUG_WEB3_AUDIT_HIGH_RISK",
})


@dataclass
class RugPullConfig:
    """
    Configurable initial baseline thresholds for Step 2.3-C Rug-Pull Risk Screening.
    Thresholds are unverified until historical backtest in Step 2.5.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3C-1.0"
    high_tax_pct: float = 25.0
    medium_tax_pct: float = 10.0
    min_liquidity_usd_high_risk: float = 5_000.0
    min_liquidity_usd_medium_risk: float = 20_000.0
    min_lp_locked_pct_medium_risk: float = 20.0
    high_audit_risk_level: int = 4
    medium_audit_risk_level: int = 2
    max_data_age_sec: int = 900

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
            ("high_tax_pct", self.high_tax_pct),
            ("medium_tax_pct", self.medium_tax_pct),
            ("min_liquidity_usd_high_risk", self.min_liquidity_usd_high_risk),
            ("min_liquidity_usd_medium_risk", self.min_liquidity_usd_medium_risk),
            ("min_lp_locked_pct_medium_risk", self.min_lp_locked_pct_medium_risk),
        )
        for name, val in float_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Invalid finite number for {name}: {val!r}")

        if not (0.0 < self.medium_tax_pct < self.high_tax_pct <= 100.0):
            raise ValueError("Tax thresholds must satisfy 0 < medium_tax_pct < high_tax_pct <= 100")
        if not (0.0 < self.min_liquidity_usd_high_risk < self.min_liquidity_usd_medium_risk):
            raise ValueError("Liquidity thresholds must satisfy 0 < min_liquidity_usd_high_risk < min_liquidity_usd_medium_risk")
        if not (0.0 <= self.min_lp_locked_pct_medium_risk <= 100.0):
            raise ValueError("min_lp_locked_pct_medium_risk must be in [0, 100]")

        int_fields = (
            ("high_audit_risk_level", self.high_audit_risk_level),
            ("medium_audit_risk_level", self.medium_audit_risk_level),
            ("max_data_age_sec", self.max_data_age_sec),
        )
        for name, val in int_fields:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.medium_audit_risk_level >= self.high_audit_risk_level:
            raise ValueError("medium_audit_risk_level must be < high_audit_risk_level")

    def config_hash(self) -> str:
        payload = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "high_tax_pct": self.high_tax_pct,
            "medium_tax_pct": self.medium_tax_pct,
            "min_liquidity_usd_high_risk": self.min_liquidity_usd_high_risk,
            "min_liquidity_usd_medium_risk": self.min_liquidity_usd_medium_risk,
            "min_lp_locked_pct_medium_risk": self.min_lp_locked_pct_medium_risk,
            "high_audit_risk_level": self.high_audit_risk_level,
            "medium_audit_risk_level": self.medium_audit_risk_level,
            "max_data_age_sec": self.max_data_age_sec,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class RugSignal:
    check_name: str
    level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    source: str
    fetched_at_utc: Optional[str]
    observed_value: Any
    threshold: Any
    reason: str
    confidence: str = "HIGH"  # HIGH | LOW | UNKNOWN


@dataclass
class RugPullAssessment:
    alpha_id: str
    symbol: str
    chain_family: str
    overall_level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    hard_reject: bool
    check_coverage_pct: float
    risk_flags: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    signals: List[RugSignal] = field(default_factory=list)
    disclaimer: str = "Heuristic rug-pull risk screening only (missing data is never treated as safe)."
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3C-1.0"
    config_hash: str = ""


@dataclass
class UnifiedRiskAssessment:
    """Unified read-only Step 2.3 risk aggregator across 2.3-A (Wash), 2.3-B (Concentration), and 2.3-C (Rug)."""
    alpha_id: str
    symbol: str
    chain_family: str
    overall_level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    hard_reject: bool
    overall_check_coverage_pct: float
    risk_flags: List[str] = field(default_factory=list)
    low_confidence_signals: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    wash: Optional[WashTradingAssessment] = None
    concentration: Optional[ConcentrationAssessment] = None
    rug: Optional[RugPullAssessment] = None
    config_versions: Dict[str, str] = field(default_factory=dict)
    config_hashes: Dict[str, str] = field(default_factory=dict)


def _parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _is_snapshot_fresh(snap_ts: Optional[float], now_utc: Optional[str], max_age_sec: int) -> Tuple[bool, Optional[str]]:
    if snap_ts is None:
        return False, "missing_or_invalid_snapshot_timestamp"
    if now_utc is None:
        return True, None
    now_ts = _parse_utc_ts(now_utc)
    if now_ts is None:
        return False, "invalid_now_utc_timestamp"
    delta = snap_ts - now_ts
    if delta > MAX_FUTURE_CLOCK_SKEW_SEC:
        return False, "future_snapshot_timestamp"
    if delta < -max_age_sec:
        return False, "stale_snapshot_timestamp"
    return True, None


def _is_goplus_fresh(snap: TokenSnapshot, snap_ts: Optional[float], max_age_sec: int) -> Tuple[bool, Optional[str]]:
    if snap.goplus_status not in ("OK", "INCOMPLETE"):
        return False, f"goplus_status={snap.goplus_status}"
    if snap_ts is None:
        return False, "missing_or_invalid_snapshot_timestamp"
    gp_ts = _parse_utc_ts(snap.goplus_fetched_at_utc)
    if gp_ts is None:
        return False, "missing_or_invalid_goplus_timestamp"
    delta = gp_ts - snap_ts
    if delta > MAX_FUTURE_CLOCK_SKEW_SEC:
        return False, "future_goplus_timestamp"
    if delta < -max_age_sec:
        return False, "stale_goplus_timestamp"
    return True, None


def _parse_gp_dict_status(raw_entry: Dict[str, Any], key: str) -> Optional[bool]:
    val = raw_entry.get(key)
    if isinstance(val, dict):
        s = val.get("status")
        return is_flag_true(s) if is_valid_goplus_bool(s) else None
    return is_flag_true(val) if is_valid_goplus_bool(val) else None


def assess_rug_pull(
    snap: TokenSnapshot,
    config: Optional[RugPullConfig] = None,
    now_utc: Optional[str] = None,
) -> RugPullAssessment:
    """
    Step 2.3-C: Read-only rug-pull risk screening.
    - Separates contract authority, trading restrictions, and liquidity/audit evidence.
    - Requires independent goplus_fetched_at_utc freshness for all GoPlus checks.
    - Never marks missing/unverified data as LOW_RISK or hard_reject.
    """
    cfg = config or RugPullConfig()
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    snap_fresh, snap_err = _is_snapshot_fresh(snap_ts, now_utc, cfg.max_data_age_sec)

    if snap.chain_family not in SUPPORTED_CHAINS or not snap_fresh:
        reason = "unsupported_chain_family" if snap.chain_family not in SUPPORTED_CHAINS else (snap_err or "stale_snapshot")
        missing = ["contract_permission_risk", "trading_restriction_risk", "liquidity_and_audit_risk"]
        sigs = [
            RugSignal(
                check_name=chk,
                level="UNKNOWN",
                source="snapshot_gate",
                fetched_at_utc=snap.fetched_at_utc,
                observed_value=None,
                threshold={},
                reason=reason,
                confidence="UNKNOWN",
            )
            for chk in missing
        ]
        return RugPullAssessment(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            overall_level="UNKNOWN",
            hard_reject=False,
            check_coverage_pct=0.0,
            risk_flags=[],
            missing_evidence=missing,
            signals=sigs,
            config_status=cfg.config_status,
            config_version=cfg.config_version,
            config_hash=cfg.config_hash(),
        )

    signals: List[RugSignal] = []
    missing_evidence: List[str] = []
    risk_flags: List[str] = []

    gp_fresh, gp_err = _is_goplus_fresh(snap, snap_ts, cfg.max_data_age_sec)
    gp = snap.goplus_raw if (gp_fresh and isinstance(snap.goplus_raw, dict)) else {}

    # Check 1: Contract authority / permission risk
    if not gp_fresh:
        missing_evidence.append("contract_permission_risk")
        signals.append(RugSignal(
            check_name="contract_permission_risk",
            level="UNKNOWN",
            source="goplus.authority",
            fetched_at_utc=snap.goplus_fetched_at_utc,
            observed_value=None,
            threshold={},
            reason=gp_err or "unverified_goplus_timestamp",
            confidence="UNKNOWN",
        ))
    elif snap.chain_family == "Solana":
        mintable = _parse_gp_dict_status(gp, "mintable")
        freezable = _parse_gp_dict_status(gp, "freezable")
        closable = _parse_gp_dict_status(gp, "closable")
        non_xfer = _parse_gp_dict_status(gp, "non_transferable")
        if None in (mintable, freezable, closable, non_xfer):
            missing_evidence.append("contract_permission_risk")
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level="UNKNOWN",
                source="goplus.solana.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value=None,
                threshold={},
                reason="missing_solana_authority_fields",
                confidence="UNKNOWN",
            ))
        else:
            if freezable or closable or non_xfer:
                lvl = "HIGH_RISK"
                risk_flags.append("RUG_SOL_CRITICAL_AUTHORITY")
                reason = f"critical Solana authority enabled (freezable={freezable}, closable={closable}, non_transferable={non_xfer})"
            elif mintable:
                lvl = "MEDIUM_RISK"
                risk_flags.append("RUG_SOL_MINTABLE")
                reason = "Solana mintable authority enabled"
            else:
                lvl = "LOW_RISK"
                reason = "all checked Solana authority flags disabled"
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level=lvl,
                source="goplus.solana.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"mintable": mintable, "freezable": freezable, "closable": closable, "non_transferable": non_xfer},
                threshold={},
                reason=reason,
                confidence="HIGH",
            ))
    else:
        # EVM permission check
        owner_chg = _parse_gp_dict_status(gp, "owner_change_balance")
        take_back = _parse_gp_dict_status(gp, "can_take_back_ownership")
        selfdestruct = _parse_gp_dict_status(gp, "selfdestruct")
        hidden_owner = _parse_gp_dict_status(gp, "hidden_owner")
        is_mintable = _parse_gp_dict_status(gp, "is_mintable")
        is_open_src = _parse_gp_dict_status(gp, "is_open_source")

        if owner_chg or take_back or selfdestruct:
            lvl = "HIGH_RISK"
            risk_flags.append("RUG_EVM_CRITICAL_AUTHORITY")
            reason = f"critical EVM authority enabled (owner_change_balance={owner_chg}, take_back={take_back}, selfdestruct={selfdestruct})"
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level=lvl,
                source="goplus.evm.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"owner_change_balance": owner_chg, "can_take_back_ownership": take_back, "selfdestruct": selfdestruct},
                threshold={},
                reason=reason,
                confidence="HIGH",
            ))
        elif is_mintable or hidden_owner or (is_open_src is False):
            lvl = "MEDIUM_RISK"
            if is_mintable:
                risk_flags.append("RUG_EVM_MINTABLE")
            if is_open_src is False:
                risk_flags.append("RUG_EVM_UNVERIFIED_SOURCE")
            if hidden_owner:
                risk_flags.append("RUG_EVM_HIDDEN_OWNER")
            reason = f"elevated EVM permission/source risk (mintable={is_mintable}, hidden_owner={hidden_owner}, open_source={is_open_src})"
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level=lvl,
                source="goplus.evm.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"is_mintable": is_mintable, "hidden_owner": hidden_owner, "is_open_source": is_open_src},
                threshold={},
                reason=reason,
                confidence="HIGH",
            ))
        elif is_open_src is None and is_mintable is None:
            missing_evidence.append("contract_permission_risk")
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level="UNKNOWN",
                source="goplus.evm.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value=None,
                threshold={},
                reason="missing_evm_authority_and_source_fields",
                confidence="UNKNOWN",
            ))
        else:
            signals.append(RugSignal(
                check_name="contract_permission_risk",
                level="LOW_RISK",
                source="goplus.evm.authority",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"is_open_source": is_open_src, "is_mintable": is_mintable, "hidden_owner": hidden_owner},
                threshold={},
                reason="no_critical_evm_authority_detected",
                confidence="HIGH",
            ))

    # Check 2: Trading restriction & tax risk
    if not gp_fresh:
        missing_evidence.append("trading_restriction_risk")
        signals.append(RugSignal(
            check_name="trading_restriction_risk",
            level="UNKNOWN",
            source="goplus.trading",
            fetched_at_utc=snap.goplus_fetched_at_utc,
            observed_value=None,
            threshold={"medium_tax_pct": cfg.medium_tax_pct, "high_tax_pct": cfg.high_tax_pct},
            reason=gp_err or "unverified_goplus_timestamp",
            confidence="UNKNOWN",
        ))
    elif snap.chain_family == "Solana":
        non_xfer = _parse_gp_dict_status(gp, "non_transferable")
        if non_xfer is None:
            missing_evidence.append("trading_restriction_risk")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="UNKNOWN",
                source="goplus.solana.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value=None,
                threshold={},
                reason="missing_solana_non_transferable",
                confidence="UNKNOWN",
            ))
        elif non_xfer:
            risk_flags.append("RUG_NON_TRANSFERABLE")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="HIGH_RISK",
                source="goplus.solana.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"non_transferable": True},
                threshold={},
                reason="Solana token marked non_transferable",
                confidence="HIGH",
            ))
        else:
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="LOW_RISK",
                source="goplus.solana.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"non_transferable": False},
                threshold={},
                reason="Solana token transferable",
                confidence="HIGH",
            ))
    else:
        is_hp = _parse_gp_dict_status(gp, "is_honeypot")
        cannot_sell_all = _parse_gp_dict_status(gp, "cannot_sell_all")
        cannot_buy = _parse_gp_dict_status(gp, "cannot_buy")
        pausable = _parse_gp_dict_status(gp, "transfer_pausable")
        blacklisted = _parse_gp_dict_status(gp, "is_blacklisted")

        raw_bt = to_float(gp.get("buy_tax")) if "buy_tax" in gp and gp.get("buy_tax") not in (None, "") else None
        raw_st = to_float(gp.get("sell_tax")) if "sell_tax" in gp and gp.get("sell_tax") not in (None, "") else None
        buy_tax_pct = (raw_bt * 100.0) if (raw_bt is not None and math.isfinite(raw_bt) and 0.0 <= raw_bt <= 1.0) else None
        sell_tax_pct = (raw_st * 100.0) if (raw_st is not None and math.isfinite(raw_st) and 0.0 <= raw_st <= 1.0) else None
        bad_tax_present = (
            ("buy_tax" in gp and gp.get("buy_tax") not in (None, "") and buy_tax_pct is None)
            or ("sell_tax" in gp and gp.get("sell_tax") not in (None, "") and sell_tax_pct is None)
        )

        if is_hp is True:
            risk_flags.append("RUG_HONEYPOT")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="HIGH_RISK",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"is_honeypot": True},
                threshold={},
                reason="honeypot detected by GoPlus",
                confidence="HIGH",
            ))
        elif cannot_sell_all is True or cannot_buy is True:
            risk_flags.append("RUG_TRADING_BLOCKED")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="HIGH_RISK",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"cannot_sell_all": cannot_sell_all, "cannot_buy": cannot_buy},
                threshold={},
                reason=f"trading blocked (cannot_sell_all={cannot_sell_all}, cannot_buy={cannot_buy})",
                confidence="HIGH",
            ))
        elif (buy_tax_pct is not None and buy_tax_pct >= cfg.high_tax_pct) or (sell_tax_pct is not None and sell_tax_pct >= cfg.high_tax_pct):
            risk_flags.append("RUG_EXTREME_TAX")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="HIGH_RISK",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"buy_tax_pct": buy_tax_pct, "sell_tax_pct": sell_tax_pct},
                threshold={"high_tax_pct": cfg.high_tax_pct},
                reason=f"extreme trading tax (buy={buy_tax_pct}%, sell={sell_tax_pct}%) >= {cfg.high_tax_pct}%",
                confidence="HIGH",
            ))
        elif is_hp is None or bad_tax_present:
            missing_evidence.append("trading_restriction_risk")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="UNKNOWN",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value=None,
                threshold={"medium_tax_pct": cfg.medium_tax_pct, "high_tax_pct": cfg.high_tax_pct},
                reason="invalid_tax_or_missing_honeypot_flag",
                confidence="UNKNOWN",
            ))
        elif pausable is True or blacklisted is True or (
            (buy_tax_pct is not None and buy_tax_pct >= cfg.medium_tax_pct)
            or (sell_tax_pct is not None and sell_tax_pct >= cfg.medium_tax_pct)
        ):
            if pausable or blacklisted:
                risk_flags.append("RUG_TRANSFER_RESTRICTION")
            if (buy_tax_pct is not None and buy_tax_pct >= cfg.medium_tax_pct) or (sell_tax_pct is not None and sell_tax_pct >= cfg.medium_tax_pct):
                risk_flags.append("RUG_ELEVATED_TAX")
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="MEDIUM_RISK",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"pausable": pausable, "blacklisted": blacklisted, "buy_tax_pct": buy_tax_pct, "sell_tax_pct": sell_tax_pct},
                threshold={"medium_tax_pct": cfg.medium_tax_pct},
                reason="elevated tax or transfer restriction flag",
                confidence="HIGH",
            ))
        else:
            signals.append(RugSignal(
                check_name="trading_restriction_risk",
                level="LOW_RISK",
                source="goplus.evm.trading",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value={"is_honeypot": False, "buy_tax_pct": buy_tax_pct, "sell_tax_pct": sell_tax_pct},
                threshold={"medium_tax_pct": cfg.medium_tax_pct, "high_tax_pct": cfg.high_tax_pct},
                reason="no honeypot, trading block, or elevated tax detected",
                confidence="HIGH",
            ))

    # Check 3: Liquidity adequacy, LP lock, and Web3 audit risk
    liq_ok = snap.effective_liquidity is not None and snap.effective_liquidity.status == "OK"
    liq_v = to_float(snap.effective_liquidity.value) if liq_ok else None
    liq_valid = liq_v is not None and math.isfinite(liq_v) and liq_v > 0

    audit_ok = snap.web3_audit_status == "OK" and snap.web3_audit_has_result is True
    audit_lvl = to_nonneg_int(snap.web3_audit_risk_level) if audit_ok else None

    lp_locked_pct: Optional[float] = None
    if gp_fresh and isinstance(gp.get("lp_holders"), list) and len(gp["lp_holders"]) > 0:
        locked_sum = 0.0
        lp_valid = True
        for lp in gp["lp_holders"]:
            if not isinstance(lp, dict):
                lp_valid = False
                break
            p = to_float(lp.get("percent"))
            if p is None or not math.isfinite(p) or p < 0.0 or p > 1.0:
                lp_valid = False
                break
            if is_flag_true(lp.get("is_locked")):
                locked_sum += p * 100.0
        if lp_valid and math.isfinite(locked_sum) and locked_sum <= 105.0:
            lp_locked_pct = round(locked_sum, 4)

    if audit_lvl is not None and audit_lvl >= cfg.high_audit_risk_level:
        risk_flags.append("RUG_WEB3_AUDIT_HIGH_RISK")
        signals.append(RugSignal(
            check_name="liquidity_and_audit_risk",
            level="HIGH_RISK",
            source="binance_web3.audit",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value={"audit_risk_level": audit_lvl, "effective_liquidity_usd": liq_v, "lp_locked_pct": lp_locked_pct},
            threshold={"high_audit_risk_level": cfg.high_audit_risk_level},
            reason=f"Web3 audit riskLevel={audit_lvl} >= {cfg.high_audit_risk_level}",
            confidence="HIGH",
        ))
    elif liq_valid and liq_v < cfg.min_liquidity_usd_high_risk:
        risk_flags.append("RUG_CRITICALLY_LOW_LIQUIDITY")
        signals.append(RugSignal(
            check_name="liquidity_and_audit_risk",
            level="HIGH_RISK",
            source=snap.effective_liquidity.source,
            fetched_at_utc=snap.effective_liquidity.fetched_at_utc,
            observed_value={"effective_liquidity_usd": liq_v, "audit_risk_level": audit_lvl, "lp_locked_pct": lp_locked_pct},
            threshold={"min_liquidity_usd_high_risk": cfg.min_liquidity_usd_high_risk},
            reason=f"effective liquidity ${liq_v:.2f} < ${cfg.min_liquidity_usd_high_risk:.0f}",
            confidence="HIGH",
        ))
    elif not liq_valid or not audit_ok:
        missing_evidence.append("liquidity_and_audit_risk")
        signals.append(RugSignal(
            check_name="liquidity_and_audit_risk",
            level="UNKNOWN",
            source="reconciled.liquidity / binance_web3.audit",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value={"effective_liquidity_usd": liq_v, "web3_audit_status": snap.web3_audit_status, "lp_locked_pct": lp_locked_pct},
            threshold={},
            reason="missing_effective_liquidity_or_web3_audit",
            confidence="UNKNOWN",
        ))
    elif (
        (audit_lvl is not None and audit_lvl >= cfg.medium_audit_risk_level)
        or liq_v < cfg.min_liquidity_usd_medium_risk
        or (lp_locked_pct is not None and lp_locked_pct < cfg.min_lp_locked_pct_medium_risk)
    ):
        if lp_locked_pct is not None and lp_locked_pct < cfg.min_lp_locked_pct_medium_risk:
            risk_flags.append("RUG_LOW_LP_LOCKED")
        if liq_v < cfg.min_liquidity_usd_medium_risk:
            risk_flags.append("RUG_THIN_LIQUIDITY")
        if audit_lvl is not None and audit_lvl >= cfg.medium_audit_risk_level:
            risk_flags.append("RUG_WEB3_AUDIT_MEDIUM_RISK")
        signals.append(RugSignal(
            check_name="liquidity_and_audit_risk",
            level="MEDIUM_RISK",
            source="reconciled.liquidity / binance_web3.audit",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value={"effective_liquidity_usd": liq_v, "audit_risk_level": audit_lvl, "lp_locked_pct": lp_locked_pct},
            threshold={"min_liquidity_usd_medium_risk": cfg.min_liquidity_usd_medium_risk, "min_lp_locked_pct": cfg.min_lp_locked_pct_medium_risk},
            reason="elevated audit risk, thin liquidity, or low LP lock",
            confidence="HIGH",
        ))
    else:
        signals.append(RugSignal(
            check_name="liquidity_and_audit_risk",
            level="LOW_RISK",
            source="reconciled.liquidity / binance_web3.audit",
            fetched_at_utc=snap.fetched_at_utc,
            observed_value={"effective_liquidity_usd": liq_v, "audit_risk_level": audit_lvl, "lp_locked_pct": lp_locked_pct},
            threshold={"min_liquidity_usd_medium_risk": cfg.min_liquidity_usd_medium_risk},
            reason="liquidity and audit checks within normal range",
            confidence="HIGH",
        ))

    all_levels = [s.level for s in signals]
    known_levels = [lv for lv in all_levels if lv != "UNKNOWN"]
    cov_pct = round((len(known_levels) / len(signals)) * 100.0, 2) if signals else 0.0

    high_conf_levels = [s.level for s in signals if s.confidence == "HIGH"]
    if "HIGH_RISK" in high_conf_levels:
        overall = "HIGH_RISK"
    elif "MEDIUM_RISK" in high_conf_levels:
        overall = "MEDIUM_RISK"
    elif "UNKNOWN" in all_levels or not signals:
        overall = "UNKNOWN"
    else:
        overall = "LOW_RISK"

    hard_reject = any(f in CRITICAL_HARD_REJECT_FLAGS for f in risk_flags)

    return RugPullAssessment(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        overall_level=overall,
        hard_reject=hard_reject,
        check_coverage_pct=cov_pct,
        risk_flags=risk_flags,
        missing_evidence=missing_evidence,
        signals=signals,
        config_status=cfg.config_status,
        config_version=cfg.config_version,
        config_hash=cfg.config_hash(),
    )


def assess_unified_risk(
    snap: TokenSnapshot,
    wash_config: Optional[WashTradingConfig] = None,
    concentration_config: Optional[ConcentrationConfig] = None,
    rug_config: Optional[RugPullConfig] = None,
    now_utc: Optional[str] = None,
) -> UnifiedRiskAssessment:
    """
    Unified Step 2.3 Risk Aggregator:
    - Keeps Wash (2.3-A), Concentration (2.3-B), and Rug-Pull (2.3-C) independent.
    - Never lets UNKNOWN in one module mask confirmed HIGH_RISK or MEDIUM_RISK in another.
    - Sets hard_reject strictly from verified critical rug-pull flags (never from missing data).
    """
    wash_res = assess_wash_trading(snap, wash_config)
    conc_res = assess_concentration(snap, concentration_config, now_utc=now_utc)
    rug_res = assess_rug_pull(snap, rug_config, now_utc=now_utc)

    levels = (wash_res.overall_level, conc_res.overall_level, rug_res.overall_level)
    if "HIGH_RISK" in levels:
        overall = "HIGH_RISK"
    elif "MEDIUM_RISK" in levels:
        overall = "MEDIUM_RISK"
    elif "UNKNOWN" in levels:
        overall = "UNKNOWN"
    else:
        overall = "LOW_RISK"

    all_signals = list(wash_res.signals) + list(conc_res.signals) + list(rug_res.signals)
    known = [s for s in all_signals if s.level != "UNKNOWN"]
    overall_cov = round((len(known) / len(all_signals)) * 100.0, 2) if all_signals else 0.0

    combined_flags = list(dict.fromkeys(wash_res.risk_flags + conc_res.risk_flags + rug_res.risk_flags))
    combined_missing = list(dict.fromkeys(wash_res.missing_evidence + conc_res.missing_evidence + rug_res.missing_evidence))

    return UnifiedRiskAssessment(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        overall_level=overall,
        hard_reject=rug_res.hard_reject,
        overall_check_coverage_pct=overall_cov,
        risk_flags=combined_flags,
        low_confidence_signals=list(wash_res.low_confidence_signals),
        missing_evidence=combined_missing,
        wash=wash_res,
        concentration=conc_res,
        rug=rug_res,
        config_versions={
            "wash": wash_res.config_version,
            "concentration": conc_res.config_version,
            "rug": rug_res.config_version,
        },
        config_hashes={
            "wash": wash_res.config_hash,
            "concentration": conc_res.config_hash,
            "rug": rug_res.config_hash,
        },
    )
