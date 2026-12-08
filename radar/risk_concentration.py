from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .ingestion import is_flag_true, to_float, to_nonneg_int
from .models import FieldProvenance, TokenSnapshot

CONCENTRATION_LEVELS = ("HIGH_RISK", "MEDIUM_RISK", "LOW_RISK", "UNKNOWN")
ALLOWED_CONFIG_STATUSES = ("INITIAL_UNBACKTESTED_BASELINE", "BACKTEST_VERIFIED")
SUPPORTED_EVM_CHAINS = frozenset({"BSC", "Base", "Ethereum"})
SUPPORTED_CHAINS = frozenset({"BSC", "Base", "Ethereum", "Solana"})
MAX_FUTURE_CLOCK_SKEW_SEC = 60

_EVM_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58_MAP = {ch: idx for idx, ch in enumerate(_BASE58_ALPHABET)}
_EXCHANGE_OR_BURN_WORDS = frozenset({
    "binance", "okx", "bybit", "coinbase", "kraken", "kucoin",
    "gate", "htx", "mexc", "bitget", "dead", "burn", "null",
})


@dataclass
class ConcentrationConfig:
    """
    Configurable initial baseline thresholds for Step 2.3-B Concentration Risk Screening.
    Thresholds are unverified until historical backtest in Step 2.5.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3B-1.0"
    min_holders_high_risk: int = 100
    min_holders_medium_risk: int = 500
    high_dev_holding_pct: float = 15.0
    medium_dev_holding_pct: float = 5.0
    high_top10_unlocked_pct: float = 50.0
    medium_top10_unlocked_pct: float = 30.0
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

        int_fields = (
            ("min_holders_high_risk", self.min_holders_high_risk),
            ("min_holders_medium_risk", self.min_holders_medium_risk),
            ("max_data_age_sec", self.max_data_age_sec),
        )
        for name, val in int_fields:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.min_holders_high_risk >= self.min_holders_medium_risk:
            raise ValueError("min_holders_high_risk must be < min_holders_medium_risk")

        float_fields = (
            ("high_dev_holding_pct", self.high_dev_holding_pct),
            ("medium_dev_holding_pct", self.medium_dev_holding_pct),
            ("high_top10_unlocked_pct", self.high_top10_unlocked_pct),
            ("medium_top10_unlocked_pct", self.medium_top10_unlocked_pct),
        )
        for name, val in float_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"Invalid finite number for {name}: {val!r}")

        if not (0.0 < self.medium_dev_holding_pct < self.high_dev_holding_pct <= 100.0):
            raise ValueError("Dev holding thresholds must satisfy 0 < medium_dev_holding_pct < high_dev_holding_pct <= 100")
        if not (0.0 < self.medium_top10_unlocked_pct < self.high_top10_unlocked_pct <= 100.0):
            raise ValueError("Top10 thresholds must satisfy 0 < medium_top10_unlocked_pct < high_top10_unlocked_pct <= 100")

    def config_hash(self) -> str:
        payload = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "min_holders_high_risk": self.min_holders_high_risk,
            "min_holders_medium_risk": self.min_holders_medium_risk,
            "high_dev_holding_pct": self.high_dev_holding_pct,
            "medium_dev_holding_pct": self.medium_dev_holding_pct,
            "high_top10_unlocked_pct": self.high_top10_unlocked_pct,
            "medium_top10_unlocked_pct": self.medium_top10_unlocked_pct,
            "max_data_age_sec": self.max_data_age_sec,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class ConcentrationSignal:
    check_name: str
    level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    source: str
    fetched_at_utc: Optional[str]
    observed_value: Any
    threshold: Any
    reason: str
    confidence: str = "HIGH"  # HIGH | LOW | UNKNOWN


@dataclass
class ConcentrationAssessment:
    alpha_id: str
    symbol: str
    chain_family: str
    overall_level: str  # HIGH_RISK | MEDIUM_RISK | LOW_RISK | UNKNOWN
    check_coverage_pct: float  # % of checks with non-UNKNOWN verdict (检测覆盖率)
    risk_flags: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    signals: List[ConcentrationSignal] = field(default_factory=list)
    disclaimer: str = "Heuristic concentration risk screening only (not confirmed insider control)."
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.3B-1.0"
    config_hash: str = ""


def _parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _is_snapshot_fresh(snap_ts: Optional[float], now_utc: Optional[str], max_age_sec: int) -> Tuple[bool, Optional[str]]:
    """
    Validate snapshot timestamp:
    - snap.fetched_at_utc must always be valid.
    - When now_utc is supplied (real-time monitoring), reject snapshots older than max_age_sec
      or ahead by more than MAX_FUTURE_CLOCK_SKEW_SEC.
    - When now_utc is None (historical backtest replay), only field-to-snapshot alignment applies.
    """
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


def _is_prov_fresh(prov: Optional[FieldProvenance], snap_ts: Optional[float], max_age_sec: int) -> Tuple[bool, Optional[str]]:
    if prov is None:
        return False, "missing_provenance"
    if prov.status != "OK":
        return False, f"status={prov.status}"
    if snap_ts is None:
        return False, "missing_or_invalid_snapshot_timestamp"
    pts = _parse_utc_ts(prov.fetched_at_utc)
    if pts is None:
        return False, "missing_or_invalid_field_timestamp"
    delta = pts - snap_ts
    if delta > MAX_FUTURE_CLOCK_SKEW_SEC:
        return False, "future_field_timestamp"
    if delta < -max_age_sec:
        return False, "stale_field_timestamp"
    return True, None


def _is_goplus_fresh(snap: TokenSnapshot, snap_ts: Optional[float], max_age_sec: int) -> Tuple[bool, Optional[str]]:
    """Require explicit GoPlus status OK/INCOMPLETE and independent goplus_fetched_at_utc freshness."""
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


def _decode_base58_32bytes(addr: str) -> Optional[bytes]:
    if not addr or not isinstance(addr, str):
        return None
    n = 0
    for ch in addr:
        val = _BASE58_MAP.get(ch)
        if val is None:
            return None
        n = n * 58 + val
    leading_zeros = 0
    for ch in addr:
        if ch == "1":
            leading_zeros += 1
        else:
            break
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n > 0 else b""
    decoded = (b"\x00" * leading_zeros) + raw
    return decoded if len(decoded) == 32 else None


def _extract_holder_address(entry: Dict[str, Any], chain_family: str) -> Any:
    """
    Extract holder identity field by chain schema:
    - EVM (BSC/Base/Ethereum): strictly `address`
    - Solana GoPlus token_security: `account` (owner wallet), falling back to `address` only if `account` key is absent
    """
    if chain_family == "Solana":
        return entry.get("account") if "account" in entry else entry.get("address")
    return entry.get("address")


def _normalize_holder_address(raw_addr: Any, chain_family: str) -> Optional[str]:
    if chain_family not in SUPPORTED_CHAINS:
        return None
    if not isinstance(raw_addr, str):
        return None
    addr = raw_addr.strip()
    if chain_family == "Solana":
        return addr if _decode_base58_32bytes(addr) is not None else None
    if chain_family in SUPPORTED_EVM_CHAINS and _EVM_ADDR_RE.match(addr):
        return addr.lower()
    return None


def _classify_holder(holder: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Exclusive holder classification with explicit priority:
    locked > contract > exchange_or_burn_tag > eoa_unlocked.
    Uses token/word-boundary matching on tag to avoid accidental substring false positives.
    """
    if is_flag_true(holder.get("is_locked")):
        return True, "locked"
    if is_flag_true(holder.get("is_contract")):
        return True, "contract"
    tag = str(holder.get("tag") or "").strip().lower()
    if tag:
        words = set(re.findall(r"[a-z0-9]+", tag))
        if words & _EXCHANGE_OR_BURN_WORDS:
            return True, "exchange_or_burn_tag"
    return False, "eoa_unlocked"


def assess_concentration(
    snap: TokenSnapshot,
    config: Optional[ConcentrationConfig] = None,
    now_utc: Optional[str] = None,
) -> ConcentrationAssessment:
    """
    Step 2.3-B: Read-only concentration risk screening.
    - Rejects unknown/unsupported chain_family to UNKNOWN.
    - Enforces snapshot freshness when now_utc is provided (live monitoring), while supporting historical replay (now_utc=None).
    - Never infers LOW_RISK from missing, unverified, stale, or >5x conflicting holder data.
    - Requires independent goplus_fetched_at_utc for GoPlus Creator fallback and Top-10 holders.
    - Validates all holder entries (including strict 32-byte Base58 decode for Solana), normalizes addresses,
      rejects duplicates, sorts descending by percent, and computes both raw_top10_pct and unlocked_eoa_top10_pct.
    """
    cfg = config or ConcentrationConfig()
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    snap_fresh, snap_err = _is_snapshot_fresh(snap_ts, now_utc, cfg.max_data_age_sec)

    if snap.chain_family not in SUPPORTED_CHAINS or not snap_fresh:
        reason = "unsupported_chain_family" if snap.chain_family not in SUPPORTED_CHAINS else (snap_err or "stale_snapshot")
        missing = ["holder_count_depth", "dev_holding_pct", "top_holders_concentration"]
        sigs = [
            ConcentrationSignal(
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
        return ConcentrationAssessment(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            overall_level="UNKNOWN",
            check_coverage_pct=0.0,
            risk_flags=[],
            missing_evidence=missing,
            signals=sigs,
            config_status=cfg.config_status,
            config_version=cfg.config_version,
            config_hash=cfg.config_hash(),
        )

    signals: List[ConcentrationSignal] = []
    missing_evidence: List[str] = []
    risk_flags: List[str] = []

    # Check 1: Holder count depth with strict 5x dual-source conflict -> UNKNOWN
    w3_fresh, w3_err = _is_prov_fresh(snap.web3_holders, snap_ts, cfg.max_data_age_sec)
    w3_raw = to_nonneg_int(snap.web3_holders.value) if w3_fresh and snap.web3_holders else None
    w3_val = w3_raw if (w3_raw is not None and w3_raw > 0) else None

    al_fresh, al_err = _is_prov_fresh(snap.alpha_holders, snap_ts, cfg.max_data_age_sec)
    al_raw = to_nonneg_int(snap.alpha_holders.value) if al_fresh and snap.alpha_holders else None
    al_val = al_raw if (al_raw is not None and al_raw > 0) else None

    if w3_val is not None and al_val is not None:
        try:
            div_ratio = float(max(w3_val, al_val)) / float(min(w3_val, al_val))
        except OverflowError:
            div_ratio = float("inf")
        if not math.isfinite(div_ratio) or div_ratio > 5.0:
            risk_flags.append("CONCENTRATION_HOLDER_COUNT_DIVERGENCE")
            missing_evidence.append("holder_count_depth")
            signals.append(ConcentrationSignal(
                check_name="holder_count_depth",
                level="UNKNOWN",
                source=f"{snap.web3_holders.source} vs {snap.alpha_holders.source}",
                fetched_at_utc=snap.web3_holders.fetched_at_utc,
                observed_value={"web3_holders": w3_val, "alpha_holders": al_val, "divergence_ratio": round(div_ratio, 3) if math.isfinite(div_ratio) else None},
                threshold={"max_divergence_ratio": 5.0, "high_lt": cfg.min_holders_high_risk, "medium_lt": cfg.min_holders_medium_risk},
                reason=f"holder_count_divergence_ratio={div_ratio:.2f} > 5.0",
                confidence="UNKNOWN",
            ))
            chosen_holders = None
            holder_already_emitted = True
        else:
            chosen_holders = w3_val
            chosen_src = snap.web3_holders.source
            chosen_ts = snap.web3_holders.fetched_at_utc
            holder_already_emitted = False
    elif w3_val is not None:
        chosen_holders = w3_val
        chosen_src = snap.web3_holders.source
        chosen_ts = snap.web3_holders.fetched_at_utc
        holder_already_emitted = False
    elif al_val is not None:
        chosen_holders = al_val
        chosen_src = snap.alpha_holders.source
        chosen_ts = snap.alpha_holders.fetched_at_utc
        holder_already_emitted = False
    else:
        chosen_holders = None
        holder_already_emitted = False

    if not holder_already_emitted:
        if chosen_holders is not None:
            if chosen_holders < cfg.min_holders_high_risk:
                lvl = "HIGH_RISK"
                risk_flags.append("CONCENTRATION_THIN_HOLDERS_HIGH")
                reason = f"holder count {chosen_holders} < {cfg.min_holders_high_risk} high-risk floor"
            elif chosen_holders < cfg.min_holders_medium_risk:
                lvl = "MEDIUM_RISK"
                risk_flags.append("CONCENTRATION_THIN_HOLDERS_MEDIUM")
                reason = f"holder count {chosen_holders} < {cfg.min_holders_medium_risk} medium-risk floor"
            else:
                lvl = "LOW_RISK"
                reason = f"holder count {chosen_holders} >= {cfg.min_holders_medium_risk}"
            signals.append(ConcentrationSignal(
                check_name="holder_count_depth",
                level=lvl,
                source=chosen_src,
                fetched_at_utc=chosen_ts,
                observed_value={"holders": chosen_holders, "web3_holders": w3_val, "alpha_holders": al_val},
                threshold={"high_lt": cfg.min_holders_high_risk, "medium_lt": cfg.min_holders_medium_risk},
                reason=reason,
                confidence="HIGH",
            ))
        else:
            missing_evidence.append("holder_count_depth")
            why = w3_err if not w3_fresh else (al_err if not al_fresh else "zero_or_invalid_holder_count")
            signals.append(ConcentrationSignal(
                check_name="holder_count_depth",
                level="UNKNOWN",
                source=snap.web3_holders.source if snap.web3_holders else "binance_web3.holders",
                fetched_at_utc=snap.web3_holders.fetched_at_utc if snap.web3_holders else snap.fetched_at_utc,
                observed_value=None,
                threshold={"high_lt": cfg.min_holders_high_risk, "medium_lt": cfg.min_holders_medium_risk},
                reason=why or "missing_holder_count",
                confidence="UNKNOWN",
            ))

    # Check 2: Dev / Creator holding percentage (requires independent goplus_fetched_at_utc for GoPlus fallback)
    dev_fresh, dev_err = _is_prov_fresh(snap.web3_dev_holding_pct, snap_ts, cfg.max_data_age_sec)
    dev_v = to_float(snap.web3_dev_holding_pct.value) if dev_fresh and snap.web3_dev_holding_pct else None
    dev_valid = dev_v is not None and math.isfinite(dev_v) and 0.0 <= dev_v <= 100.0

    gp_fresh, gp_err = _is_goplus_fresh(snap, snap_ts, cfg.max_data_age_sec)
    gp_creator_pct: Optional[float] = None
    if not dev_valid and gp_fresh and isinstance(snap.goplus_raw, dict):
        raw_cp = to_float(snap.goplus_raw.get("creator_percent"))
        if raw_cp is not None and math.isfinite(raw_cp) and 0.0 <= raw_cp <= 1.0:
            gp_creator_pct = raw_cp * 100.0

    if dev_valid and dev_v is not None:
        pct_val = dev_v
        pct_src = snap.web3_dev_holding_pct.source
        pct_ts = snap.web3_dev_holding_pct.fetched_at_utc
    elif gp_creator_pct is not None and math.isfinite(gp_creator_pct):
        pct_val = gp_creator_pct
        pct_src = "goplus.creator_percent"
        pct_ts = snap.goplus_fetched_at_utc
    else:
        pct_val = None
        pct_src = snap.web3_dev_holding_pct.source if snap.web3_dev_holding_pct else "binance_web3.devHoldingPercent"
        pct_ts = snap.web3_dev_holding_pct.fetched_at_utc if snap.web3_dev_holding_pct else snap.goplus_fetched_at_utc

    if pct_val is not None:
        if pct_val >= cfg.high_dev_holding_pct:
            lvl = "HIGH_RISK"
            risk_flags.append("CONCENTRATION_HIGH_DEV_HOLDING")
            reason = f"dev/creator holding {pct_val:.2f}% >= {cfg.high_dev_holding_pct}%"
        elif pct_val >= cfg.medium_dev_holding_pct:
            lvl = "MEDIUM_RISK"
            risk_flags.append("CONCENTRATION_ELEVATED_DEV_HOLDING")
            reason = f"dev/creator holding {pct_val:.2f}% >= {cfg.medium_dev_holding_pct}%"
        else:
            lvl = "LOW_RISK"
            reason = f"dev/creator holding {pct_val:.2f}% within normal range"
        signals.append(ConcentrationSignal(
            check_name="dev_holding_pct",
            level=lvl,
            source=pct_src,
            fetched_at_utc=pct_ts,
            observed_value=round(pct_val, 4),
            threshold={"medium": cfg.medium_dev_holding_pct, "high": cfg.high_dev_holding_pct},
            reason=reason,
            confidence="HIGH",
        ))
    else:
        missing_evidence.append("dev_holding_pct")
        reason = dev_err if not dev_fresh else (gp_err if not gp_fresh else "invalid_or_missing_dev_creator_pct")
        signals.append(ConcentrationSignal(
            check_name="dev_holding_pct",
            level="UNKNOWN",
            source=pct_src,
            fetched_at_utc=pct_ts,
            observed_value=None,
            threshold={"medium": cfg.medium_dev_holding_pct, "high": cfg.high_dev_holding_pct},
            reason=reason or "missing_dev_holding_pct",
            confidence="UNKNOWN",
        ))

    # Check 3: Top-10 unlocked EOA holder concentration (full validation, dedup, descending sort)
    gp_holders = snap.goplus_raw.get("holders") if isinstance(snap.goplus_raw, dict) else None
    if not gp_fresh:
        missing_evidence.append("top_holders_concentration")
        signals.append(ConcentrationSignal(
            check_name="top_holders_concentration",
            level="UNKNOWN",
            source="goplus.holders",
            fetched_at_utc=snap.goplus_fetched_at_utc,
            observed_value=None,
            threshold={"medium": cfg.medium_top10_unlocked_pct, "high": cfg.high_top10_unlocked_pct},
            reason=gp_err or "unverified_goplus_timestamp",
            confidence="UNKNOWN",
        ))
    elif not isinstance(gp_holders, list) or len(gp_holders) == 0:
        missing_evidence.append("top_holders_concentration")
        signals.append(ConcentrationSignal(
            check_name="top_holders_concentration",
            level="UNKNOWN",
            source="goplus.holders",
            fetched_at_utc=snap.goplus_fetched_at_utc,
            observed_value=None,
            threshold={"medium": cfg.medium_top10_unlocked_pct, "high": cfg.high_top10_unlocked_pct},
            reason="missing_goplus_holders_list",
            confidence="UNKNOWN",
        ))
    else:
        parsed_holders: List[Dict[str, Any]] = []
        seen_addrs = set()
        parse_err: Optional[str] = None

        for entry in gp_holders:
            if not isinstance(entry, dict):
                parse_err = "invalid_goplus_holder_entry_type"
                break
            norm_addr = _normalize_holder_address(_extract_holder_address(entry, snap.chain_family), snap.chain_family)
            if norm_addr is None:
                parse_err = "invalid_goplus_holder_address"
                break
            if norm_addr in seen_addrs:
                parse_err = "duplicate_goplus_holder_address"
                break
            seen_addrs.add(norm_addr)

            p = to_float(entry.get("percent"))
            if p is None or not math.isfinite(p) or p < 0.0 or p > 1.0:
                parse_err = "invalid_goplus_holder_percent"
                break
            pct = p * 100.0
            excluded, excl_reason = _classify_holder(entry)
            parsed_holders.append({
                "address": norm_addr,
                "pct": pct,
                "excluded": excluded,
                "excl_reason": excl_reason,
            })

        if parse_err is not None:
            missing_evidence.append("top_holders_concentration")
            signals.append(ConcentrationSignal(
                check_name="top_holders_concentration",
                level="UNKNOWN",
                source="goplus.holders",
                fetched_at_utc=snap.goplus_fetched_at_utc,
                observed_value=None,
                threshold={"medium": cfg.medium_top10_unlocked_pct, "high": cfg.high_top10_unlocked_pct},
                reason=parse_err,
                confidence="UNKNOWN",
            ))
        else:
            sorted_all = sorted(parsed_holders, key=lambda item: item["pct"], reverse=True)
            raw_top10 = sorted_all[:10]
            raw_top10_pct = sum(item["pct"] for item in raw_top10)

            sorted_eoa = [item for item in sorted_all if not item["excluded"]]
            eoa_top10 = sorted_eoa[:10]
            unlocked_eoa_top10_pct = sum(item["pct"] for item in eoa_top10)

            excluded_locked = sum(1 for item in sorted_all if item["excl_reason"] == "locked")
            excluded_contract = sum(1 for item in sorted_all if item["excl_reason"] == "contract")
            excluded_tag = sum(1 for item in sorted_all if item["excl_reason"] == "exchange_or_burn_tag")

            if not (math.isfinite(raw_top10_pct) and math.isfinite(unlocked_eoa_top10_pct)) or raw_top10_pct > 105.0:
                missing_evidence.append("top_holders_concentration")
                signals.append(ConcentrationSignal(
                    check_name="top_holders_concentration",
                    level="UNKNOWN",
                    source="goplus.holders",
                    fetched_at_utc=snap.goplus_fetched_at_utc,
                    observed_value=None,
                    threshold={"medium": cfg.medium_top10_unlocked_pct, "high": cfg.high_top10_unlocked_pct},
                    reason="invalid_goplus_top10_sum_overflow",
                    confidence="UNKNOWN",
                ))
            else:
                if unlocked_eoa_top10_pct >= cfg.high_top10_unlocked_pct:
                    lvl = "HIGH_RISK"
                    risk_flags.append("CONCENTRATION_HIGH_TOP10_EOA")
                    reason = f"top10 unlocked EOA concentration {unlocked_eoa_top10_pct:.2f}% >= {cfg.high_top10_unlocked_pct}%"
                elif unlocked_eoa_top10_pct >= cfg.medium_top10_unlocked_pct:
                    lvl = "MEDIUM_RISK"
                    risk_flags.append("CONCENTRATION_ELEVATED_TOP10_EOA")
                    reason = f"top10 unlocked EOA concentration {unlocked_eoa_top10_pct:.2f}% >= {cfg.medium_top10_unlocked_pct}%"
                else:
                    lvl = "LOW_RISK"
                    reason = (
                        f"top10 unlocked EOA concentration {unlocked_eoa_top10_pct:.2f}% within range "
                        f"(total_validated={len(sorted_all)}, excluded_locked={excluded_locked}, "
                        f"excluded_contract={excluded_contract}, excluded_tag={excluded_tag})"
                    )
                signals.append(ConcentrationSignal(
                    check_name="top_holders_concentration",
                    level=lvl,
                    source="goplus.holders",
                    fetched_at_utc=snap.goplus_fetched_at_utc,
                    observed_value={
                        "unlocked_eoa_top10_pct": round(unlocked_eoa_top10_pct, 4),
                        "raw_top10_pct": round(raw_top10_pct, 4),
                        "total_holders_evaluated": len(sorted_all),
                        "eoa_top10_count": len(eoa_top10),
                        "excluded_locked": excluded_locked,
                        "excluded_contract": excluded_contract,
                        "excluded_exchange_or_burn": excluded_tag,
                    },
                    threshold={"medium": cfg.medium_top10_unlocked_pct, "high": cfg.high_top10_unlocked_pct},
                    reason=reason,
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

    return ConcentrationAssessment(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        overall_level=overall,
        check_coverage_pct=cov_pct,
        risk_flags=risk_flags,
        missing_evidence=missing_evidence,
        signals=signals,
        config_status=cfg.config_status,
        config_version=cfg.config_version,
        config_hash=cfg.config_hash(),
    )
