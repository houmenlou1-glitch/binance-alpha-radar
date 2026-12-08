from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from .models import ScoreBreakdown, TokenSnapshot
from .risk_rug import UnifiedRiskAssessment

ALLOWED_CONFIG_STATUSES = ("INITIAL_UNBACKTESTED_BASELINE", "BACKTEST_VERIFIED")
MAX_FUTURE_CLOCK_SKEW_SEC = 60
WXPUSHER_SEND_URL = "https://wxpusher.zjiecode.com/api/send/message"


@dataclass
class AlertConfig:
    """
    Step 2.4 Alerting, State Persistence, Cooldown & WxPusher Configuration.
    Does NOT alter any frozen Step 2.1/2.2, 2.3-A, 2.3-B, or 2.3-C logic/thresholds.
    """
    config_status: str = "INITIAL_UNBACKTESTED_BASELINE"
    config_version: str = "2.4-1.0"
    max_snapshot_age_sec: int = 900
    cooldown_sec_level1: int = 21_600  # 6h
    cooldown_sec_level2: int = 10_800  # 3h
    cooldown_sec_level3: int = 3_600   # 1h
    min_level1_opportunity_score: float = 0.0
    min_level1_data_confidence: float = 60.0
    wxpusher_timeout_sec: int = 10

    def __post_init__(self) -> None:
        if (
            not isinstance(self.config_version, str)
            or not self.config_version.strip()
            or self.config_version != self.config_version.strip()
        ):
            raise ValueError(f"config_version must be a trimmed non-empty string, got {self.config_version!r}")
        if not isinstance(self.config_status, str) or self.config_status not in ALLOWED_CONFIG_STATUSES:
            raise ValueError(f"config_status must be one of {ALLOWED_CONFIG_STATUSES}, got {self.config_status!r}")
        for name, val in (
            ("max_snapshot_age_sec", self.max_snapshot_age_sec),
            ("cooldown_sec_level1", self.cooldown_sec_level1),
            ("cooldown_sec_level2", self.cooldown_sec_level2),
            ("cooldown_sec_level3", self.cooldown_sec_level3),
            ("wxpusher_timeout_sec", self.wxpusher_timeout_sec),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        for name, val in (
            ("min_level1_opportunity_score", self.min_level1_opportunity_score),
            ("min_level1_data_confidence", self.min_level1_data_confidence),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= float(val) <= 100.0):
                raise ValueError(f"{name} must be a finite number in [0, 100], got {val!r}")

    def config_hash(self) -> str:
        payload = {
            "config_status": self.config_status,
            "config_version": self.config_version,
            "max_snapshot_age_sec": self.max_snapshot_age_sec,
            "cooldown_sec_level1": self.cooldown_sec_level1,
            "cooldown_sec_level2": self.cooldown_sec_level2,
            "cooldown_sec_level3": self.cooldown_sec_level3,
            "min_level1_opportunity_score": self.min_level1_opportunity_score,
            "min_level1_data_confidence": self.min_level1_data_confidence,
            "wxpusher_timeout_sec": self.wxpusher_timeout_sec,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class AlertDecision:
    alpha_id: str
    symbol: str
    chain_family: str
    tier: int  # 0=NONE, 1=LEVEL_1, 2=LEVEL_2, 3=LEVEL_3
    tier_label: str
    should_send: bool
    transition: str  # NEW | ESCALATED | CHANGED | SUPPRESSED_COOLDOWN | SUPPRESSED_DUPLICATE_BATCH | SUPPRESSED_UNKNOWN | SUPPRESSED_STALE | SUPPRESSED_SCORE_THRESHOLD
    reason: str
    event_fingerprint: str
    risk_level: str
    hard_reject: bool
    risk_flags: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)


@dataclass
class AlertAuditRecord:
    batch_id: str
    alpha_id: str
    symbol: str
    chain_family: str
    evaluated_at_utc: str
    tier: int
    tier_label: str
    transition: str
    should_send: bool
    push_attempted: bool
    push_success: Optional[bool]
    push_status: str
    reason: str
    event_fingerprint: str
    risk_level: str
    hard_reject: bool
    risk_flags: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)


def _parse_utc_ts(ts_str: Optional[str]) -> Optional[float]:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        return datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _tier_label(tier: int) -> str:
    return {
        3: "LEVEL_3_CRITICAL",
        2: "LEVEL_2_IMPORTANT",
        1: "LEVEL_1_NOTICE",
    }.get(tier, "NO_ALERT")


def _cooldown_for_tier(tier: int, cfg: AlertConfig) -> int:
    if tier >= 3:
        return cfg.cooldown_sec_level3
    if tier == 2:
        return cfg.cooldown_sec_level2
    if tier == 1:
        return cfg.cooldown_sec_level1
    return cfg.cooldown_sec_level1


def _build_event_fingerprint(unified: UnifiedRiskAssessment, tier: int) -> str:
    payload = {
        "alpha_id": unified.alpha_id,
        "tier": tier,
        "overall_level": unified.overall_level,
        "hard_reject": unified.hard_reject,
        "risk_flags": sorted(unified.risk_flags),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def classify_alert_tier(
    snap: TokenSnapshot,
    unified: UnifiedRiskAssessment,
    score: Optional[ScoreBreakdown] = None,
    config: Optional[AlertConfig] = None,
    now_utc: Optional[str] = None,
) -> Tuple[int, str, str]:
    """
    Classifies an alert into:
      - 3 (LEVEL_3_CRITICAL): hard_reject or HIGH_RISK
      - 2 (LEVEL_2_IMPORTANT): MEDIUM_RISK
      - 1 (LEVEL_1_NOTICE): LOW_RISK (with sufficient confidence/score when provided)
      - 0 (NO_ALERT): stale/invalid snapshot or UNKNOWN risk
    Returns (tier, transition_hint, reason).
    """
    cfg = config or AlertConfig()
    eval_ts = _parse_utc_ts(now_utc) if now_utc is not None else datetime.now(timezone.utc).timestamp()
    snap_ts = _parse_utc_ts(snap.fetched_at_utc)
    if eval_ts is None or snap_ts is None:
        return 0, "SUPPRESSED_STALE", "missing_or_invalid_timestamp"

    delta = snap_ts - eval_ts
    if delta > MAX_FUTURE_CLOCK_SKEW_SEC:
        return 0, "SUPPRESSED_STALE", "future_snapshot_timestamp"
    if delta < -cfg.max_snapshot_age_sec:
        return 0, "SUPPRESSED_STALE", "stale_snapshot_timestamp"

    if unified.overall_level == "UNKNOWN":
        return 0, "SUPPRESSED_UNKNOWN", "risk_unknown_data_insufficient"

    if unified.hard_reject or unified.overall_level == "HIGH_RISK":
        return 3, "TRIGGERED", "hard_reject_or_high_risk"

    if unified.overall_level == "MEDIUM_RISK":
        return 2, "TRIGGERED", "medium_risk_detected"

    if unified.overall_level == "LOW_RISK":
        if score is not None:
            if score.data_confidence < cfg.min_level1_data_confidence:
                return 0, "SUPPRESSED_SCORE_THRESHOLD", "low_data_confidence_for_level1"
            if score.opportunity_score is None or score.opportunity_score < cfg.min_level1_opportunity_score:
                return 0, "SUPPRESSED_SCORE_THRESHOLD", "below_min_level1_opportunity_score"
        return 1, "TRIGGERED", "low_risk_attention_notice"

    return 0, "SUPPRESSED_UNKNOWN", f"unexpected_level={unified.overall_level}"


def load_alert_state(state_path: str) -> Dict[str, Any]:
    """
    Loads persisted alert state from JSON. Returns clean empty structure if file does not exist.
    Raises ValueError on corrupted JSON so failures are explicit rather than silently reset.
    """
    if not os.path.exists(state_path):
        return {
            "schema_version": "2.4-1.0",
            "updated_at_utc": None,
            "tokens": {},
            "recent_batches": [],
        }
    with open(state_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("tokens"), dict):
        raise ValueError("Invalid alert state file structure")
    data.setdefault("schema_version", "2.4-1.0")
    data.setdefault("updated_at_utc", None)
    data.setdefault("recent_batches", [])
    return data


def save_alert_state(state_path: str, state: Dict[str, Any]) -> None:
    """
    Atomically writes alert state JSON to disk via temp file + os.replace.
    """
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".alert_state_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, state_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def format_wxpusher_message(
    snap: TokenSnapshot,
    unified: UnifiedRiskAssessment,
    decision: AlertDecision,
    batch_id: str,
    score: Optional[ScoreBreakdown] = None,
) -> Tuple[str, str]:
    """
    Formats a concise, mobile-friendly WxPusher Markdown message and summary.
    Never includes secrets, private keys, or wallet credentials.
    """
    badge = {
        3: "🔴 三级严重告警",
        2: "🟠 二级重要风险变化",
        1: "🔵 一级关注提示",
    }.get(decision.tier, "⚪ 状态通知")

    summary = f"{badge} | {snap.symbol} ({snap.chain_family}) | {unified.overall_level}"
    wash_lv = unified.wash.overall_level if unified.wash else "N/A"
    conc_lv = unified.concentration.overall_level if unified.concentration else "N/A"
    rug_lv = unified.rug.overall_level if unified.rug else "N/A"
    opp = f"{score.opportunity_score:.1f}" if (score and score.opportunity_score is not None) else "N/A"
    conf = f"{score.data_confidence:.1f}%" if score else f"{unified.overall_check_coverage_pct:.1f}%"

    lines = [
        f"### {badge}: {snap.symbol} ({snap.chain_family})",
        f"- **状态变化**: `{decision.transition}` (`{decision.reason}`)",
        f"- **综合风险**: `{unified.overall_level}` | **Hard Reject**: `{unified.hard_reject}`",
        f"- **分项风险**: 洗盘 `{wash_lv}` | 集中度 `{conc_lv}` | 跑路 `{rug_lv}`",
        f"- **机会分 / 数据可信度**: `{opp}` / `{conf}`",
        f"- **风险标记**: `{', '.join(unified.risk_flags) if unified.risk_flags else '无'}`",
        f"- **缺失证据**: `{', '.join(unified.missing_evidence) if unified.missing_evidence else '无'}`",
        f"- **批次 / 采集时间**: `{batch_id}` | `{snap.fetched_at_utc}`",
        "> 注：当前阈值处于 `INITIAL_UNBACKTESTED_BASELINE`（未回测阶段），仅供只读风控参考，不构成投资建议。",
    ]
    return summary, "\n".join(lines)


def send_wxpusher_alert(
    *,
    app_token: str,
    uids: List[str],
    summary: str,
    content: str,
    timeout_sec: int = 10,
    transport: Optional[Callable[..., Any]] = None,
) -> Tuple[bool, str]:
    """
    Sends a read-only alert notification via WxPusher.
    Never logs or returns app_token or uids.
    """
    if not isinstance(app_token, str) or not app_token.strip():
        return False, "MISSING_WXPUSHER_TOKEN"
    clean_uids = [u.strip() for u in uids if isinstance(u, str) and u.strip()]
    if not clean_uids:
        return False, "MISSING_WXPUSHER_UIDS"

    payload = {
        "appToken": app_token.strip(),
        "content": content,
        "summary": summary[:100],
        "contentType": 3,
        "uids": clean_uids,
    }
    post_fn = transport or requests.post
    try:
        resp = post_fn(WXPUSHER_SEND_URL, json=payload, timeout=timeout_sec)
        sc = getattr(resp, "status_code", None)
        if sc != 200:
            return False, f"HTTP_{sc}"
        body = resp.json()
        if isinstance(body, dict) and body.get("code") == 1000:
            return True, "OK"
        code = body.get("code") if isinstance(body, dict) else "INVALID_JSON"
        return False, f"WXPUSHER_CODE_{code}"
    except Exception as exc:
        return False, f"EXCEPTION_{type(exc).__name__}"


def evaluate_alert_decision(
    snap: TokenSnapshot,
    unified: UnifiedRiskAssessment,
    state: Dict[str, Any],
    *,
    batch_id: str,
    score: Optional[ScoreBreakdown] = None,
    config: Optional[AlertConfig] = None,
    now_utc: Optional[str] = None,
) -> AlertDecision:
    cfg = config or AlertConfig()
    eval_ts_str = now_utc or _utc_now_str()
    eval_ts = _parse_utc_ts(eval_ts_str)

    tier, hint, reason = classify_alert_tier(
        snap,
        unified,
        score=score,
        config=cfg,
        now_utc=eval_ts_str,
    )
    fp = _build_event_fingerprint(unified, tier)
    prev = state.get("tokens", {}).get(snap.alpha_id)

    if tier == 0:
        return AlertDecision(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            tier=0,
            tier_label="NO_ALERT",
            should_send=False,
            transition=hint,
            reason=reason,
            event_fingerprint=fp,
            risk_level=unified.overall_level,
            hard_reject=unified.hard_reject,
            risk_flags=list(unified.risk_flags),
            missing_evidence=list(unified.missing_evidence),
        )

    if isinstance(prev, dict) and prev.get("last_batch_id") == batch_id and prev.get("last_push_status") == "OK":
        return AlertDecision(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            tier=tier,
            tier_label=_tier_label(tier),
            should_send=False,
            transition="SUPPRESSED_DUPLICATE_BATCH",
            reason=f"batch_id={batch_id}_already_dispatched",
            event_fingerprint=fp,
            risk_level=unified.overall_level,
            hard_reject=unified.hard_reject,
            risk_flags=list(unified.risk_flags),
            missing_evidence=list(unified.missing_evidence),
        )

    if not isinstance(prev, dict) or not prev.get("last_sent_at_utc"):
        return AlertDecision(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            tier=tier,
            tier_label=_tier_label(tier),
            should_send=True,
            transition="NEW",
            reason=reason,
            event_fingerprint=fp,
            risk_level=unified.overall_level,
            hard_reject=unified.hard_reject,
            risk_flags=list(unified.risk_flags),
            missing_evidence=list(unified.missing_evidence),
        )

    prev_tier = int(prev.get("last_alert_tier", 0))
    if tier > prev_tier:
        return AlertDecision(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            tier=tier,
            tier_label=_tier_label(tier),
            should_send=True,
            transition="ESCALATED",
            reason=f"tier_escalated_{prev_tier}_to_{tier}",
            event_fingerprint=fp,
            risk_level=unified.overall_level,
            hard_reject=unified.hard_reject,
            risk_flags=list(unified.risk_flags),
            missing_evidence=list(unified.missing_evidence),
        )

    prev_sent_ts = _parse_utc_ts(prev.get("last_sent_at_utc"))
    cooldown_sec = _cooldown_for_tier(tier, cfg)
    in_cooldown = (
        eval_ts is not None
        and prev_sent_ts is not None
        and (eval_ts - prev_sent_ts) < cooldown_sec
    )
    same_fp = prev.get("last_event_fingerprint") == fp

    if in_cooldown and same_fp:
        return AlertDecision(
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            tier=tier,
            tier_label=_tier_label(tier),
            should_send=False,
            transition="SUPPRESSED_COOLDOWN",
            reason=f"within_cooldown_{cooldown_sec}s_same_event",
            event_fingerprint=fp,
            risk_level=unified.overall_level,
            hard_reject=unified.hard_reject,
            risk_flags=list(unified.risk_flags),
            missing_evidence=list(unified.missing_evidence),
        )

    if not same_fp:
        transition = "CHANGED"
        chg_reason = f"risk_event_changed_{reason}"
    else:
        transition = "COOLDOWN_EXPIRED_REMINDER"
        chg_reason = f"cooldown_expired_{cooldown_sec}s"

    return AlertDecision(
        alpha_id=snap.alpha_id,
        symbol=snap.symbol,
        chain_family=snap.chain_family,
        tier=tier,
        tier_label=_tier_label(tier),
        should_send=True,
        transition=transition,
        reason=chg_reason,
        event_fingerprint=fp,
        risk_level=unified.overall_level,
        hard_reject=unified.hard_reject,
        risk_flags=list(unified.risk_flags),
        missing_evidence=list(unified.missing_evidence),
    )


def process_alerts_batch(
    items: List[Tuple[TokenSnapshot, UnifiedRiskAssessment, Optional[ScoreBreakdown]]],
    *,
    state_path: str,
    batch_id: str,
    config: Optional[AlertConfig] = None,
    now_utc: Optional[str] = None,
    app_token: Optional[str] = None,
    uids: Optional[List[str]] = None,
    dry_run: bool = False,
    transport: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a batch of (snapshot, unified_risk, optional_score), persists state atomically,
    dispatches WxPusher alerts (unless dry_run=True), and returns an auditable batch summary.
    """
    cfg = config or AlertConfig()
    eval_now = now_utc or _utc_now_str()
    state = load_alert_state(state_path)
    tokens_state: Dict[str, Any] = state.setdefault("tokens", {})

    audit_records: List[AlertAuditRecord] = []
    sent_count = 0
    suppressed_count = 0
    failed_count = 0

    for snap, unified, score in items:
        decision = evaluate_alert_decision(
            snap,
            unified,
            state,
            batch_id=batch_id,
            score=score,
            config=cfg,
            now_utc=eval_now,
        )

        push_attempted = False
        push_success: Optional[bool] = None
        push_status = "NOT_DISPATCHED"

        prev_entry = tokens_state.get(snap.alpha_id, {})
        if not isinstance(prev_entry, dict):
            prev_entry = {}

        if decision.should_send:
            if dry_run:
                push_status = "DRY_RUN_READY"
                sent_count += 1
            else:
                push_attempted = True
                summary, content = format_wxpusher_message(snap, unified, decision, batch_id, score=score)
                ok, status_msg = send_wxpusher_alert(
                    app_token=app_token or "",
                    uids=uids or [],
                    summary=summary,
                    content=content,
                    timeout_sec=cfg.wxpusher_timeout_sec,
                    transport=transport,
                )
                push_success = ok
                push_status = status_msg
                if ok:
                    sent_count += 1
                    tokens_state[snap.alpha_id] = {
                        "symbol": snap.symbol,
                        "chain_family": snap.chain_family,
                        "last_risk_level": unified.overall_level,
                        "last_alert_tier": decision.tier,
                        "last_risk_flags": list(unified.risk_flags),
                        "last_event_fingerprint": decision.event_fingerprint,
                        "last_sent_at_utc": eval_now,
                        "last_batch_id": batch_id,
                        "last_push_status": "OK",
                        "consecutive_push_failures": 0,
                        "last_seen_at_utc": eval_now,
                    }
                else:
                    failed_count += 1
                    # Preserve prior last_sent_at_utc & fingerprint so failed push is retried next run
                    tokens_state[snap.alpha_id] = {
                        **prev_entry,
                        "symbol": snap.symbol,
                        "chain_family": snap.chain_family,
                        "last_observed_risk_level": unified.overall_level,
                        "last_push_status": status_msg,
                        "consecutive_push_failures": int(prev_entry.get("consecutive_push_failures", 0)) + 1,
                        "last_seen_at_utc": eval_now,
                    }
        else:
            suppressed_count += 1
            tokens_state[snap.alpha_id] = {
                **prev_entry,
                "symbol": snap.symbol,
                "chain_family": snap.chain_family,
                "last_observed_risk_level": unified.overall_level,
                "last_seen_at_utc": eval_now,
            }

        audit_records.append(AlertAuditRecord(
            batch_id=batch_id,
            alpha_id=snap.alpha_id,
            symbol=snap.symbol,
            chain_family=snap.chain_family,
            evaluated_at_utc=eval_now,
            tier=decision.tier,
            tier_label=decision.tier_label,
            transition=decision.transition,
            should_send=decision.should_send,
            push_attempted=push_attempted,
            push_success=push_success,
            push_status=push_status,
            reason=decision.reason,
            event_fingerprint=decision.event_fingerprint,
            risk_level=decision.risk_level,
            hard_reject=decision.hard_reject,
            risk_flags=decision.risk_flags,
            missing_evidence=decision.missing_evidence,
        ))

    state["updated_at_utc"] = eval_now
    recent = state.get("recent_batches", [])
    if not isinstance(recent, list):
        recent = []
    recent.append({"batch_id": batch_id, "evaluated_at_utc": eval_now, "total": len(items), "sent": sent_count, "failed": failed_count})
    state["recent_batches"] = recent[-20:]
    save_alert_state(state_path, state)

    return {
        "batch_id": batch_id,
        "evaluated_at_utc": eval_now,
        "config_status": cfg.config_status,
        "config_version": cfg.config_version,
        "config_hash": cfg.config_hash(),
        "dry_run": dry_run,
        "total_tokens": len(items),
        "sent_count": sent_count,
        "suppressed_count": suppressed_count,
        "failed_count": failed_count,
        "audit_records": [asdict(r) for r in audit_records],
    }
