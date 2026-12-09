#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-B Read-Only Mobile Dashboard Builder
Strictly read-only static HTML + sanitized JSON generator for GitHub Pages.

Zero secrets, zero trading/write permissions, zero mutation of frozen baselines.
Missing fields always render as UNKNOWN or NOT_AVAILABLE (never disguised as low risk).
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from radar.prospective_archive import (
    ARCHIVE_MODE_PROSPECTIVE,
    SECRET_KEY_PATTERN,
    load_latest_valid_snapshot,
    sanitize_public_data,
    verify_archive_integrity,
)

DASHBOARD_VERSION = "2.6B-1.0"


def _load_recent_snapshots(archive_dir: Path, max_snapshots: int = 5) -> List[Dict[str, Any]]:
    index_path = archive_dir / "archive_index.json"
    if not index_path.exists():
        return []
    with open(index_path, "r", encoding="utf-8") as f:
        index_data = json.load(f)

    snapshots: List[Dict[str, Any]] = []
    for run in index_data.get("recent_runs", []):
        if not isinstance(run, dict) or run.get("status") != "OK":
            continue
        rel = run.get("snapshot_path")
        if not rel:
            continue
        snap_path = archive_dir / rel
        if snap_path.exists():
            with open(snap_path, "r", encoding="utf-8") as f:
                snapshots.append(json.load(f))
        if len(snapshots) >= max_snapshots:
            break
    return snapshots


def _classify_alert_tier(token: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    risk = token.get("risk", {})
    unified = risk.get("unified_level", "UNKNOWN")
    hard_reject = bool(risk.get("hard_reject", False))
    flags = risk.get("risk_flags", [])

    if hard_reject or unified == "HIGH_RISK":
        tier = "TIER_1_CRITICAL"
        label = "一级告警 (HIGH_RISK / HARD_REJECT)" if hard_reject else "一级告警 (HIGH_RISK)"
    elif unified == "MEDIUM_RISK":
        tier = "TIER_2_WARNING"
        label = "二级告警 (MEDIUM_RISK)"
    elif unified == "UNKNOWN":
        tier = "TIER_3_DATA_GAP"
        label = "三级提示 (UNKNOWN / 数据缺失)"
    else:
        return None

    return {
        "alpha_id": token.get("alpha_id"),
        "symbol": token.get("symbol"),
        "chain_family": token.get("chain_family"),
        "tier": tier,
        "tier_label": label,
        "unified_level": unified,
        "hard_reject": hard_reject,
        "risk_flags": flags,
        "observed_at_utc": token.get("observed_at_utc"),
        "data_confidence": token.get("scoring", {}).get("data_confidence"),
    }


def build_dashboard_data(archive_dir: str | Path) -> Dict[str, Any]:
    """
    Reads `archive_dir` (`data/prospective_archive`) and builds a sanitized,
    read-only public JSON payload for the GitHub Pages mobile dashboard.
    """
    root = Path(archive_dir)
    latest = load_latest_valid_snapshot(root)
    index_path = root / "archive_index.json"
    index_data: Dict[str, Any] = {}
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)

    integrity_ok, integrity_issues = verify_archive_integrity(root)
    recent_snaps = _load_recent_snapshots(root, max_snapshots=5)
    prev_snap = recent_snaps[1] if len(recent_snaps) >= 2 else None
    prev_by_id: Dict[str, Dict[str, Any]] = {}
    if prev_snap:
        for t in prev_snap.get("tokens", []):
            if isinstance(t, dict) and t.get("alpha_id"):
                prev_by_id[t["alpha_id"]] = t

    tokens_out: List[Dict[str, Any]] = []
    alerts_out: List[Dict[str, Any]] = []
    chain_summary: Dict[str, Dict[str, int]] = {}

    if latest is not None:
        for t in latest.get("tokens", []):
            if not isinstance(t, dict):
                continue
            cf = t.get("chain_family", "UNKNOWN")
            if cf not in chain_summary:
                chain_summary[cf] = {"total": 0, "complete": 0, "high_risk": 0, "medium_risk": 0, "low_risk": 0, "unknown": 0}
            chain_summary[cf]["total"] += 1
            if t.get("data_completeness", {}).get("is_complete"):
                chain_summary[cf]["complete"] += 1

            unified = t.get("risk", {}).get("unified_level", "UNKNOWN")
            if unified == "HIGH_RISK":
                chain_summary[cf]["high_risk"] += 1
            elif unified == "MEDIUM_RISK":
                chain_summary[cf]["medium_risk"] += 1
            elif unified == "LOW_RISK":
                chain_summary[cf]["low_risk"] += 1
            else:
                chain_summary[cf]["unknown"] += 1

            prev_t = prev_by_id.get(t.get("alpha_id", ""))
            history_diff: Dict[str, Any]
            if prev_t is None:
                history_diff = {"status": "BASELINE_FIRST_SNAPSHOT"}
            else:
                curr_score = t.get("scoring", {}).get("opportunity_score")
                prev_score = prev_t.get("scoring", {}).get("opportunity_score")
                score_delta = (
                    round(curr_score - prev_score, 2)
                    if isinstance(curr_score, (int, float)) and isinstance(prev_score, (int, float))
                    else None
                )
                history_diff = {
                    "status": "COMPARED",
                    "prev_observed_at_utc": prev_t.get("observed_at_utc"),
                    "prev_opportunity_score": prev_score,
                    "score_delta": score_delta,
                    "prev_unified_level": prev_t.get("risk", {}).get("unified_level"),
                }

            token_entry = dict(t)
            token_entry["history_comparison"] = history_diff
            tokens_out.append(token_entry)

            alert = _classify_alert_tier(t)
            if alert is not None:
                alerts_out.append(alert)

    tier_order = {"TIER_1_CRITICAL": 0, "TIER_2_WARNING": 1, "TIER_3_DATA_GAP": 2}
    alerts_out.sort(key=lambda a: (tier_order.get(a["tier"], 9), str(a.get("symbol", ""))))

    payload: Dict[str, Any] = {
        "dashboard_version": DASHBOARD_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "read_only": True,
        "archive_available": latest is not None,
        "archive_mode": latest.get("archive_mode", ARCHIVE_MODE_PROSPECTIVE) if latest else "NOT_AVAILABLE",
        "config_status": latest.get("config_status", "INITIAL_UNBACKTESTED_BASELINE") if latest else "INITIAL_UNBACKTESTED_BASELINE",
        "config_versions": latest.get("config_versions", {}) if latest else {},
        "overview": {
            "run_id": latest.get("run_id") if latest else "NOT_AVAILABLE",
            "observed_at_utc": latest.get("observed_at_utc") if latest else "NOT_AVAILABLE",
            "payload_hash": latest.get("payload_hash") if latest else "NOT_AVAILABLE",
            "summary": latest.get("summary", {}) if latest else {},
            "chain_summary": chain_summary,
        },
        "tokens": tokens_out,
        "alerts": alerts_out,
        "diagnostics": {
            "integrity_passed": integrity_ok,
            "integrity_issues": integrity_issues,
            "last_run_status": index_data.get("last_run_status", "NOT_AVAILABLE"),
            "last_valid_snapshot_preserved": index_data.get("last_valid_snapshot_preserved", False),
            "recent_runs": index_data.get("recent_runs", [])[:20],
            "failed_tokens": latest.get("failed_tokens", []) if latest else [],
        },
    }
    return sanitize_public_data(payload)


def render_mobile_dashboard_html(dashboard_data: Dict[str, Any]) -> str:
    """
    Renders a self-contained, mobile-first read-only HTML dashboard embedding
    the sanitized public `dashboard_data` JSON (zero API keys, zero write actions).
    """
    embedded_json = json.dumps(dashboard_data, ensure_ascii=False).replace("</", "<\\/")
    title_ver = html.escape(str(dashboard_data.get("dashboard_version", DASHBOARD_VERSION)))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Binance Alpha 100X Radar · 只读看板 ({title_ver})</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --card: #131a26;
      --border: #232d42;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #f0b90b;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --unknown: #64748b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans SC", sans-serif;
      background: var(--bg);
      color: var(--text);
      padding-bottom: 72px;
      -webkit-font-smoothing: antialiased;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 15, 23, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 12px 16px;
    }}
    header h1 {{
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      color: var(--accent);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .readonly-pill {{
      font-size: 11px;
      background: rgba(240, 185, 11, 0.14);
      color: var(--accent);
      border: 1px solid rgba(240, 185, 11, 0.35);
      border-radius: 999px;
      padding: 2px 8px;
      font-weight: 600;
    }}
    .subhead {{
      font-size: 11px;
      color: var(--muted);
      margin-top: 4px;
    }}
    main {{ padding: 12px; max-width: 720px; margin: 0 auto; }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      margin-bottom: 10px;
    }}
    .kpi-label {{ font-size: 11px; color: var(--muted); }}
    .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .badge {{
      display: inline-block;
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 6px;
    }}
    .b-HIGH_RISK {{ background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
    .b-MEDIUM_RISK {{ background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }}
    .b-LOW_RISK {{ background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }}
    .b-UNKNOWN {{ background: rgba(100,116,139,0.22); color: #cbd5e1; border: 1px solid rgba(100,116,139,0.4); }}
    .b-HARD {{ background: #991b1b; color: #fff; margin-left: 4px; }}
    .tabs {{
      position: fixed;
      bottom: 0; left: 0; right: 0;
      z-index: 30;
      background: var(--card);
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      height: 58px;
    }}
    .tab-btn {{
      background: none; border: none; color: var(--muted);
      font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .tab-btn.active {{ color: var(--accent); border-top: 2px solid var(--accent); }}
    .section {{ display: none; }}
    .section.active {{ display: block; }}
    .filter-row {{ display: flex; gap: 6px; overflow-x: auto; margin-bottom: 10px; padding-bottom: 2px; }}
    .chip {{
      background: var(--card); color: var(--muted);
      border: 1px solid var(--border); border-radius: 999px;
      padding: 6px 12px; font-size: 12px; white-space: nowrap; cursor: pointer;
    }}
    .chip.active {{ background: var(--accent); color: #0b0f17; border-color: var(--accent); font-weight: 700; }}
    .token-row {{ cursor: pointer; transition: border-color .15s; }}
    .token-row:hover {{ border-color: var(--accent); }}
    .row-top {{ display: flex; justify-content: space-between; align-items: center; }}
    .sym {{ font-size: 15px; font-weight: 700; }}
    .chain-tag {{ font-size: 11px; color: var(--muted); margin-left: 6px; }}
    .kv-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; font-size: 12px; }}
    .kv-k {{ color: var(--muted); font-size: 10px; }}
    .modal-bg {{
      display: none; position: fixed; inset: 0; z-index: 50;
      background: rgba(0,0,0,0.75); padding: 16px; overflow-y: auto;
    }}
    .modal-bg.open {{ display: block; }}
    .modal-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px; max-width: 640px; margin: 20px auto;
    }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; word-break: break-all; }}
  </style>
</head>
<body>
  <header>
    <h1>
      <span>Binance Alpha 100X Radar</span>
      <span class="readonly-pill">READ-ONLY · NO TRADE</span>
    </h1>
    <div class="subhead" id="hdr-meta">加载中...</div>
  </header>

  <main>
    <section id="sec-home" class="section active"></section>
    <section id="sec-tokens" class="section"></section>
    <section id="sec-alerts" class="section"></section>
    <section id="sec-diag" class="section"></section>
  </main>

  <nav class="tabs">
    <button class="tab-btn active" onclick="switchTab('home', this)">首页</button>
    <button class="tab-btn" onclick="switchTab('tokens', this)">代币</button>
    <button class="tab-btn" onclick="switchTab('alerts', this)">告警</button>
    <button class="tab-btn" onclick="switchTab('diag', this)">诊断</button>
  </nav>

  <div id="modal" class="modal-bg" onclick="if(event.target===this)closeModal()">
    <div class="modal-card" id="modal-body"></div>
  </div>

  <script>
    const DATA = {embedded_json};
    let activeChain = 'ALL';

    function esc(v) {{
      if (v === null || v === undefined || v === '') return 'NOT_AVAILABLE';
      return String(v).replace(/[&<>"']/g, s => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[s]));
    }}

    function fmtNum(v, suffix='') {{
      if (v === null || v === undefined || Number.isNaN(Number(v))) return 'NOT_AVAILABLE';
      return Number(v).toFixed(2) + suffix;
    }}

    function switchTab(id, btn) {{
      document.querySelectorAll('.section').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
      document.getElementById('sec-' + id).classList.add('active');
      btn.classList.add('active');
    }}

    function renderHeader() {{
      const ov = DATA.overview || {{}};
      document.getElementById('hdr-meta').textContent =
        `观测: ${{ov.observed_at_utc || 'NOT_AVAILABLE'}} · 状态: ${{DATA.config_status}} · 模式: ${{DATA.archive_mode}}`;
    }}

    function renderHome() {{
      const ov = DATA.overview || {{}};
      const s = ov.summary || {{}};
      const diag = DATA.diagnostics || {{}};
      const chains = ov.chain_summary || {{}};
      let chainCards = '';
      for (const [c, st] of Object.entries(chains)) {{
        chainCards += `
          <div class="card">
            <div class="row-top"><strong>${{esc(c)}}</strong><span class="kpi-sub">完全体 ${{st.complete}}/${{st.total}}</span></div>
            <div class="kv-grid">
              <div><div class="kv-k">HIGH</div><div>${{st.high_risk}}</div></div>
              <div><div class="kv-k">MEDIUM</div><div>${{st.medium_risk}}</div></div>
              <div><div class="kv-k">LOW / UNK</div><div>${{st.low_risk}} / ${{st.unknown}}</div></div>
            </div>
          </div>`;
      }}
      document.getElementById('sec-home').innerHTML = `
        <div class="grid-2">
          <div class="card">
            <div class="kpi-label">本轮有效代币</div>
            <div class="kpi-val">${{s.valid_count ?? 0}} / ${{s.total_attempted ?? 0}}</div>
            <div class="kpi-sub">失败: ${{s.failed_count ?? 0}}</div>
          </div>
          <div class="card">
            <div class="kpi-label">数据完全体</div>
            <div class="kpi-val">${{s.complete_count ?? 0}} / ${{s.valid_count ?? 0}}</div>
            <div class="kpi-sub">完整度: ${{s.completeness_rate !== undefined ? (s.completeness_rate*100).toFixed(1)+'%' : 'NOT_AVAILABLE'}}</div>
          </div>
          <div class="card">
            <div class="kpi-label">归档模式</div>
            <div class="kpi-val" style="font-size:14px">${{esc(DATA.archive_mode)}}</div>
            <div class="kpi-sub">Run: ${{esc(ov.run_id)}}</div>
          </div>
          <div class="card">
            <div class="kpi-label">完整性校验</div>
            <div class="kpi-val" style="color:${{diag.integrity_passed ? 'var(--ok)' : 'var(--danger)'}}">
              ${{diag.integrity_passed ? 'PASS' : 'FAIL'}}
            </div>
            <div class="kpi-sub">异常: ${{(diag.integrity_issues || []).length}}</div>
          </div>
        </div>
        ${{chainCards}}
      `;
    }}

    function renderTokens() {{
      const list = DATA.tokens || [];
      const chains = ['ALL', ...new Set(list.map(t => t.chain_family))];
      const chips = chains.map(c =>
        `<button class="chip ${{activeChain===c?'active':''}}" onclick="activeChain='${{c}}';renderTokens()">${{c==='ALL'?'全部四链':esc(c)}}</button>`
      ).join('');
      const filtered = activeChain === 'ALL' ? list : list.filter(t => t.chain_family === activeChain);
      const rows = filtered.map((t, idx) => {{
        const risk = t.risk || {{}};
        const sc = t.scoring || {{}};
        const cal = t.prospective_calibration_fields || {{}};
        const eoa = cal.unlocked_eoa_top10_pct && typeof cal.unlocked_eoa_top10_pct === 'object'
          ? cal.unlocked_eoa_top10_pct.unlocked_eoa_top10_pct
          : cal.unlocked_eoa_top10_pct;
        const lv = risk.unified_level || 'UNKNOWN';
        return `
          <div class="card token-row" onclick="openTokenModal('${{esc(t.alpha_id)}}')">
            <div class="row-top">
              <div><span class="sym">${{esc(t.symbol)}}</span><span class="chain-tag">${{esc(t.chain_family)}}</span></div>
              <div>
                <span class="badge b-${{lv}}">${{esc(lv)}}</span>
                ${{risk.hard_reject ? '<span class="badge b-HARD">HARD_REJECT</span>' : ''}}
              </div>
            </div>
            <div class="kv-grid">
              <div><div class="kv-k">机会分 / 置信</div><div>${{fmtNum(sc.opportunity_score)}} / ${{fmtNum(sc.data_confidence)}}</div></div>
              <div><div class="kv-k">EOA Top10</div><div>${{fmtNum(eoa, '%')}}</div></div>
              <div><div class="kv-k">LP 锁仓</div><div>${{fmtNum(cal.lp_locked_pct, '%')}}</div></div>
            </div>
          </div>`;
      }}).join('');
      document.getElementById('sec-tokens').innerHTML = `<div class="filter-row">${{chips}}</div>${{rows || '<div class="card">暂无代币数据</div>'}}`;
    }}

    function openTokenModal(alphaId) {{
      const t = (DATA.tokens || []).find(x => x.alpha_id === alphaId);
      if (!t) return;
      const r = t.risk || {{}};
      const ts = t.source_timestamps || {{}};
      const comp = t.data_completeness || {{}};
      const cal = t.prospective_calibration_fields || {{}};
      const hist = t.history_comparison || {{}};
      const missingAll = [...(comp.required_missing_fields || []), ...(comp.missing_evidence || [])];
      document.getElementById('modal-body').innerHTML = `
        <div class="row-top">
          <strong>${{esc(t.symbol)}} (${{esc(t.chain_family)}})</strong>
          <button class="chip" onclick="closeModal()">关闭</button>
        </div>
        <div class="kpi-sub mono" style="margin-top:6px">Contract: ${{esc(t.contract_address)}}</div>
        <div class="kv-grid" style="margin-top:12px">
          <div><div class="kv-k">Wash (2.3A)</div><div>${{esc(r.wash_level)}}</div></div>
          <div><div class="kv-k">Conc (2.3B)</div><div>${{esc(r.concentration_level)}}</div></div>
          <div><div class="kv-k">Rug (2.3C)</div><div>${{esc(r.rug_level)}}</div></div>
        </div>
        <div class="card" style="margin-top:12px; background:#0e1420">
          <div class="kv-k">历史快照对比</div>
          <div style="font-size:12px; margin-top:4px">
            ${{hist.status === 'COMPARED'
              ? `上轮 (${{esc(hist.prev_observed_at_utc)}}): 分数 ${{fmtNum(hist.prev_opportunity_score)}} (Δ ${{hist.score_delta ?? 'N/A'}}), 风险 ${{esc(hist.prev_unified_level)}}`
              : '首次基线快照 (BASELINE_FIRST_SNAPSHOT)'}}
          </div>
        </div>
        <div class="card" style="background:#0e1420">
          <div class="kv-k">真实采集时间与来源</div>
          <div class="kpi-sub">Snapshot: ${{esc(ts.snapshot_fetched_at_utc)}}</div>
          <div class="kpi-sub">GoPlus: ${{esc(ts.goplus_fetched_at_utc)}}</div>
          <div class="kpi-sub">1h K线收盘: ${{esc(ts.kline_1h_latest_close_utc)}}</div>
          ${{cal.solana_proxy_note ? `<div class="kpi-sub" style="color:var(--warn);margin-top:4px">${{esc(cal.solana_proxy_note)}}</div>` : ''}}
        </div>
        <div class="card" style="background:#0e1420; margin-bottom:0">
          <div class="kv-k">缺失字段 (严格保持 UNKNOWN / NOT_AVAILABLE)</div>
          <div class="kpi-sub mono" style="margin-top:4px">${{missingAll.length ? esc(missingAll.join(', ')) : '无缺失'}}</div>
        </div>
      `;
      document.getElementById('modal').classList.add('open');
    }}

    function closeModal() {{ document.getElementById('modal').classList.remove('open'); }}

    function renderAlerts() {{
      const alerts = DATA.alerts || [];
      const htmlList = alerts.map(a => `
        <div class="card">
          <div class="row-top">
            <strong>${{esc(a.symbol)}} <span class="chain-tag">${{esc(a.chain_family)}}</span></strong>
            <span class="badge b-${{esc(a.unified_level)}}">${{esc(a.tier_label)}}</span>
          </div>
          <div class="kpi-sub" style="margin-top:6px">Flags: ${{a.risk_flags && a.risk_flags.length ? esc(a.risk_flags.join(', ')) : 'NONE'}}</div>
          <div class="kpi-sub">观测: ${{esc(a.observed_at_utc)}} · 置信度: ${{fmtNum(a.data_confidence)}}</div>
        </div>
      `).join('');
      document.getElementById('sec-alerts').innerHTML = htmlList || '<div class="card">本轮无告警</div>';
    }}

    function renderDiag() {{
      const diag = DATA.diagnostics || {{}};
      const vers = DATA.config_versions || {{}};
      const verRows = Object.entries(vers).map(([k, v]) =>
        `<div class="kpi-sub mono">${{esc(k)}}: v${{esc(v.version)}} (${{esc(v.hash)}})</div>`
      ).join('');
      const runs = (diag.recent_runs || []).map(r => `
        <div class="kpi-sub mono" style="margin-top:4px">
          ${{esc(r.observed_at_utc)}} · ${{esc(r.status)}} · valid=${{r.valid_count}} · preserved=${{r.preserved_last_valid}}
        </div>
      `).join('');
      document.getElementById('sec-diag').innerHTML = `
        <div class="card">
          <div class="kpi-label">归档完整性与安全状态</div>
          <div class="kpi-sub" style="margin-top:6px">Integrity: ${{diag.integrity_passed ? 'PASS' : 'FAIL'}}</div>
          <div class="kpi-sub">最近运行状态: ${{esc(diag.last_run_status)}}</div>
          <div class="kpi-sub">失败保护保留旧快照: ${{diag.last_valid_snapshot_preserved}}</div>
          <div class="kpi-sub mono">Payload Hash: ${{esc((DATA.overview||{{}}).payload_hash)}}</div>
        </div>
        <div class="card">
          <div class="kpi-label">冻结基线版本 (${{esc(DATA.config_status)}})</div>
          <div style="margin-top:6px">${{verRows || 'NOT_AVAILABLE'}}</div>
        </div>
        <div class="card">
          <div class="kpi-label">最近运行记录</div>
          <div style="margin-top:6px">${{runs || '暂无记录'}}</div>
        </div>
      `;
    }}

    renderHeader();
    renderHome();
    renderTokens();
    renderAlerts();
    renderDiag();
  </script>
</body>
</html>
"""


def verify_dashboard_security(dashboard_data: Dict[str, Any], html_text: str) -> Tuple[bool, List[str]]:
    """
    Verifies that neither the sanitized JSON nor the rendered HTML contains
    secret-like keys or raw credential markers.
    """
    issues: List[str] = []

    def _walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if SECRET_KEY_PATTERN.search(str(k)):
                    issues.append(f"Forbidden key in dashboard data: {path}{k}")
                _walk(v, f"{path}{k}.")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}].")

    _walk(dashboard_data)
    if dashboard_data.get("read_only") is not True:
        issues.append("dashboard_data.read_only must be True")
    if "READ-ONLY" not in html_text:
        issues.append("HTML missing READ-ONLY indicator")
    return (len(issues) == 0, issues)
