#!/usr/bin/env python3
"""
Binance Alpha 100X Early Radar — Step 2.6-B GitHub Pages Dashboard Build Script
Strictly read-only static site generator from `data/prospective_archive/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from radar.dashboard_builder import (
    build_dashboard_data,
    render_mobile_dashboard_html,
    verify_dashboard_security,
)


def build_site(archive_dir: str, output_dir: str) -> Dict[str, Any]:
    out_root = Path(output_dir)
    data_dir = out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    dashboard_data = build_dashboard_data(archive_dir)
    html_text = render_mobile_dashboard_html(dashboard_data)
    sec_ok, sec_issues = verify_dashboard_security(dashboard_data, html_text)

    (out_root / "index.html").write_text(html_text, encoding="utf-8")
    (data_dir / "dashboard.json").write_text(
        json.dumps(dashboard_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "dashboard_version": dashboard_data["dashboard_version"],
        "generated_at_utc": dashboard_data["generated_at_utc"],
        "read_only": dashboard_data["read_only"],
        "archive_available": dashboard_data["archive_available"],
        "archive_mode": dashboard_data["archive_mode"],
        "observed_at_utc": dashboard_data["overview"]["observed_at_utc"],
        "tokens_count": len(dashboard_data["tokens"]),
        "alerts_count": len(dashboard_data["alerts"]),
        "integrity_passed": dashboard_data["diagnostics"]["integrity_passed"],
        "security_passed": sec_ok,
        "security_issues": sec_issues,
        "output_dir": str(out_root),
    }


def main() -> int:
    archive_dir = os.environ.get("ARCHIVE_DIR", "data/prospective_archive").strip() or "data/prospective_archive"
    output_dir = os.environ.get("PAGES_OUTPUT_DIR", "docs_site").strip() or "docs_site"

    report = build_site(archive_dir=archive_dir, output_dir=output_dir)

    with open("step2_6b_build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Step 2.6-B GitHub Pages Read-Only Dashboard Build Report",
        f"- Dashboard Version: `{report['dashboard_version']}` | Read-Only: `{report['read_only']}`",
        f"- Generated At: `{report['generated_at_utc']}`",
        f"- Archive Available: `{report['archive_available']}` | Mode: `{report['archive_mode']}`",
        f"- Observed At: `{report['observed_at_utc']}`",
        f"- Tokens: `{report['tokens_count']}` | Alerts: `{report['alerts_count']}`",
        f"- Integrity Passed: `{report['integrity_passed']}` | Security Passed: `{report['security_passed']}`",
    ]
    with open("step2_6b_build_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0 if report["security_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
