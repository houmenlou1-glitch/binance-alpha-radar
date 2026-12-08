from __future__ import annotations

import unittest
from collections import Counter

import run_step2_3c_audit as audit_script
from radar.ingestion import apply_dexscreener_pool_to_snapshot, build_base_snapshot
from radar.models import FieldProvenance
from radar.risk_concentration import ConcentrationConfig
from radar.risk_rug import RugPullConfig, assess_unified_risk
from radar.risk_wash import WashTradingConfig


class TestStep23CAuditScript(unittest.TestCase):
    def _make_sample(self, alpha_id: str, symbol: str, chain_id: str, ds_chain: str, gp_raw: dict, gp_status: str = "OK"):
        ts = "2026-12-09 00:00:00 UTC"
        addr = "So11111111111111111111111111111111111111112" if chain_id == "CT_501" else "0x1111111111111111111111111111111111111111"
        snap = build_base_snapshot(
            {
                "alphaId": alpha_id,
                "symbol": symbol,
                "chainId": chain_id,
                "contractAddress": addr,
                "price": "1.0",
                "volume24h": "50000",
                "liquidity": "100000",
                "holders": "500",
                "marketCap": "500000",
            },
            ts,
        )
        assert snap is not None
        apply_dexscreener_pool_to_snapshot(
            snap,
            {
                "chainId": ds_chain,
                "pairAddress": "0xpool",
                "baseToken": {"address": addr},
                "liquidity": {"usd": 100000.0},
                "volume": {"m5": 1000.0},
                "txns": {"m5": {"buys": 10, "sells": 10}},
            },
            batch_ok=True,
            fetched_at=ts,
        )
        snap.web3_holders = FieldProvenance(500, "binance_web3.holders", "OK", ts)
        snap.web3_audit_status = "OK"
        snap.web3_audit_has_result = True
        snap.web3_audit_risk_level = 1
        snap.goplus_status = gp_status
        snap.goplus_fetched_at_utc = ts if gp_status in ("OK", "INCOMPLETE") else None
        snap.goplus_raw = gp_raw
        return snap

    def test_build_audit_outputs_separates_modules_and_preserves_unknown_with_high_risk(self) -> None:
        bsc_honeypot = self._make_sample(
            "ALPHA_BSC",
            "BTEST",
            "56",
            "bsc",
            {
                "is_honeypot": "1",
                "is_mintable": "0",
                "is_blacklisted": "0",
                "can_take_back_ownership": "0",
                "buy_tax": "0.01",
                "sell_tax": "0.01",
                "owner_address": "0x0000000000000000000000000000000000000000",
                "holders": [],
                "lp_holders": [{"is_locked": "1", "percent": "0.90"}],
            },
        )
        sol_missing = self._make_sample(
            "ALPHA_SOL",
            "STEST",
            "CT_501",
            "solana",
            {},
            gp_status="API_ERROR",
        )
        samples = [bsc_honeypot, sol_missing]
        wash_cfg = WashTradingConfig()
        conc_cfg = ConcentrationConfig()
        rug_cfg = RugPullConfig()
        ts = "2026-12-09 00:00:00 UTC"
        assessments = [
            assess_unified_risk(s, wash_config=wash_cfg, concentration_config=conc_cfg, rug_config=rug_cfg, now_utc=ts)
            for s in samples
        ]

        telemetry = Counter({"total_requests": 10, "http_200_ok": 9, "other_err": 1})
        req_logs = [{"batch_id": "b1", "stage": "goplus_security", "http_status": 200, "outcome": "OK"}]

        outputs = audit_script.build_audit_outputs(
            batch_id="b1",
            sample_limit=4,
            samples=samples,
            assessments=assessments,
            telemetry=telemetry,
            request_logs=req_logs,
            wash_cfg=wash_cfg,
            conc_cfg=conc_cfg,
            rug_cfg=rug_cfg,
            batch_fetched_at_utc=ts,
            tested_at_utc=ts,
        )

        self.assertIn("step2_3c_live_audit.json", outputs)
        self.assertIn("step2_3c_request_log.json", outputs)
        self.assertIn("step2_3c_sample_details.json", outputs)
        self.assertIn("step2_3c_live_audit.md", outputs)

        live_json = outputs["step2_3c_live_audit.json"]
        self.assertTrue(live_json["read_only_attestation"]["no_trading_permissions"])
        self.assertEqual(live_json["sampling_policy"]["per_chain_counts"], {"BSC": 1, "Solana": 1})
        self.assertEqual(live_json["config_baselines"]["concentration"]["hash"], "715e195859b48556")
        self.assertEqual(live_json["safety_checks"]["hard_reject_count"], 1)
        self.assertEqual(live_json["safety_checks"]["invalid_hard_reject_violations"], [])
        self.assertEqual(len(live_json["safety_checks"]["hard_reject_tokens"][0]["evidence_signals"]), 1)
        self.assertEqual(len(live_json["safety_checks"]["unknown_with_confirmed_risk_preserved"]), 1)

        sol_row = live_json["tokens"][1]
        self.assertEqual(sol_row["rug_level"], "UNKNOWN")
        self.assertFalse(sol_row["hard_reject"])

        details = outputs["step2_3c_sample_details.json"]["samples"]
        self.assertTrue(details[0]["data_integrity_checks"]["used_current_batch_data"])
        self.assertTrue(details[0]["data_integrity_checks"]["freshness"]["goplus_fresh"])
        self.assertFalse(details[1]["data_integrity_checks"]["freshness"]["goplus_fresh"])

        focus_bsc = audit_script.extract_chain_focus_fields(bsc_honeypot)
        self.assertEqual(focus_bsc["chain_focus"], "BSC")
        self.assertEqual(focus_bsc["lp_locked_pct"], 90.0)
        self.assertFalse(focus_bsc["owner_present"])

        focus_sol = audit_script.extract_chain_focus_fields(sol_missing)
        self.assertEqual(focus_sol["chain_focus"], "Solana")
        self.assertIn("mintable_status", focus_sol)
        self.assertIn("freezable_status", focus_sol)


if __name__ == "__main__":
    unittest.main()
