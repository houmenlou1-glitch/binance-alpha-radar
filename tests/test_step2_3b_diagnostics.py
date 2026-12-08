import json
import unittest

from run_step2_3b_audit import inspect_solana_holders_schema


class TestStep23BSolanaDiagnostics(unittest.TestCase):
    def test_sanitized_diagnostics_never_leak_raw_addresses(self):
        secret_addr = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
        raw = {
            "holders": [
                {"account": secret_addr, "percent": "0.12", "is_locked": 0},
            ]
        }
        diag = inspect_solana_holders_schema(raw, "OK")
        serialized = json.dumps(diag)
        self.assertNotIn(secret_addr, serialized)
        self.assertEqual(diag["address_check_outcome"], "MISSING_ADDRESS_FIELD")
        self.assertEqual(diag["entry0_keys"], ["account", "is_locked", "percent"])
        self.assertEqual(diag["candidate_address_fields"]["account"]["str_len"], len(secret_addr))
        self.assertTrue(diag["candidate_address_fields"]["account"]["base58_decode_ok"])
        self.assertEqual(diag["candidate_address_fields"]["account"]["decoded_bytes_len"], 32)

    def test_diagnostic_outcomes_distinguish_all_failure_modes(self):
        # 1. API failure
        d_api = inspect_solana_holders_schema({}, "API_ERROR")
        self.assertEqual(d_api["address_check_outcome"], "API_FAILED_OR_UNAVAILABLE")

        # 2. Missing / empty holders
        d_empty = inspect_solana_holders_schema({"holders": []}, "OK")
        self.assertEqual(d_empty["address_check_outcome"], "MISSING_OR_EMPTY_HOLDERS")

        # 3. Non-dict holder entry
        d_nondict = inspect_solana_holders_schema({"holders": ["bad_entry"]}, "OK")
        self.assertEqual(d_nondict["address_check_outcome"], "NON_DICT_HOLDER_ENTRY")

        # 4. Non-string address field
        d_nonstr = inspect_solana_holders_schema({"holders": [{"address": 12345}]}, "OK")
        self.assertEqual(d_nonstr["address_check_outcome"], "NON_STRING_ADDRESS_FIELD")

        # 5. Base58 decode failure (contains '0', 'O', 'I', 'l')
        d_b58 = inspect_solana_holders_schema({"holders": [{"address": "0OIl" + "1" * 40}]}, "OK")
        self.assertEqual(d_b58["address_check_outcome"], "BASE58_DECODE_FAILED")
        self.assertNotIn("0OIl", json.dumps(d_b58))

        # 6. Decoded length != 32 bytes (33 '1's = 33 zero bytes)
        d_len = inspect_solana_holders_schema({"holders": [{"address": "1" * 33}]}, "OK")
        self.assertEqual(d_len["address_check_outcome"], "DECODED_LEN_NOT_32")
        self.assertEqual(d_len["candidate_address_fields"]["address"]["decoded_bytes_len"], 33)

        # 7. Valid 32-byte Base58
        valid_addr = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
        d_ok = inspect_solana_holders_schema({"holders": [{"address": valid_addr, "percent": "0.05"}]}, "OK")
        self.assertEqual(d_ok["address_check_outcome"], "VALID_32BYTE_BASE58")
        self.assertNotIn(valid_addr, json.dumps(d_ok))


if __name__ == "__main__":
    unittest.main()
