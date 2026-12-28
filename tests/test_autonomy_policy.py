"""Regression tests for AutonomyPolicy defaults, validation, and fail-closed behavior."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant.voice import confirm
from security import audit
from tools.policy import (
    ActionRisk,
    AutonomyMode,
    AutonomyPolicy,
    DEFAULT_AUTONOMY_MODE,
    POLICY_VERSION,
)


class AutonomyPolicyHardeningTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.policy_path = self.root / "policy.json"
        self.audit_path = self.root / "security-events.jsonl"
        patcher = patch.object(audit, "AUDIT_PATH", self.audit_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _events(self):
        if not self.audit_path.exists():
            return []
        return [json.loads(line) for line in self.audit_path.read_text(encoding="utf-8").splitlines()]

    def test_missing_policy_file_defaults_to_controlled_not_maximum(self):
        self.assertEqual(DEFAULT_AUTONOMY_MODE, AutonomyMode.CONTROLLED)
        policy = AutonomyPolicy(path=self.policy_path)
        self.assertEqual(policy.mode, AutonomyMode.CONTROLLED)
        moderate = policy.evaluate(ActionRisk.MODERATE)
        self.assertFalse(moderate.allowed)
        self.assertTrue(moderate.requires_approval)
        self.assertFalse(moderate.strong_confirmation)
        # Deterministic across repeated instantiations.
        self.assertEqual(AutonomyPolicy(path=self.policy_path).mode, AutonomyMode.CONTROLLED)

    def test_malformed_json_fails_closed_to_restricted_and_audits(self):
        self.policy_path.write_text("{not valid json", encoding="utf-8")
        policy = AutonomyPolicy(path=self.policy_path)
        self.assertEqual(policy.mode, AutonomyMode.RESTRICTED)
        events = self._events()
        self.assertEqual(events[-1]["event"], "policy_load_failed")
        self.assertEqual(events[-1]["reason_code"], "invalid_policy_file")
        self.assertEqual(events[-1]["decision"], "fallback_restricted")

    def test_invalid_mode_non_object_and_bad_version_fail_closed(self):
        bad_payloads = (
            json.dumps({"mode": "turbo", "policy_version": POLICY_VERSION}),
            json.dumps({"mode": 123, "policy_version": POLICY_VERSION}),
            json.dumps({"policy_version": POLICY_VERSION}),
            json.dumps(["controlled"]),
            json.dumps({"mode": "maximum", "policy_version": "999"}),
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self.policy_path.write_text(payload, encoding="utf-8")
                policy = AutonomyPolicy(path=self.policy_path)
                self.assertEqual(policy.mode, AutonomyMode.RESTRICTED)
                self.assertTrue(policy.evaluate(ActionRisk.MODERATE).strong_confirmation)

    def test_unreadable_policy_file_fails_closed_and_audits(self):
        self.policy_path.write_text(json.dumps({"mode": "maximum"}), encoding="utf-8")
        with patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            policy = AutonomyPolicy(path=self.policy_path)
        self.assertEqual(policy.mode, AutonomyMode.RESTRICTED)
        events = self._events()
        self.assertEqual(events[-1]["event"], "policy_load_failed")
        self.assertEqual(events[-1]["reason_code"], "unreadable_policy_file")

    def test_valid_existing_user_config_is_preserved_across_restart(self):
        self.policy_path.write_text(
            json.dumps({"mode": "maximum", "policy_version": POLICY_VERSION}),
            encoding="utf-8",
        )
        first = AutonomyPolicy(path=self.policy_path)
        self.assertEqual(first.mode, AutonomyMode.MAXIMUM)
        # Simulated restart.
        second = AutonomyPolicy(path=self.policy_path)
        self.assertEqual(second.mode, AutonomyMode.MAXIMUM)

    def test_unauthorized_policy_changes_are_rejected(self):
        policy = AutonomyPolicy(path=self.policy_path)
        for bad_grant in (None, object()):
            with self.assertRaises(PermissionError):
                policy.set_mode(AutonomyMode.MAXIMUM, authorization=bad_grant)
        self.assertEqual(policy.mode, AutonomyMode.CONTROLLED)

        # Grant for a different mode change cannot be repurposed.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            grant = policy.request_mode_change(AutonomyMode.RESTRICTED)
        with self.assertRaises(PermissionError):
            policy.set_mode(AutonomyMode.MAXIMUM, authorization=grant)
        self.assertEqual(policy.mode, AutonomyMode.CONTROLLED)

        # Authorized change persists and cannot be reused.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            valid = policy.request_mode_change(AutonomyMode.RESTRICTED)
        policy.set_mode(AutonomyMode.RESTRICTED, authorization=valid)
        self.assertEqual(policy.mode, AutonomyMode.RESTRICTED)
        self.assertEqual(AutonomyPolicy(path=self.policy_path).mode, AutonomyMode.RESTRICTED)
        with self.assertRaises(PermissionError):
            policy.set_mode(AutonomyMode.RESTRICTED, authorization=valid)

    def test_high_risk_always_requires_strong_confirmation_under_every_mode(self):
        for mode in AutonomyMode:
            with self.subTest(mode=mode.value):
                decision = AutonomyPolicy(mode, path=self.policy_path).evaluate(ActionRisk.HIGH)
                self.assertFalse(decision.allowed)
                self.assertTrue(decision.requires_approval)
                self.assertTrue(decision.strong_confirmation)


if __name__ == "__main__":
    unittest.main()
