"""Isolated regression tests for SHWAN's security foundation."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from memory import database
from memory.service import (
    initialize_memory_store, save_memory, update_memory_statuses, purge_memory,
)
from security import audit
from security.authorization import consume_authorization, request_user_approval
from tools.permissions import PermissionLevel, PermissionManager, PermissionStatus
from tools.policy import ActionRisk, AutonomyMode, AutonomyPolicy


class SecurityFoundationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        patchers = (
            patch.object(database, "DATABASE_PATH", self.root / "memory.sqlite"),
            patch.object(database, "_cipher", Fernet(Fernet.generate_key())),
            patch.object(audit, "AUDIT_PATH", self.root / "security-events.jsonl"),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        initialize_memory_store()

    @staticmethod
    def _approve(operation, request, *, resource_id=None, strong=False,
                 policy_version=None):
        with patch("assistant.voice.confirm.ask", None), \
             patch("builtins.input", return_value="CONFIRM" if strong else "yes"):
            return request_user_approval(
                operation, request, "Approve isolated security operation?",
                resource_id=resource_id, strong=strong,
                policy_version=policy_version, source="security_regression_test",
            )

    def test_memory_write_requires_matching_single_use_grant(self):
        with self.assertRaises(PermissionError):
            save_memory("personal", "synthetic private fixture", authorization=None)

        request = dict(category="personal", content="synthetic private fixture",
                       embedding=None, memory_type=None, subject=None, status="current",
                       attribute=None, value=None, source="test")
        grant = self._approve("save_memory", request, resource_id=99)
        with self.assertRaises(PermissionError):
            save_memory("personal", "synthetic private fixture", status="current",
                        source="test", authorization=grant)

        fresh = self._approve("save_memory", request)
        memory_id = save_memory("personal", "synthetic private fixture",
                                status="current", source="test", authorization=fresh)
        self.assertGreater(memory_id, 0)
        with self.assertRaises(PermissionError):
            save_memory("personal", "synthetic private fixture", status="current",
                        source="test", authorization=fresh)

    def test_database_public_connection_is_read_only(self):
        request = dict(category="personal", content="safe fixture", embedding=None,
                       memory_type=None, subject=None, status=None, attribute=None,
                       value=None, source=None)
        grant = self._approve("save_memory", request)
        save_memory("personal", "safe fixture", authorization=grant)
        with closing(database.connect_db()) as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM memories")
        self.assertEqual(len(database.get_memories()), 1)

    def test_history_and_permanent_purge_are_authorized_and_audited(self):
        request = dict(category="personal", content="synthetic private fixture",
                       embedding=None, memory_type=None, subject=None, status="current",
                       attribute="fixture", value="synthetic", source="test")
        grant = self._approve("save_memory", request)
        memory_id = save_memory("personal", "synthetic private fixture",
                                status="current", attribute="fixture", value="synthetic",
                                source="test", authorization=grant)

        updates = ((memory_id, "past"),)
        status_grant = self._approve("update_memory_statuses", {"updates": updates})
        self.assertTrue(update_memory_statuses(updates, authorization=status_grant))
        # Unclassified legacy v2 history fails closed without strong authorization.
        self.assertEqual(database.get_memory_history(memory_id), [])
        hist_grant = self._approve(
            "read_sensitive_memory",
            {"memory_id": memory_id, "scope": "sensitive_memory_history_read"},
            resource_id=memory_id, strong=True,
        )
        history = database.get_memory_history(
            memory_id, sensitive_access_authorization=hist_grant
        )
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["old_status"], "current")
        self.assertEqual(history[0]["new_status"], "past")
        self.assertEqual(history[0]["request_id"], status_grant.request_id)

        purge_request = {"memory_id": memory_id}
        purge_grant = self._approve("purge_memory", purge_request,
                                    resource_id=memory_id, strong=True)
        self.assertTrue(purge_memory(memory_id, authorization=purge_grant))
        self.assertEqual(database.get_memory_history(memory_id), [])
        self.assertEqual(database.get_structured_memories(), [])

    def test_audit_log_is_private_and_detects_edits(self):
        secret = "fixture-do-not-log-this-text"
        audit.record_security_event(
            "authorization_denied", operation="save_memory", decision="denied",
            reason_code="test_denial", subject_id=secret,
        )
        self.assertTrue(audit.verify_audit_log()["valid"])
        contents = audit.AUDIT_PATH.read_text(encoding="utf-8")
        self.assertNotIn(secret, contents)
        record = json.loads(contents.splitlines()[-1])
        self.assertIsNone(record["subject_id"])
        audit.AUDIT_PATH.write_text(contents.replace("test_denial", "edited_reason"),
                                    encoding="utf-8")
        self.assertFalse(audit.verify_audit_log()["valid"])

    def test_policy_modes_are_deterministic_and_changes_need_strong_grant(self):
        policy_path = self.root / "policy.json"
        policy = AutonomyPolicy(AutonomyMode.MAXIMUM, path=policy_path)
        self.assertTrue(policy.evaluate(ActionRisk.LOW).allowed)
        self.assertTrue(policy.evaluate(ActionRisk.MODERATE).allowed)
        self.assertTrue(policy.evaluate(ActionRisk.HIGH).strong_confirmation)

        moderate = AutonomyPolicy(AutonomyMode.CONTROLLED, path=policy_path)
        self.assertTrue(moderate.evaluate(ActionRisk.MODERATE).requires_approval)
        restricted = AutonomyPolicy(AutonomyMode.RESTRICTED, path=policy_path)
        self.assertTrue(restricted.evaluate(ActionRisk.MODERATE).strong_confirmation)

        manager = PermissionManager(policy)
        decision = manager.evaluate(PermissionLevel.SENSITIVE, ActionRisk.LOW,
                                    operation="test_sensitive_floor")
        self.assertEqual(decision.status, PermissionStatus.REQUIRES_STRONG_CONFIRMATION)

        with self.assertRaises(TypeError):
            policy.set_mode(AutonomyMode.RESTRICTED)
        with patch("assistant.voice.confirm.ask", None), \
             patch("builtins.input", return_value="CONFIRM"):
            grant = policy.request_mode_change(AutonomyMode.RESTRICTED)
        policy.set_mode(AutonomyMode.RESTRICTED, authorization=grant)
        self.assertEqual(policy.mode, AutonomyMode.RESTRICTED)
        self.assertEqual(AutonomyPolicy(path=policy_path).mode, AutonomyMode.RESTRICTED)

    def test_grant_binds_operation_resource_request_and_policy_version(self):
        request = {"mode": "maximum"}
        grant = self._approve("policy_change", request, resource_id="autonomy-mode",
                              strong=True, policy_version="1")
        self.assertFalse(consume_authorization(
            grant, "policy_change", request, resource_id="other",
            request_id=grant.request_id, policy_version="1",
        ))

        fresh = self._approve("policy_change", request, resource_id="autonomy-mode",
                              strong=True, policy_version="1")
        self.assertFalse(consume_authorization(
            fresh, "policy_change", {"mode": "restricted"},
            resource_id="autonomy-mode", request_id=fresh.request_id,
            policy_version="1",
        ))


if __name__ == "__main__":
    unittest.main()
