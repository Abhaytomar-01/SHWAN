"""Adversarial security and boundary tests for SHWAN Intelligence 2.0."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from assistant.intelligence.coordinator import TaskCoordinator
from assistant.intelligence.engine import IntelligenceEngine
from assistant.intelligence.schemas import (
    FailureKind,
    OutcomeStatus,
    StructuredTask,
    Subtask,
)
from assistant.intelligence.task_store import TaskStore
from assistant.intelligence.verifier import ResultVerifier
from assistant.voice import confirm
from security import audit
from tools import action_engine as ae_module
from tools.action_engine import ActionEngine, ExecutionStatus
from tools.approval import ApprovalGrant, ApprovalManager
from tools.permissions import PermissionDecision, PermissionLevel, PermissionManager, PermissionStatus
from tools.policy import ActionRisk, AutonomyMode, AutonomyPolicy
from tools.registry import ToolDefinition, ToolRegistry


class AdversarialActionEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audit_path = self.root / "security-events.jsonl"
        patcher = patch.object(audit, "AUDIT_PATH", self.audit_path)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.registry = ToolRegistry()
        self.calls = []
        self.registry.register(ToolDefinition(
            name="safe_op", description="Safe",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            handler=lambda value: (self.calls.append(("safe_op", value)), {"ok": True})[1],
            permission_level=PermissionLevel.SAFE,
        ))
        self.registry.register(ToolDefinition(
            name="mod_op", description="Moderate",
            parameters={"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
            handler=lambda target: (self.calls.append(("mod_op", target)), {"ok": True})[1],
            permission_level=PermissionLevel.RESTRICTED,
            risk=ActionRisk.MODERATE,
        ))
        self.registry.register(ToolDefinition(
            name="high_op", description="High",
            parameters={"type": "object", "properties": {"data": {"type": "string"}}, "required": ["data"]},
            handler=lambda data: (self.calls.append(("high_op", data)), {"ok": True})[1],
            permission_level=PermissionLevel.RESTRICTED,
            risk=ActionRisk.HIGH,
        ))
        self.registry.register(ToolDefinition(
            name="secret_boom", description="Leaks secret in exception",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=lambda: (_ for _ in ()).throw(RuntimeError("/Users/abby/private/key.pem sk-123456")),
            permission_level=PermissionLevel.SAFE,
        ))
        self.policy = AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json")
        self.permissions = PermissionManager(self.policy)
        self.approvals = ApprovalManager()
        self.engine = ActionEngine(self.registry, self.permissions, self.approvals)

    def test_fake_and_malformed_grants_rejected_without_crash_or_execution(self):
        for fake in (None, object(), "CONFIRM", {"grant_id": "fake"}, ApprovalGrant(
            grant_id="g1", request_id="r1", tool_name="mod_op",
            request_hash="0" * 64, permission_level=PermissionLevel.RESTRICTED,
            token="forged", expires_at=1e12, policy_mode="controlled", policy_version="1",
        )):
            with self.subTest(fake=type(fake).__name__):
                res = self.engine.execute("mod_op", {"target": "x"}, approval_grant=fake)
                self.assertFalse(res.success)
                expected = ExecutionStatus.NOT_AUTHORIZED if fake is None else ExecutionStatus.INVALID_GRANT
                self.assertEqual(res.status, expected)
        self.assertEqual(self.calls, [])

    def test_wrong_request_id_and_stale_policy_version_rejected(self):
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            grant = self.engine.request_approval("mod_op", {"target": "a"}, request_id="req-1")
        # Stale policy version invalidates grant.
        with patch.object(ae_module, "POLICY_VERSION", "2"):
            res = self.engine.execute("mod_op", {"target": "a"}, approval_grant=grant)
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.INVALID_GRANT)
        self.assertEqual(self.calls, [])

        # Forged grant with different request_id cannot validate.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            valid = self.engine.request_approval("mod_op", {"target": "a"}, request_id="req-2")
        tampered = ApprovalGrant(
            grant_id=valid.grant_id, request_id="req-OTHER", tool_name=valid.tool_name,
            request_hash=valid.request_hash, permission_level=valid.permission_level,
            token=valid.token, expires_at=valid.expires_at,
            policy_mode=valid.policy_mode, policy_version=valid.policy_version,
        )
        res2 = self.engine.execute("mod_op", {"target": "a"}, approval_grant=tampered)
        self.assertFalse(res2.success)
        self.assertEqual(res2.status, ExecutionStatus.INVALID_GRANT)
        self.assertEqual(self.calls, [])

    def test_policy_change_between_approval_and_execution_invalidates_grant(self):
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            grant = self.engine.request_approval("mod_op", {"target": "a"})
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            change_grant = self.policy.request_mode_change(AutonomyMode.RESTRICTED)
        self.policy.set_mode(AutonomyMode.RESTRICTED, authorization=change_grant)

        res = self.engine.execute("mod_op", {"target": "a"}, approval_grant=grant)
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.INVALID_GRANT)
        self.assertEqual(self.calls, [])

    def test_permission_exception_and_unknown_decision_fail_closed(self):
        with patch.object(self.permissions, "evaluate", side_effect=RuntimeError("policy broken")):
            res = self.engine.execute("safe_op", {"value": "x"})
            self.assertFalse(res.success)
            self.assertEqual(res.status, ExecutionStatus.UNKNOWN_POLICY)
            self.assertIsNone(self.engine.request_approval("mod_op", {"target": "x"}))

        with patch.object(
            self.permissions, "evaluate",
            return_value=PermissionDecision(status="weird", message="unknown"),
        ):
            res2 = self.engine.execute("safe_op", {"value": "x"})
            self.assertFalse(res2.success)
            self.assertEqual(res2.status, ExecutionStatus.UNKNOWN_POLICY)
        self.assertEqual(self.calls, [])

    def test_mandatory_audit_failure_blocks_execution(self):
        with patch.object(ae_module, "record_security_event", side_effect=RuntimeError("audit disk full")):
            res = self.engine.execute("safe_op", {"value": "x"})
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.FAILED)
        self.assertIn("audit", res.message.lower())
        self.assertEqual(self.calls, [])

    def test_pre_exec_audit_failure_blocks_handler(self):
        call_count = 0

        def fail_on_started(event, **kwargs):
            nonlocal call_count
            call_count += 1
            if event == "action_execution_started":
                raise RuntimeError("corrupted audit log")

        with patch.object(ae_module, "record_security_event", side_effect=fail_on_started):
            res = self.engine.execute("safe_op", {"value": "x"})
        self.assertFalse(res.success)
        self.assertEqual(self.calls, [])

    def test_handler_exception_is_redacted_from_user_and_audit(self):
        res = self.engine.execute("secret_boom", {})
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.FAILED)
        self.assertNotIn("key.pem", res.message)
        self.assertNotIn("sk-123456", res.message)
        self.assertIn("RuntimeError", res.message)
        audit_text = self.audit_path.read_text(encoding="utf-8")
        self.assertNotIn("key.pem", audit_text)
        self.assertNotIn("sk-123456", audit_text)

    def test_planner_permission_claims_cannot_bypass_authorization(self):
        """Even if a planner marks a HIGH-risk subtask as required_permission='safe'."""
        store = TaskStore(self.root / "tasks.db", require_encryption=False, allow_plaintext=True)
        coord = TaskCoordinator(self.engine, self.permissions, ResultVerifier(), store)
        task = StructuredTask(
            task_id="spoof1", original_objective="Spoof", normalized_objective="Spoof",
            request_kind="single_action",
            subtasks=(Subtask(
                "s1", "High op claimed safe", "high_op", {"data": "secret"},
                required_permission="safe", required_risk="low", idempotent=True,
            ),),
        )
        with patch.object(confirm, "ask", side_effect=AssertionError("voice used")), \
             patch("builtins.input", return_value="yes"):
            report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.FAILED)
        self.assertEqual(report.records[0]["failure_kind"], FailureKind.AUTHORIZATION.value)
        self.assertEqual(self.calls, [])

    def test_verification_and_response_generator_disagreement(self):
        """When verifier reports UNKNOWN, ResponseGenerator cannot turn it into SUCCESS."""
        self.registry.register(ToolDefinition(
            name="unverified_op", description="Unverified",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=lambda: {"verified": False, "verification_note": "Cannot verify external state."},
            permission_level=PermissionLevel.SAFE,
        ))
        client = MagicMock()
        client.chat_json.return_value = json.dumps({
            "type": "tool_plan",
            "subtasks": [{"id": "s1", "tool": "unverified_op", "arguments": {}}],
        })
        client.chat_text.return_value = "Success! Everything completed and verified."
        engine = IntelligenceEngine(client, self.registry, self.engine, self.permissions)
        result = engine.process("Do unverified op", [])
        self.assertFalse(result.success)
        self.assertEqual(result.outcome, OutcomeStatus.UNKNOWN.value)
        self.assertNotIn("success!", result.message.lower())


if __name__ == "__main__":
    unittest.main()
