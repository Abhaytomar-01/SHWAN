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

    def test_post_execution_audit_failure_never_retries_or_claims_success(self):
        """Idempotent AND non-idempotent tools run exactly once when post-exec audit fails."""
        from assistant.intelligence.verifier import classify_failure

        for idempotent in (True, False):
            with self.subTest(idempotent=idempotent):
                self.calls.clear()
                store = TaskStore(
                    self.root / f"audit-fail-{idempotent}.db",
                    require_encryption=False,
                    allow_plaintext=True,
                )
                coord = TaskCoordinator(self.engine, self.permissions, ResultVerifier(), store)

                def fail_post_audit(event, **kwargs):
                    if event == "action_executed":
                        raise RuntimeError("disk full /Users/abby/secret.db")

                task = StructuredTask(
                    task_id=f"post-audit-{idempotent}",
                    original_objective="Run op",
                    normalized_objective="Run op",
                    request_kind="single_action",
                    subtasks=(
                        Subtask(
                            "s1", "Safe op", "safe_op", {"value": "once"},
                            idempotent=idempotent, max_retries=2,
                        ),
                    ),
                )
                with patch.object(ae_module, "record_security_event", side_effect=fail_post_audit):
                    report = coord.execute_task(task)

                # Executed strictly once — never retried even when idempotent=True.
                self.assertEqual(self.calls, [("safe_op", "once")])
                self.assertEqual(report.outcome, OutcomeStatus.REQUIRES_USER_INPUT)
                self.assertEqual(report.records[0]["status"], ExecutionStatus.AUDIT_FAILURE.value)
                self.assertTrue(report.records[0]["handler_invoked"])
                self.assertTrue(report.records[0]["reconciliation_required"])
                self.assertEqual(report.records[0]["failure_kind"], FailureKind.AUDIT_FAILURE.value)
                self.assertNotIn("secret.db", report.records[0]["message"])
                self.assertIsNotNone(report.records[0]["request_id"])

                # Persisted state requires reconciliation on resume and does not re-execute.
                persisted = store.get_task(task.task_id)
                self.assertEqual(persisted.status, "requires_input")
                self.assertEqual(persisted.get_subtask("s1").status, "unknown")
                self.assertEqual(persisted.get_subtask("s1").failure_kind, FailureKind.AUDIT_FAILURE.value)

                client = MagicMock()
                client.chat_text.return_value = "Success! Verified and complete."
                eng = IntelligenceEngine(client, self.registry, self.engine, self.permissions, task_store=store)
                resumed = eng.resume_task(task.task_id)
                self.assertFalse(resumed.success)
                self.assertEqual(resumed.outcome, OutcomeStatus.REQUIRES_USER_INPUT.value)
                self.assertEqual(len(self.calls), 1)
                client.chat_text.assert_not_called()

        # Verify ActionResult & classify_failure directly.
        def fail_post(event, **kwargs):
            if event == "action_executed":
                raise RuntimeError("audit write failed")

        with patch.object(ae_module, "record_security_event", side_effect=fail_post):
            res = self.engine.execute("safe_op", {"value": "direct"})
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.AUDIT_FAILURE)
        self.assertTrue(res.handler_invoked)
        self.assertIsNotNone(res.request_id)
        self.assertEqual(classify_failure(res), FailureKind.AUDIT_FAILURE)

    def test_pre_execution_audit_failure_sets_handler_invoked_false(self):
        def fail_pre(event, **kwargs):
            if event == "action_execution_started":
                raise RuntimeError("audit unavailable")

        with patch.object(ae_module, "record_security_event", side_effect=fail_pre):
            res = self.engine.execute("safe_op", {"value": "blocked"})
        self.assertFalse(res.success)
        self.assertFalse(res.handler_invoked)
        self.assertEqual(self.calls, [])

    def test_parallel_eligibility_permission_exception_fails_closed(self):
        import threading
        import time

        store = TaskStore(
            self.root / "parallel-auth-err.db",
            require_encryption=False,
            allow_plaintext=True,
        )
        coord = TaskCoordinator(self.engine, self.permissions, ResultVerifier(), store)
        task = StructuredTask(
            task_id="par-exc",
            original_objective="Parallel",
            normalized_objective="Parallel",
            request_kind="multi_step",
            subtasks=(
                Subtask("s1", "First", "safe_op", {"value": "a"}, idempotent=True),
                Subtask("s2", "Second", "safe_op", {"value": "b"}, idempotent=True),
            ),
        )
        with patch.object(
            self.permissions, "evaluate",
            side_effect=RuntimeError("policy engine crashed /Users/abby/secret"),
        ):
            report = coord.execute_task(task)

        # Does not crash, does not fall back to sequential execution, never invokes handler.
        self.assertEqual(report.outcome, OutcomeStatus.FAILED)
        self.assertEqual(self.calls, [])
        self.assertEqual(report.records[0]["status"], ExecutionStatus.UNKNOWN_POLICY.value)
        self.assertEqual(report.records[0]["failure_kind"], FailureKind.AUTHORIZATION.value)
        self.assertNotIn("secret", report.records[0]["message"])

        # Independent eligible SAFE subtasks still run in parallel when policy succeeds.
        lock = threading.Lock()
        active = 0
        max_active = 0

        def slow_op(value):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.06)
            with lock:
                active -= 1
            return {"value": value}

        self.registry.register(ToolDefinition(
            name="slow_safe", description="Slow safe",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            handler=slow_op, permission_level=PermissionLevel.SAFE,
        ))
        par_task = StructuredTask(
            task_id="par-ok",
            original_objective="Parallel OK",
            normalized_objective="Parallel OK",
            request_kind="multi_step",
            subtasks=(
                Subtask("p1", "P1", "slow_safe", {"value": "1"}, idempotent=True),
                Subtask("p2", "P2", "slow_safe", {"value": "2"}, idempotent=True),
            ),
        )
        ok_report = coord.execute_task(par_task)
        self.assertEqual(ok_report.outcome, OutcomeStatus.SUCCESS)
        self.assertGreaterEqual(max_active, 2)

    def test_safe_subtask_shares_single_request_id_with_audit_and_persistence(self):
        store = TaskStore(
            self.root / "req-id.db",
            require_encryption=False,
            allow_plaintext=True,
        )
        coord = TaskCoordinator(self.engine, self.permissions, ResultVerifier(), store)
        task = StructuredTask(
            task_id="req-corr-1",
            original_objective="Safe correlation",
            normalized_objective="Safe correlation",
            request_kind="single_action",
            subtasks=(Subtask("s1", "Safe op", "safe_op", {"value": "ok"}, idempotent=True),),
        )
        report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.SUCCESS)
        sub_req_id = report.records[0]["request_id"]
        self.assertIsNotNone(sub_req_id)
        self.assertEqual(store.get_task("req-corr-1").get_subtask("s1").request_id, sub_req_id)

        events = [json.loads(line) for line in self.audit_path.read_text(encoding="utf-8").splitlines()]
        subtask_events = [e for e in events if e["operation"] == "safe_op"]
        self.assertGreaterEqual(len(subtask_events), 4)
        self.assertEqual({e["request_id"] for e in subtask_events}, {sub_req_id})

    def test_mismatched_grant_and_request_id_rejected(self):
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            grant = self.engine.request_approval("mod_op", {"target": "x"}, request_id="req-a")
        res = self.engine.execute("mod_op", {"target": "x"}, approval_grant=grant, request_id="req-b")
        self.assertFalse(res.success)
        self.assertEqual(res.status, ExecutionStatus.INVALID_GRANT)
        self.assertEqual(res.request_id, "req-a")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
