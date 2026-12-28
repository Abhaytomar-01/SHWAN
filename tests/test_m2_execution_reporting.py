"""Milestone 2 — Group D: Execution reporting tests.

Verifies that the execution status is authoritative and the LLM cannot
reinterpret a not_approved or failed result as success.
"""
import unittest
from unittest.mock import MagicMock, patch

from tools.action_engine import ActionEngine, ActionResult, ExecutionStatus
from tools.approval import ApprovalManager
from tools.permissions import PermissionLevel, PermissionManager
from tools.policy import AutonomyPolicy, AutonomyMode, ActionRisk
from tools.registry import ToolRegistry, ToolDefinition
from assistant.intelligence.engine import (
    IntelligenceEngine,
    _all_records_failed,
    _any_not_approved,
    _llm_claims_success,
    _deterministic_failure_response,
    _is_echo,
)


def _make_engine_with_mocked_llm(llm_response="Done."):
    client = MagicMock()
    client.chat_text.return_value = llm_response
    client.chat_json.return_value = '{"type":"response","response":"' + llm_response + '"}'

    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="open_app",
        description="Open app.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}},
                    "required": ["name"]},
        handler=MagicMock(return_value={"opened": "Safari"}),
        permission_level=PermissionLevel.RESTRICTED,
        risk=ActionRisk.MODERATE,
    ))

    policy = AutonomyPolicy(AutonomyMode.MAXIMUM)
    perm = PermissionManager(policy)
    approval = ApprovalManager()
    action_engine = ActionEngine(registry, perm, approval)

    engine = IntelligenceEngine(client, registry, action_engine, perm)
    return engine, registry, client


class StatusEnumTests(unittest.TestCase):
    def test_ok_is_success(self):
        r = ActionResult.ok(data={"opened": "Safari"})
        self.assertTrue(r.success)
        self.assertEqual(r.status, ExecutionStatus.SUCCESS)

    def test_err_is_not_success(self):
        r = ActionResult.err(ExecutionStatus.NOT_APPROVED, "rejected")
        self.assertFalse(r.success)
        self.assertNotEqual(r.status, ExecutionStatus.SUCCESS)

    def test_err_cannot_be_success_status(self):
        with self.assertRaises(AssertionError):
            ActionResult.err(ExecutionStatus.SUCCESS, "oops")


class RecordAnalysisTests(unittest.TestCase):
    def test_all_failed(self):
        records = [{"status": "failed"}, {"status": "not_approved"}]
        self.assertTrue(_all_records_failed(records))

    def test_not_all_failed(self):
        records = [{"status": "success"}, {"status": "failed"}]
        self.assertFalse(_all_records_failed(records))

    def test_any_not_approved(self):
        records = [{"status": "not_approved"}]
        self.assertTrue(_any_not_approved(records))

    def test_llm_claims_success_true(self):
        self.assertTrue(_llm_claims_success("Safari opened successfully."))
        self.assertTrue(_llm_claims_success("I opened Safari for you."))
        self.assertTrue(_llm_claims_success("Done! The app is running."))

    def test_llm_claims_success_false(self):
        self.assertFalse(_llm_claims_success("The action was not authorised."))
        self.assertFalse(_llm_claims_success("I could not complete that."))


class NotApprovedResponseTests(unittest.TestCase):
    def test_not_approved_does_not_say_success(self):
        records = [{"step": 1, "tool": "open_app", "status": "not_approved",
                    "reason": "User rejected"}]
        response = _deterministic_failure_response(records, "open safari")
        self.assertNotIn("success", response.lower())
        self.assertNotIn("opened", response.lower())
        self.assertNotIn("done", response.lower())

    def test_not_approved_says_not_authorised(self):
        records = [{"step": 1, "tool": "open_app", "status": "not_approved",
                    "reason": "User rejected"}]
        response = _deterministic_failure_response(records, "open safari")
        self.assertIn("not authoris", response.lower())

    def test_failed_does_not_say_success(self):
        records = [{"step": 1, "tool": "open_app", "status": "failed",
                    "message": "App not found"}]
        response = _deterministic_failure_response(records, "open safari")
        self.assertNotIn("success", response.lower())
        self.assertNotIn("opened", response.lower())


class IntelligenceEngineStatusTests(unittest.TestCase):
    def test_not_approved_result_does_not_claim_success(self):
        """When the approval gate rejects, the engine must not say success."""
        engine, registry, client = _make_engine_with_mocked_llm("Safari is now open.")

        # Use CONTROLLED mode so approval IS required for MODERATE risk.
        from tools.policy import AutonomyPolicy, AutonomyMode
        from tools.permissions import PermissionManager
        engine.permission_manager = PermissionManager(AutonomyPolicy(AutonomyMode.CONTROLLED))

        # Approval is requested but user rejects (returns None).
        engine.action_engine.request_approval = MagicMock(return_value=None)

        from assistant.intelligence.schemas import TaskPlan, PlannedAction
        engine.planner.plan = MagicMock(return_value=TaskPlan(
            kind="tool_plan",
            actions=(PlannedAction("open_app", {"name": "Safari"}),),
        ))

        result = engine.process("Open Safari", [])
        self.assertFalse(result.success)
        self.assertNotIn("now open", result.message.lower())
        self.assertNotIn("success", result.message.lower())
        self.assertIn("not authoris", result.message.lower())

    def test_failed_result_does_not_claim_success(self):
        """When execution fails, the engine must not say success."""
        engine, registry, client = _make_engine_with_mocked_llm("Note created successfully.")
        # Override execute to return failure.
        engine.action_engine.execute = MagicMock(
            return_value=ActionResult.err(ExecutionStatus.FAILED, "App crashed")
        )
        engine.action_engine.request_approval = MagicMock(return_value=None)

        from assistant.intelligence.schemas import TaskPlan, PlannedAction
        engine.planner.plan = MagicMock(return_value=TaskPlan(
            kind="tool_plan",
            actions=(PlannedAction("open_app", {"name": "Safari"}),),
        ))

        result = engine.process("Open Safari", [])
        self.assertFalse(result.success)
        self.assertNotIn("success", result.message.lower())
        self.assertNotIn("created successfully", result.message.lower())

    def test_llm_override_blocked_when_records_all_failed(self):
        """LLM claiming success when all records failed must be overridden."""
        records_all_failed = [{"tool": "open_app", "status": "failed"}]
        llm_msg = "Safari opened successfully."
        # _deterministic_failure_response is used instead.
        self.assertTrue(_all_records_failed(records_all_failed))
        self.assertTrue(_llm_claims_success(llm_msg))
        # Simulate the override logic from the engine.
        if _all_records_failed(records_all_failed) and _llm_claims_success(llm_msg):
            final = _deterministic_failure_response(records_all_failed, "open safari")
        else:
            final = llm_msg
        self.assertNotIn("successfully", final.lower())

    def test_successful_action_produces_grounded_response(self):
        engine, registry, client = _make_engine_with_mocked_llm("Safari is now open.")
        engine.action_engine.request_approval = MagicMock(return_value=None)

        from assistant.intelligence.schemas import TaskPlan, PlannedAction
        # Simulate MAXIMUM mode where approval is not needed.
        from tools.permissions import PermissionDecision, PermissionStatus
        engine.permission_manager.evaluate = MagicMock(
            return_value=PermissionDecision(
                status=PermissionStatus.ALLOWED, message="Allowed."
            )
        )
        engine.planner.plan = MagicMock(return_value=TaskPlan(
            kind="tool_plan",
            actions=(PlannedAction("open_app", {"name": "Safari"}),),
        ))

        result = engine.process("Open Safari", [])
        self.assertTrue(result.success)
        # LLM response is used for success.
        self.assertIn("open", result.message.lower())


class AntiEchoTests(unittest.TestCase):
    def test_is_echo_exact(self):
        self.assertTrue(_is_echo("open safari", "open safari"))

    def test_is_echo_with_minor_padding(self):
        self.assertTrue(_is_echo("open safari.", "open safari"))

    def test_is_not_echo(self):
        self.assertFalse(_is_echo("Safari is now open.", "open safari"))
        self.assertFalse(_is_echo("", "open safari"))


if __name__ == "__main__":
    unittest.main()
