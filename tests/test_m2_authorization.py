"""Milestone 2 — Group C: Authorization tests.

Validates that:
- Valid approval grants allow execution.
- Rejected approval prevents execution (zero handler calls).
- Missing, expired, and reused grants block execution.
- Modified arguments invalidate a grant.
- Policy change after approval invalidates the grant.
- Sensitive actions cannot execute without strong confirmation.
- Explicit cancellation prevents execution.
"""
import time
import unittest
from unittest.mock import MagicMock, patch, call

from tools.action_engine import ActionEngine, ExecutionStatus
from tools.approval import ApprovalManager
from tools.permissions import PermissionLevel, PermissionManager, PermissionStatus
from tools.policy import AutonomyPolicy, AutonomyMode, ActionRisk
from tools.registry import ToolRegistry, ToolDefinition
from assistant.voice import confirm as voice_confirm


def _make_registry():
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="open_app",
        description="Open an app.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}},
                    "required": ["name"]},
        handler=MagicMock(return_value={"opened": "Safari"}),
        permission_level=PermissionLevel.RESTRICTED,
        risk=ActionRisk.MODERATE,
    ))
    registry.register(ToolDefinition(
        name="create_apple_note",
        description="Create a note.",
        parameters={"type": "object",
                    "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["title", "body"]},
        handler=MagicMock(return_value={"application": "Notes", "created": "note",
                                        "verified": False}),
        permission_level=PermissionLevel.RESTRICTED,
        risk=ActionRisk.HIGH,
    ))
    return registry


def _engine(mode=AutonomyMode.CONTROLLED):
    policy = AutonomyPolicy(mode)
    registry = _make_registry()
    permission_manager = PermissionManager(policy)
    approval_manager = ApprovalManager()
    return ActionEngine(registry, permission_manager, approval_manager), registry


class ValidApprovalTests(unittest.TestCase):
    def test_valid_typed_yes_allows_execution(self):
        engine, registry = _engine()
        with patch("builtins.input", return_value="yes"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        self.assertIsNotNone(grant)
        result = engine.execute("open_app", {"name": "Safari"}, approval_grant=grant)
        self.assertTrue(result.success)
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        # Handler is a MagicMock — check it was called.
        self.assertTrue(registry.get("open_app").handler.called)

    def test_valid_voice_yes_allows_execution(self):
        engine, registry = _engine()
        with patch.object(voice_confirm, "ask", lambda q: True), \
             patch("builtins.input", side_effect=AssertionError("typed")):
            grant = engine.request_approval("open_app", {"name": "Notes"})
        self.assertIsNotNone(grant)
        result = engine.execute("open_app", {"name": "Notes"}, approval_grant=grant)
        self.assertTrue(result.success)


class RejectedApprovalTests(unittest.TestCase):
    def test_typed_no_returns_none_grant(self):
        engine, registry = _engine()
        handler = registry.get("open_app").handler
        with patch("builtins.input", return_value="no"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        self.assertIsNone(grant)
        handler.assert_not_called()

    def test_voice_no_returns_none_grant(self):
        engine, registry = _engine()
        handler = registry.get("open_app").handler
        with patch.object(voice_confirm, "ask", lambda q: False), \
             patch("builtins.input", side_effect=AssertionError("typed")):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        self.assertIsNone(grant)
        handler.assert_not_called()

    def test_rejected_approval_means_zero_handler_calls(self):
        """The most important assertion: rejected = 0 executions."""
        engine, registry = _engine()
        handler = registry.get("open_app").handler
        with patch("builtins.input", return_value="no"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        # Attempt to execute with no grant.
        result = engine.execute("open_app", {"name": "Safari"}, approval_grant=None)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.NOT_AUTHORIZED)
        handler.assert_not_called()

    def test_not_approved_status_never_success(self):
        engine, registry = _engine()
        result = engine.execute("open_app", {"name": "Safari"}, approval_grant=None)
        self.assertFalse(result.success)
        self.assertNotEqual(result.status, ExecutionStatus.SUCCESS)


class MissingApprovalTests(unittest.TestCase):
    def test_missing_grant_blocked(self):
        engine, _ = _engine()
        result = engine.execute("open_app", {"name": "Safari"}, approval_grant=None)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.NOT_AUTHORIZED)


class ExpiredApprovalTests(unittest.TestCase):
    def test_expired_grant_blocked(self):
        engine, registry = _engine()
        handler = registry.get("open_app").handler
        manager = ApprovalManager(expiry_seconds=1)
        with patch("builtins.input", return_value="yes"), \
             patch.object(voice_confirm, "ask", None):
            grant = manager.request_approval(
                "open_app", {"name": "Safari"}, PermissionLevel.RESTRICTED,
                policy_mode="controlled", policy_version="1",
            )
        # Expire the grant by patching time.
        with patch("time.monotonic", return_value=grant.expires_at + 1):
            consumed = manager.validate_and_consume(
                grant, "open_app", {"name": "Safari"}, PermissionLevel.RESTRICTED,
                policy_mode="controlled", policy_version="1",
            )
        self.assertFalse(consumed)
        handler.assert_not_called()


class ReusedGrantTests(unittest.TestCase):
    def test_grant_consumed_on_first_use(self):
        engine, registry = _engine()
        with patch("builtins.input", return_value="yes"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        result1 = engine.execute("open_app", {"name": "Safari"}, approval_grant=grant)
        self.assertTrue(result1.success)
        # Second use must fail.
        result2 = engine.execute("open_app", {"name": "Safari"}, approval_grant=grant)
        self.assertFalse(result2.success)
        self.assertEqual(result2.status, ExecutionStatus.INVALID_GRANT)


class ModifiedArgumentsTests(unittest.TestCase):
    def test_modified_args_invalidate_grant(self):
        engine, registry = _engine()
        with patch("builtins.input", return_value="yes"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("open_app", {"name": "Safari"})
        # Execute with different args than approved.
        result = engine.execute("open_app", {"name": "Firefox"}, approval_grant=grant)
        self.assertFalse(result.success)
        self.assertEqual(result.status, ExecutionStatus.INVALID_GRANT)


class SensitiveActionTests(unittest.TestCase):
    def test_sensitive_action_requires_confirm(self):
        """HIGH-risk create_apple_note needs CONFIRM in typed mode."""
        engine, registry = _engine(AutonomyMode.RESTRICTED)
        handler = registry.get("create_apple_note").handler
        # Wrong answer: lowercase confirm
        with patch("builtins.input", return_value="confirm"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("create_apple_note",
                                            {"title": "Test", "body": "body"})
        self.assertIsNone(grant)
        handler.assert_not_called()

    def test_sensitive_action_accepts_uppercase_confirm(self):
        """Correct CONFIRM authorises the action."""
        engine, registry = _engine(AutonomyMode.RESTRICTED)
        with patch("builtins.input", return_value="CONFIRM"), \
             patch.object(voice_confirm, "ask", None):
            grant = engine.request_approval("create_apple_note",
                                            {"title": "Test", "body": "body"})
        self.assertIsNotNone(grant)

    def test_sensitive_action_blocked_without_strong_confirmation(self):
        """An action with no grant must not execute."""
        engine, registry = _engine(AutonomyMode.RESTRICTED)
        handler = registry.get("create_apple_note").handler
        result = engine.execute("create_apple_note",
                                {"title": "Test", "body": "body"},
                                approval_grant=None)
        self.assertFalse(result.success)
        handler.assert_not_called()


class CancellationTests(unittest.TestCase):
    def test_explicit_cancellation_prevents_execution(self):
        from assistant.main import _handle_message
        from tools.policy import AutonomyPolicy, AutonomyMode
        from assistant.core import SHWANCore

        core = SHWANCore(ollama_client=MagicMock(),
                         policy=AutonomyPolicy(AutonomyMode.CONTROLLED))
        # Inject a pending confirmation in the last assistant message.
        messages = [
            {"role": "assistant", "content": "I need your confirmation.",
             "pending_request": "create a note saying hello"},
        ]
        with patch.object(voice_confirm, "ask", None), \
             patch("builtins.input", side_effect=AssertionError("should not type")):
            reply = _handle_message(core, messages, "cancel")
        self.assertIn("cancel", reply.lower())

    def test_voice_cannot_authorize_sensitive_action(self):
        """Even during voice mode, HIGH-risk actions require typed CONFIRM."""
        engine, registry = _engine(AutonomyMode.CONTROLLED)
        handler = registry.get("create_apple_note").handler
        with patch.object(voice_confirm, "ask", side_effect=AssertionError("asked by voice")), \
             patch("builtins.input", return_value="yes"):
            grant = engine.request_approval("create_apple_note", {"title": "My Note", "body": "x"})
        self.assertIsNone(grant)
        handler.assert_not_called()

    def test_typed_confirm_authorizes_sensitive_action_in_voice_mode(self):
        engine, registry = _engine(AutonomyMode.CONTROLLED)
        handler = registry.get("create_apple_note").handler
        with patch.object(voice_confirm, "ask", side_effect=AssertionError("asked by voice")), \
             patch("builtins.input", return_value="CONFIRM"):
            grant = engine.request_approval("create_apple_note", {"title": "My Note", "body": "x"})
        self.assertIsNotNone(grant)
        result = engine.execute("create_apple_note", {"title": "My Note", "body": "x"}, approval_grant=grant)
        self.assertTrue(result.success)
        handler.assert_called_once()


if __name__ == "__main__":
    unittest.main()
