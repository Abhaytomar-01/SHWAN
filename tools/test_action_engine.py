
import unittest
from unittest.mock import patch

from tools.registry import ToolRegistry, ToolDefinition
from tools.permissions import PermissionManager, PermissionLevel
from tools.approval import ApprovalManager
from tools.action_engine import ActionEngine


# ==========================================
# TEST HANDLERS
# ==========================================

def add_numbers(a, b):
    return a + b


def sample_handler():
    return "Action completed"


def read_file_handler(filename):
    return f"Read request for {filename}"


def integer_handler(value):
    return value


def string_handler(value):
    return value


# ==========================================
# ACTION ENGINE TESTS
# ==========================================

class TestActionEngine(unittest.TestCase):

    def setUp(self):

        self.registry = ToolRegistry()
        self.permission_manager = PermissionManager()
        self.approval_manager = ApprovalManager(expiry_seconds=60)

        self.engine = ActionEngine(
            self.registry,
            self.permission_manager,
            self.approval_manager
        )

        # SAFE addition tool
        self.registry.register(ToolDefinition(
            name="add_numbers",
            description="Adds two numbers.",
            parameters={
                "required": ["a", "b"],
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"}
                }
            },
            handler=add_numbers,
            permission_level=PermissionLevel.SAFE
        ))

        # RESTRICTED test tool
        self.registry.register(ToolDefinition(
            name="restricted_test",
            description="Restricted test action.",
            parameters={
                "required": [],
                "properties": {}
            },
            handler=sample_handler,
            permission_level=PermissionLevel.RESTRICTED
        ))

        # SENSITIVE test tool
        self.registry.register(ToolDefinition(
            name="sensitive_test",
            description="Sensitive test action.",
            parameters={
                "required": [],
                "properties": {}
            },
            handler=sample_handler,
            permission_level=PermissionLevel.SENSITIVE
        ))

        # RESTRICTED file-reading test tool
        self.registry.register(ToolDefinition(
            name="read_file_test",
            description="Test file-reading action.",
            parameters={
                "required": ["filename"],
                "properties": {
                    "filename": {"type": "string"}
                }
            },
            handler=read_file_handler,
            permission_level=PermissionLevel.RESTRICTED
        ))

        # SAFE integer test tool
        self.registry.register(ToolDefinition(
            name="integer_test",
            description="Tests integer validation.",
            parameters={
                "required": ["value"],
                "properties": {
                    "value": {"type": "integer"}
                }
            },
            handler=integer_handler,
            permission_level=PermissionLevel.SAFE
        ))

        # SAFE string test tool
        self.registry.register(ToolDefinition(
            name="string_test",
            description="Tests string validation.",
            parameters={
                "required": ["value"],
                "properties": {
                    "value": {"type": "string"}
                }
            },
            handler=string_handler,
            permission_level=PermissionLevel.SAFE
        ))

    # 1. Unknown tool
    def test_unknown_tool(self):

        result = self.engine.execute("unknown_tool", {})

        self.assertFalse(result.success)
        self.assertEqual(result.message, "Tool is not registered.")

    # 2. Invalid argument container
    def test_invalid_arguments(self):

        result = self.engine.execute("add_numbers", "invalid")

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Arguments must be a dictionary."
        )

    # 3. Missing required argument
    def test_missing_argument(self):

        result = self.engine.execute(
            "add_numbers",
            {"a": 10}
        )

        self.assertFalse(result.success)
        self.assertIn("Missing required argument", result.message)

    # 4. Unexpected argument
    def test_unexpected_argument(self):

        result = self.engine.execute(
            "add_numbers",
            {"a": 10, "b": 20, "c": 30}
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Unexpected argument supplied."
        )

    # 5. SAFE tool executes without approval
    def test_safe_execution(self):

        result = self.engine.execute(
            "add_numbers",
            {"a": 10, "b": 20}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data, 30)

    # 6. RESTRICTED tool blocks without approval
    def test_restricted_without_approval(self):

        result = self.engine.execute("restricted_test", {})

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "This action requires user approval."
        )

    # 7. RESTRICTED tool executes with approval
    @patch("builtins.input", return_value="yes")
    def test_restricted_with_approval(self, mock_input):

        grant = self.engine.request_approval(
            "restricted_test",
            {}
        )

        self.assertIsNotNone(grant)

        result = self.engine.execute(
            "restricted_test",
            {},
            approval_grant=grant
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data, "Action completed")

    # 8. SENSITIVE tool blocks without confirmation
    def test_sensitive_without_confirmation(self):

        result = self.engine.execute("sensitive_test", {})

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "This action requires stronger user confirmation."
        )

    # 9. SENSITIVE tool executes with confirmation
    @patch("builtins.input", return_value="CONFIRM")
    def test_sensitive_with_confirmation(self, mock_input):

        grant = self.engine.request_approval(
            "sensitive_test",
            {}
        )

        self.assertIsNotNone(grant)

        result = self.engine.execute(
            "sensitive_test",
            {},
            approval_grant=grant
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data, "Action completed")

    # 10. Unexpected modified arguments rejected
    @patch("builtins.input", return_value="yes")
    def test_modified_arguments_rejected(self, mock_input):

        grant = self.engine.request_approval(
            "restricted_test",
            {}
        )

        result = self.engine.execute(
            "restricted_test",
            {"unexpected": "value"},
            approval_grant=grant
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Unexpected argument supplied."
        )

    # 11. Approval cannot be reused
    @patch("builtins.input", return_value="yes")
    def test_approval_reuse_rejected(self, mock_input):

        grant = self.engine.request_approval(
            "restricted_test",
            {}
        )

        first_result = self.engine.execute(
            "restricted_test",
            {},
            approval_grant=grant
        )

        second_result = self.engine.execute(
            "restricted_test",
            {},
            approval_grant=grant
        )

        self.assertTrue(first_result.success)
        self.assertFalse(second_result.success)
        self.assertEqual(
            second_result.message,
            "Approval is invalid, expired, or already used."
        )

    # 12. Expired approval rejected
    @patch("builtins.input", return_value="yes")
    def test_expired_approval_rejected(self, mock_input):

        manager = ApprovalManager(expiry_seconds=1)

        engine = ActionEngine(
            self.registry,
            self.permission_manager,
            manager
        )

        with patch(
            "tools.approval.time.monotonic",
            side_effect=[100, 102]
        ):

            grant = engine.request_approval(
                "restricted_test",
                {}
            )

            result = engine.execute(
                "restricted_test",
                {},
                approval_grant=grant
            )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Approval is invalid, expired, or already used."
        )

    # 13. Valid but modified arguments invalidate approval
    @patch("builtins.input", return_value="yes")
    def test_valid_modified_arguments_rejected(self, mock_input):

        original_arguments = {
            "filename": "notes.txt"
        }

        grant = self.engine.request_approval(
            "read_file_test",
            original_arguments
        )

        self.assertIsNotNone(grant)

        modified_arguments = {
            "filename": "private.txt"
        }

        result = self.engine.execute(
            "read_file_test",
            modified_arguments,
            approval_grant=grant
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Approval is invalid, expired, or already used."
        )

    # 14. String rejects integer
    def test_string_rejects_integer(self):

        result = self.engine.execute(
            "string_test",
            {"value": 123}
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Invalid type for argument: value"
        )

    # 15. Integer rejects string
    def test_integer_rejects_string(self):

        result = self.engine.execute(
            "integer_test",
            {"value": "123"}
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Invalid type for argument: value"
        )

    # 16. Integer rejects boolean
    def test_integer_rejects_boolean(self):

        result = self.engine.execute(
            "integer_test",
            {"value": True}
        )

        self.assertFalse(result.success)
        self.assertEqual(
            result.message,
            "Invalid type for argument: value"
        )

    # 17. Integer accepts valid integer
    def test_integer_accepts_valid_integer(self):

        result = self.engine.execute(
            "integer_test",
            {"value": 123}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data, 123)


class TestActionEngineAuditCorrelation(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from security import audit
        from tools.policy import AutonomyMode, AutonomyPolicy

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.audit_path = Path(folder.name) / "security-events.jsonl"
        patcher = patch.object(audit, "AUDIT_PATH", self.audit_path)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.registry = ToolRegistry()
        self.registry.register(ToolDefinition(
            name="safe_echo",
            description="Safe tool",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            handler=lambda value: value,
            permission_level=PermissionLevel.SAFE,
        ))
        self.registry.register(ToolDefinition(
            name="safe_boom",
            description="Safe failing tool",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            permission_level=PermissionLevel.SAFE,
        ))
        self.registry.register(ToolDefinition(
            name="restricted_op",
            description="Restricted tool",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            handler=lambda name: name,
            permission_level=PermissionLevel.RESTRICTED,
        ))
        self.engine = ActionEngine(
            self.registry,
            PermissionManager(AutonomyPolicy(AutonomyMode.CONTROLLED)),
            ApprovalManager(),
        )

    def _events(self):
        import json
        return [json.loads(line) for line in self.audit_path.read_text(encoding="utf-8").splitlines()]

    def test_safe_action_correlates_request_id_across_lifecycle(self):
        result = self.engine.execute("safe_echo", {"value": "hi"})
        self.assertTrue(result.success)
        events = self._events()
        names = [e["event"] for e in events]
        self.assertEqual(
            names,
            ["action_requested", "policy_decision", "action_execution_started", "action_executed"],
        )
        ids = {e["request_id"] for e in events}
        self.assertEqual(len(ids), 1)
        self.assertIsNotNone(next(iter(ids)))

    def test_failed_safe_action_correlates_request_id(self):
        result = self.engine.execute("safe_boom", {})
        self.assertFalse(result.success)
        events = self._events()
        self.assertEqual(
            [e["event"] for e in events],
            ["action_requested", "policy_decision", "action_execution_started", "action_failed"],
        )
        ids = {e["request_id"] for e in events}
        self.assertEqual(len(ids), 1)
        self.assertIsNotNone(next(iter(ids)))

    def test_approved_action_shares_request_id_from_approval_to_execution(self):
        with patch("assistant.voice.confirm.ask", None), patch("builtins.input", return_value="yes"):
            grant = self.engine.request_approval("restricted_op", {"name": "Safari"})
        self.assertIsNotNone(grant)
        result = self.engine.execute("restricted_op", {"name": "Safari"}, approval_grant=grant)
        self.assertTrue(result.success)
        events = self._events()
        self.assertTrue(all(e["request_id"] == grant.request_id for e in events))
        self.assertIn("approval_requested", [e["event"] for e in events])
        self.assertIn("approval_granted", [e["event"] for e in events])
        self.assertIn("action_executed", [e["event"] for e in events])

    def test_denied_execution_paths_preserve_request_id(self):
        cases = (
            ("missing_tool", {}, None, "tool_not_registered"),
            ("safe_echo", {"value": 123}, None, "invalid_arguments"),
            ("restricted_op", {"name": "Safari"}, None, "approval_required"),
        )
        for tool_name, args, grant, reason in cases:
            with self.subTest(reason=reason):
                self.audit_path.write_text("", encoding="utf-8")
                result = self.engine.execute(tool_name, args, approval_grant=grant)
                self.assertFalse(result.success)
                events = self._events()
                denied = [e for e in events if e["event"] == "authorization_denied"]
                self.assertEqual(len(denied), 1)
                self.assertEqual(denied[0]["reason_code"], reason)
                self.assertIsNotNone(denied[0]["request_id"])
                self.assertEqual(denied[0]["request_id"], events[0]["request_id"])

        self.audit_path.write_text("", encoding="utf-8")
        with patch("assistant.voice.confirm.ask", None), patch("builtins.input", return_value="yes"):
            grant = self.engine.request_approval("restricted_op", {"name": "Safari"})
        self.audit_path.write_text("", encoding="utf-8")
        result = self.engine.execute("restricted_op", {"name": "Firefox"}, approval_grant=grant)
        self.assertFalse(result.success)
        events = self._events()
        denied = [e for e in events if e["event"] == "authorization_denied"]
        self.assertEqual(denied[0]["reason_code"], "invalid_or_expired_grant")
        self.assertEqual(denied[0]["request_id"], grant.request_id)
        self.assertEqual(denied[0]["grant_id"], grant.grant_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
