
import unittest
from unittest.mock import patch

from tools.approval import ApprovalManager
from tools.permissions import PermissionLevel


class TestApprovalManager(unittest.TestCase):

    def setUp(self):
        self.manager = ApprovalManager(expiry_seconds=60)
        self.arguments = {"filename": "example.txt"}

    # 1. Restricted action approved
    @patch("builtins.input", return_value="yes")
    def test_restricted_approval(self, mock_input):
        grant = self.manager.request_approval(
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        self.assertIsNotNone(grant)

        self.assertTrue(
            self.manager.validate_and_consume(
                grant,
                "read_file",
                self.arguments,
                PermissionLevel.RESTRICTED
            )
        )

    # 2. Restricted action rejected
    @patch("builtins.input", return_value="no")
    def test_restricted_rejection(self, mock_input):
        grant = self.manager.request_approval(
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        self.assertIsNone(grant)

    # 3. Sensitive action requires exact confirmation
    @patch("builtins.input", return_value="CONFIRM")
    def test_sensitive_confirmation(self, mock_input):
        grant = self.manager.request_approval(
            "delete_file",
            self.arguments,
            PermissionLevel.SENSITIVE
        )

        self.assertIsNotNone(grant)

        self.assertTrue(
            self.manager.validate_and_consume(
                grant,
                "delete_file",
                self.arguments,
                PermissionLevel.SENSITIVE
            )
        )

    # 4. Incorrect sensitive confirmation rejected
    @patch("builtins.input", return_value="yes")
    def test_sensitive_rejection(self, mock_input):
        grant = self.manager.request_approval(
            "delete_file",
            self.arguments,
            PermissionLevel.SENSITIVE
        )

        self.assertIsNone(grant)

    # 5. Modified arguments invalidate approval
    @patch("builtins.input", return_value="yes")
    def test_modified_arguments(self, mock_input):
        grant = self.manager.request_approval(
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        modified_arguments = {"filename": "important.txt"}

        self.assertFalse(
            self.manager.validate_and_consume(
                grant,
                "read_file",
                modified_arguments,
                PermissionLevel.RESTRICTED
            )
        )

    # 6. Approval cannot be reused
    @patch("builtins.input", return_value="yes")
    def test_approval_reuse(self, mock_input):
        grant = self.manager.request_approval(
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        first_use = self.manager.validate_and_consume(
            grant,
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        second_use = self.manager.validate_and_consume(
            grant,
            "read_file",
            self.arguments,
            PermissionLevel.RESTRICTED
        )

        self.assertTrue(first_use)
        self.assertFalse(second_use)

    # 7. Expired approval rejected
    @patch("builtins.input", return_value="yes")
    def test_expired_approval(self, mock_input):
        manager = ApprovalManager(expiry_seconds=1)

        with patch(
            "tools.approval.time.monotonic",
            side_effect=[100, 102]
        ):
            grant = manager.request_approval(
                "read_file",
                self.arguments,
                PermissionLevel.RESTRICTED
            )

            result = manager.validate_and_consume(
                grant,
                "read_file",
                self.arguments,
                PermissionLevel.RESTRICTED
            )

        self.assertFalse(result)

    # 8. SAFE actions cannot request approval
    def test_safe_approval_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.request_approval(
                "get_time",
                {},
                PermissionLevel.SAFE
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
