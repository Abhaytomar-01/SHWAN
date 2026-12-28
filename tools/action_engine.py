
from dataclasses import dataclass
from typing import Any

from tools.registry import ToolRegistry
from tools.permissions import PermissionManager, PermissionStatus
from tools.approval import ApprovalManager, ApprovalGrant
from security.audit import record_security_event


@dataclass
class ActionResult:
    success: bool
    message: str
    data: Any = None


class ActionEngine:

    def __init__(
        self,
        registry: ToolRegistry,
        permission_manager: PermissionManager,
        approval_manager: ApprovalManager
    ):
        self.registry = registry
        self.permission_manager = permission_manager
        self.approval_manager = approval_manager

    # =====================================
    # ARGUMENT VALIDATION
    # =====================================

    def _validate_arguments(self, tool, arguments: dict):

        if not isinstance(arguments, dict):
            return False, "Arguments must be a dictionary."

        expected_parameters = tool.parameters

        if not isinstance(expected_parameters, dict):
            return False, "Tool parameter definition is invalid."

        required = expected_parameters.get("required", [])
        properties = expected_parameters.get("properties", {})

        if not isinstance(required, list):
            return False, "Required parameter definition is invalid."

        if not isinstance(properties, dict):
            return False, "Property definition is invalid."

        if any(not isinstance(name, str) for name in required):
            return False, "Required parameter definition is invalid."

        if any(not isinstance(name, str) for name in properties):
            return False, "Property definition is invalid."

        if any(name not in properties for name in required):
            return False, "Required parameter is missing from schema."

        # Reject unexpected arguments.
        if any(name not in properties for name in arguments):
            return False, "Unexpected argument supplied."

        # Check required arguments.
        for name in required:

            if name not in arguments:
                return False, f"Missing required argument: {name}"

        # Validate argument value types.
        for name, value in arguments.items():

            property_schema = properties[name]

            if not isinstance(property_schema, dict):
                return False, f"Invalid schema for argument: {name}"

            expected_type = property_schema.get("type")

            if expected_type == "string":

                valid_type = isinstance(value, str)

            elif expected_type == "integer":

                valid_type = (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                )

            elif expected_type == "number":

                valid_type = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )

            elif expected_type == "boolean":

                valid_type = isinstance(value, bool)

            elif expected_type == "object":

                valid_type = isinstance(value, dict)

            elif expected_type == "array":

                valid_type = isinstance(value, list)

            else:

                return False, f"Unsupported argument type for: {name}"

            if not valid_type:
                return False, f"Invalid type for argument: {name}"

        return True, "Arguments are valid."

    # =====================================
    # REQUEST APPROVAL
    # =====================================

    def request_approval(
        self,
        tool_name: str,
        arguments: dict
    ) -> ApprovalGrant | None:

        tool = self.registry.get(tool_name)

        if tool is None:
            return None

        valid, _ = self._validate_arguments(tool, arguments)

        if not valid:
            return None

        decision = self.permission_manager.evaluate(
            tool.permission_level, tool.risk, operation=tool_name
        )

        if decision.status == PermissionStatus.ALLOWED:
            return None

        if decision.status not in (
            PermissionStatus.REQUIRES_APPROVAL,
            PermissionStatus.REQUIRES_STRONG_CONFIRMATION
        ):
            return None

        try:

            approval_level = (
                self._approval_level(tool.permission_level, decision.status)
            )

            return self.approval_manager.request_approval(
                tool_name,
                arguments,
                approval_level
            )

        except (TypeError, ValueError):

            return None

    @staticmethod
    def _approval_level(permission_level, status):
        if status == PermissionStatus.REQUIRES_STRONG_CONFIRMATION:
            from tools.permissions import PermissionLevel
            return PermissionLevel.SENSITIVE
        return permission_level

    # =====================================
    # EXECUTE ACTION
    # =====================================

    def execute(
        self,
        tool_name: str,
        arguments: dict,
        approval_grant: ApprovalGrant | None = None
    ) -> ActionResult:

        # 1. Check tool registration.

        tool = self.registry.get(tool_name)
        record_security_event("action_requested", operation=tool_name,
                              source="action_engine",
                              policy_mode=self.permission_manager.policy.mode.value)

        if tool is None:
            record_security_event("authorization_denied", operation="unregistered_tool",
                                  decision="denied", reason_code="tool_not_registered",
                                  source="action_engine",
                                  policy_mode=self.permission_manager.policy.mode.value)
            return ActionResult(
                False,
                "Tool is not registered."
            )

        # 2. Validate arguments.

        valid, message = self._validate_arguments(
            tool,
            arguments
        )

        if not valid:
            record_security_event("authorization_denied", operation=tool_name,
                                  decision="denied", reason_code="invalid_arguments",
                                  source="action_engine",
                                  policy_mode=self.permission_manager.policy.mode.value)
            return ActionResult(False, message)

        # 3. Evaluate permissions.

        decision = self.permission_manager.evaluate(
            tool.permission_level, tool.risk, operation=tool_name
        )

        # 4. Enforce approval requirements.

        if decision.status == PermissionStatus.ALLOWED:

            pass

        elif decision.status in (
            PermissionStatus.REQUIRES_APPROVAL,
            PermissionStatus.REQUIRES_STRONG_CONFIRMATION
        ):

            if approval_grant is None:
                record_security_event("authorization_denied", operation=tool_name,
                                      decision="denied", reason_code="approval_required",
                                      source="action_engine",
                                      policy_mode=self.permission_manager.policy.mode.value)
                return ActionResult(
                    False,
                    decision.message
                )

            approved = self.approval_manager.validate_and_consume(
                approval_grant,
                tool_name,
                arguments,
                self._approval_level(tool.permission_level, decision.status)
            )

            if not approved:
                record_security_event("authorization_denied", operation=tool_name,
                                      decision="denied", reason_code="invalid_or_expired_grant",
                                      source="action_engine",
                                      policy_mode=self.permission_manager.policy.mode.value)
                return ActionResult(
                    False,
                    "Approval is invalid, expired, or already used."
                )

        else:
            record_security_event("authorization_denied", operation=tool_name,
                                  decision="denied", reason_code="unknown_policy_decision",
                                  source="action_engine",
                                  policy_mode=self.permission_manager.policy.mode.value)

            return ActionResult(
                False,
                "Unknown permission decision. Action blocked."
            )

        # 5. Execute registered handler.

        try:

            result = tool.handler(**arguments)
            record_security_event("action_executed", operation=tool_name,
                                  decision="success", source="action_engine",
                                  policy_mode=self.permission_manager.policy.mode.value)

            return ActionResult(
                True,
                "Action executed successfully.",
                result
            )

        except Exception:
            record_security_event("action_failed", operation=tool_name,
                                  decision="failed", reason_code="handler_exception",
                                  source="action_engine",
                                  policy_mode=self.permission_manager.policy.mode.value)

            return ActionResult(
                False,
                "Tool execution failed."
            )
