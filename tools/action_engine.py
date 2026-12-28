"""ActionEngine — the authoritative execution boundary for SHWAN.

Execution status is determined here and must not be overridden by the
response generator or any other caller.  The LLM is untrusted.

Status values
-------------
success          — handler ran and returned a result without raising.
failed           — handler raised an exception.
not_approved     — user rejected the approval prompt.
not_authorized   — no approval grant was supplied when one was required.
invalid_grant    — grant was expired, consumed, or did not match.
invalid_args     — argument schema validation failed.
tool_not_found   — the requested tool is not registered.
unknown_policy   — the policy returned an unrecognised decision.
audit_failure    — handler ran, but mandatory post-execution audit failed.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4

from tools.registry import ToolRegistry
from tools.permissions import PermissionManager, PermissionStatus
from tools.approval import ApprovalManager, ApprovalGrant
from security.audit import record_security_event
from tools.policy import POLICY_VERSION


class ExecutionStatus(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    NOT_APPROVED = "not_approved"
    NOT_AUTHORIZED = "not_authorized"
    INVALID_GRANT = "invalid_grant"
    INVALID_ARGS = "invalid_args"
    TOOL_NOT_FOUND = "tool_not_found"
    UNKNOWN_POLICY = "unknown_policy"
    AUDIT_FAILURE = "audit_failure"


@dataclass
class ActionResult:
    success: bool
    message: str
    data: Any = None
    status: ExecutionStatus = field(default=ExecutionStatus.FAILED)
    handler_invoked: bool = False
    request_id: str | None = None

    # Convenience constructor helpers ----------------------------------------

    @classmethod
    def ok(
        cls,
        data: Any = None,
        message: str = "Action executed successfully.",
        *,
        request_id: str | None = None,
    ) -> "ActionResult":
        return cls(
            success=True,
            message=message,
            data=data,
            status=ExecutionStatus.SUCCESS,
            handler_invoked=True,
            request_id=request_id,
        )

    @classmethod
    def err(
        cls,
        status: ExecutionStatus,
        message: str,
        *,
        handler_invoked: bool = False,
        request_id: str | None = None,
    ) -> "ActionResult":
        """Return a failure result. `success` is always False for non-SUCCESS status."""
        assert status != ExecutionStatus.SUCCESS, "Use ActionResult.ok() for success."
        return cls(
            success=False,
            message=message,
            data=None,
            status=status,
            handler_invoked=handler_invoked,
            request_id=request_id,
        )


class ActionEngine:

    def __init__(
        self,
        registry: ToolRegistry,
        permission_manager: PermissionManager,
        approval_manager: ApprovalManager,
    ):
        self.registry = registry
        self.permission_manager = permission_manager
        self.approval_manager = approval_manager

    # =========================================================================
    # Argument validation
    # =========================================================================

    def _validate_arguments(self, tool, arguments: dict) -> tuple[bool, str]:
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
        if any(name not in properties for name in arguments):
            return False, "Unexpected argument supplied."
        for name in required:
            if name not in arguments:
                return False, f"Missing required argument: {name}"
        for name, value in arguments.items():
            property_schema = properties[name]
            if not isinstance(property_schema, dict):
                return False, f"Invalid schema for argument: {name}"
            expected_type = property_schema.get("type")
            if expected_type == "string":
                valid_type = isinstance(value, str)
            elif expected_type == "integer":
                valid_type = isinstance(value, int) and not isinstance(value, bool)
            elif expected_type == "number":
                valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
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

    # =========================================================================
    # Request approval
    # =========================================================================

    def request_approval(
        self,
        tool_name: str,
        arguments: dict,
        *,
        request_id: str | None = None,
    ) -> "ApprovalGrant | None":

        tool = self.registry.get(tool_name)
        if tool is None:
            return None
        valid, _ = self._validate_arguments(tool, arguments)
        if not valid:
            return None
        request_id = request_id or uuid4().hex
        try:
            decision = self.permission_manager.evaluate(
                tool.permission_level, tool.risk, operation=tool_name,
                request_id=request_id,
            )
        except Exception:
            return None
        if decision.status == PermissionStatus.ALLOWED:
            return None
        if decision.status not in (
            PermissionStatus.REQUIRES_APPROVAL,
            PermissionStatus.REQUIRES_STRONG_CONFIRMATION,
        ):
            return None
        try:
            approval_level = self._approval_level(tool.permission_level, decision.status)
            return self.approval_manager.request_approval(
                tool_name,
                arguments,
                approval_level,
                policy_mode=self.permission_manager.policy.mode.value,
                policy_version=POLICY_VERSION,
                request_id=request_id,
            )
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _approval_level(permission_level, status):
        if status == PermissionStatus.REQUIRES_STRONG_CONFIRMATION:
            from tools.permissions import PermissionLevel
            return PermissionLevel.SENSITIVE
        return permission_level

    # =========================================================================
    # Execute action
    # =========================================================================

    def execute(
        self,
        tool_name: str,
        arguments: dict,
        approval_grant: "ApprovalGrant | None" = None,
        *,
        request_id: str | None = None,
    ) -> ActionResult:

        valid_grant_obj = approval_grant if isinstance(approval_grant, ApprovalGrant) else None
        grant_id = valid_grant_obj.grant_id if valid_grant_obj else None
        policy_mode = self.permission_manager.policy.mode.value
        supplied_request_id = request_id if isinstance(request_id, str) and request_id else None

        # Reject mismatched request_id when paired with a grant.
        if (
            valid_grant_obj is not None
            and supplied_request_id is not None
            and supplied_request_id != valid_grant_obj.request_id
        ):
            try:
                record_security_event(
                    "authorization_denied", operation=tool_name,
                    request_id=valid_grant_obj.request_id,
                    grant_id=grant_id,
                    decision="denied", reason_code="request_id_mismatch",
                    source="action_engine",
                    policy_mode=policy_mode,
                    policy_version=POLICY_VERSION,
                )
            except Exception:
                pass
            return ActionResult.err(
                ExecutionStatus.INVALID_GRANT,
                "Approval grant request ID does not match execution request.",
                request_id=valid_grant_obj.request_id,
            )

        request_id = valid_grant_obj.request_id if valid_grant_obj else (supplied_request_id or uuid4().hex)

        try:
            record_security_event(
                "action_requested", operation=tool_name,
                request_id=request_id,
                grant_id=grant_id,
                source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
        except Exception:
            return ActionResult.err(
                ExecutionStatus.FAILED,
                "Mandatory security audit failed; action blocked.",
                request_id=request_id,
            )

        # 1. Check tool registration.
        tool = self.registry.get(tool_name)
        if tool is None:
            record_security_event(
                "authorization_denied", operation="unregistered_tool",
                request_id=request_id,
                decision="denied", reason_code="tool_not_registered",
                source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
            return ActionResult.err(
                ExecutionStatus.TOOL_NOT_FOUND,
                "Tool is not registered.",
                request_id=request_id,
            )

        # 2. Validate arguments.
        valid, message = self._validate_arguments(tool, arguments)
        if not valid:
            record_security_event(
                "authorization_denied", operation=tool_name,
                request_id=request_id,
                decision="denied", reason_code="invalid_arguments",
                source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
            return ActionResult.err(ExecutionStatus.INVALID_ARGS, message, request_id=request_id)

        # 3. Evaluate permissions (re-evaluated immediately before execution; fail closed).
        try:
            decision = self.permission_manager.evaluate(
                tool.permission_level, tool.risk, operation=tool_name,
                request_id=request_id,
            )
        except Exception:
            record_security_event(
                "authorization_denied", operation=tool_name,
                request_id=request_id,
                grant_id=grant_id,
                decision="denied", reason_code="policy_evaluation_error",
                source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
            return ActionResult.err(
                ExecutionStatus.UNKNOWN_POLICY,
                "Permission evaluation failed. Action blocked.",
                request_id=request_id,
            )

        # 4. Enforce approval requirements.
        if decision.status == PermissionStatus.ALLOWED:
            if valid_grant_obj is not None:
                self.approval_manager.discard(valid_grant_obj)

        elif decision.status in (
            PermissionStatus.REQUIRES_APPROVAL,
            PermissionStatus.REQUIRES_STRONG_CONFIRMATION,
        ):
            if approval_grant is None:
                record_security_event(
                    "authorization_denied", operation=tool_name,
                    request_id=request_id,
                    decision="denied", reason_code="approval_required",
                    source="action_engine",
                    policy_mode=policy_mode,
                    policy_version=POLICY_VERSION,
                )
                return ActionResult.err(
                    ExecutionStatus.NOT_AUTHORIZED,
                    decision.message,
                    request_id=request_id,
                )

            approved = (
                valid_grant_obj is not None
                and self.approval_manager.validate_and_consume(
                    valid_grant_obj,
                    tool_name,
                    arguments,
                    self._approval_level(tool.permission_level, decision.status),
                    policy_mode=policy_mode,
                    policy_version=POLICY_VERSION,
                )
            )

            if not approved:
                record_security_event(
                    "authorization_denied", operation=tool_name,
                    request_id=request_id,
                    grant_id=grant_id,
                    decision="denied", reason_code="invalid_or_expired_grant",
                    source="action_engine",
                    policy_mode=policy_mode,
                    policy_version=POLICY_VERSION,
                )
                return ActionResult.err(
                    ExecutionStatus.INVALID_GRANT,
                    "Approval is invalid, expired, or already used.",
                    request_id=request_id,
                )

        else:
            record_security_event(
                "authorization_denied", operation=tool_name,
                request_id=request_id,
                grant_id=grant_id,
                decision="denied", reason_code="unknown_policy_decision",
                source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
            return ActionResult.err(
                ExecutionStatus.UNKNOWN_POLICY,
                "Unknown permission decision. Action blocked.",
                request_id=request_id,
            )

        # 5. Mandatory pre-execution audit event (blocks execution if audit fails).
        try:
            record_security_event(
                "action_execution_started", operation=tool_name,
                request_id=request_id,
                grant_id=grant_id,
                decision="started", source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
        except Exception:
            return ActionResult.err(
                ExecutionStatus.FAILED,
                "Mandatory security audit failed; action blocked.",
                request_id=request_id,
            )

        # 6. Execute registered handler (sanitize handler error messages).
        try:
            result_data = tool.handler(**arguments)
        except Exception as exc:
            try:
                record_security_event(
                    "action_failed", operation=tool_name,
                    request_id=request_id,
                    grant_id=grant_id,
                    decision="failed", reason_code="handler_exception",
                    source="action_engine",
                    policy_mode=policy_mode,
                    policy_version=POLICY_VERSION,
                )
            except Exception:
                pass
            return ActionResult.err(
                ExecutionStatus.FAILED,
                f"Tool execution failed ({type(exc).__name__}).",
                handler_invoked=True,
                request_id=request_id,
            )

        # 7. Mandatory post-execution audit event (distinct non-retryable state).
        try:
            record_security_event(
                "action_executed", operation=tool_name,
                request_id=request_id,
                grant_id=grant_id,
                decision="success", source="action_engine",
                policy_mode=policy_mode,
                policy_version=POLICY_VERSION,
            )
        except Exception:
            return ActionResult.err(
                ExecutionStatus.AUDIT_FAILURE,
                "Action executed, but mandatory security audit recording failed. "
                "Reconciliation is required before retrying.",
                handler_invoked=True,
                request_id=request_id,
            )
        return ActionResult.ok(result_data, request_id=request_id)
