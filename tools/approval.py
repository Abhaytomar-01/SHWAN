"""Approval manager: typed and voice confirmation for SHWAN tool execution.

Voice confirmation rules
------------------------
* RESTRICTED / MODERATE risk tools listed in _VOICE_SIMPLE_TOOLS (currently
  open_app): a simple voiced yes/no is sufficient while a voice session is
  active.

* SENSITIVE / HIGH risk tools (including actions escalated to SENSITIVE by
  ActionEngine, e.g. write_textedit_document, write_note, create_apple_note,
  set_reminder, search_files, delete_memory, policy_change ...):
  - Always require strict typed CONFIRM, even during a voice session,
    matching security/authorization.py.

The LLM cannot manufacture or grant approval.  The authorization layer is
independent of the planner and response generator.
"""

import hashlib
import json
import secrets
import time
import threading
from uuid import uuid4

from dataclasses import dataclass, field
from typing import Any

from assistant.voice import confirm as voice_confirm
from tools.permissions import PermissionLevel
from security.audit import record_security_event


@dataclass(frozen=True)
class ApprovalGrant:
    grant_id: str
    request_id: str
    tool_name: str
    request_hash: str
    permission_level: PermissionLevel
    token: str = field(repr=False)
    expires_at: float
    policy_mode: str
    policy_version: str


# Tools that may use a simple voiced yes/no when permission_level is RESTRICTED.
# HIGH-risk tools always escalate to SENSITIVE and require typed CONFIRM.
_VOICE_SIMPLE_TOOLS = frozenset({"open_app"})


class ApprovalManager:

    def __init__(self, expiry_seconds: int = 60):
        if not isinstance(expiry_seconds, int) or expiry_seconds <= 0:
            raise ValueError("Expiry must be a positive integer.")

        self.expiry_seconds = expiry_seconds
        self._pending_grants: dict[str, ApprovalGrant] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Request hash
    # ------------------------------------------------------------------

    def _create_request_hash(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        request_id: str,
        policy_mode: str,
        policy_version: str,
    ) -> str:
        request_data = {
            "tool_name": tool_name,
            "arguments": arguments,
            "permission_level": permission_level.value,
            "request_id": request_id,
            "policy_mode": policy_mode,
            "policy_version": policy_version,
        }
        serialized = json.dumps(
            request_data,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Request approval
    # ------------------------------------------------------------------

    def request_approval(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        *,
        policy_mode: str = "controlled",
        policy_version: str = "1",
        request_id: str | None = None,
    ) -> "ApprovalGrant | None":

        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Invalid tool name.")
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a dictionary.")
        if not isinstance(permission_level, PermissionLevel):
            raise ValueError("Invalid permission level.")
        if permission_level == PermissionLevel.SAFE:
            raise ValueError("SAFE actions do not require approval.")

        request_id = request_id or uuid4().hex
        use_voice = (
            voice_confirm.ask is not None
            and permission_level == PermissionLevel.RESTRICTED
            and tool_name in _VOICE_SIMPLE_TOOLS
        )
        record_security_event(
            "approval_requested", operation=tool_name,
            request_id=request_id, decision="pending",
            source="voice" if use_voice else "typed",
            policy_mode=policy_mode, policy_version=policy_version,
        )

        try:
            request_hash = self._create_request_hash(
                tool_name, arguments, permission_level,
                request_id, policy_mode, policy_version,
            )
        except (TypeError, ValueError):
            raise ValueError("Action arguments cannot be safely serialized.")

        # ------------------------------------------------------------------
        # Voice path (RESTRICTED + explicitly eligible tools only)
        # ------------------------------------------------------------------
        if use_voice:
            accepted = self._ask_voice(
                tool_name, arguments, permission_level, request_id,
                policy_mode, policy_version,
            )
            if not accepted:
                return None
            grant = self._issue_grant(
                tool_name, request_hash, permission_level,
                request_id, policy_mode, policy_version,
            )
            record_security_event(
                "approval_granted", operation=tool_name,
                request_id=request_id, grant_id=grant.grant_id,
                decision="approved", source="voice",
                policy_mode=policy_mode, policy_version=policy_version,
            )
            return grant

        # ------------------------------------------------------------------
        # Typed path (always used for SENSITIVE / strong confirmations)
        # ------------------------------------------------------------------
        print("\n========== ACTION APPROVAL ==========")
        print(f"Tool: {tool_name}")
        print(f"Arguments: {json.dumps(arguments, indent=2)}")
        print(f"Permission: {permission_level.value}")
        print("=====================================")

        try:
            accepted = self._ask_typed(
                tool_name, arguments, permission_level, request_id=request_id
            )
        except (EOFError, KeyboardInterrupt):
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="approval_interrupted", source="typed",
            )
            return None

        if not accepted:
            return None

        grant = self._issue_grant(
            tool_name, request_hash, permission_level,
            request_id, policy_mode, policy_version,
        )
        record_security_event(
            "approval_granted", operation=tool_name,
            request_id=request_id, grant_id=grant.grant_id,
            decision="approved", source="typed",
            policy_mode=policy_mode, policy_version=policy_version,
        )
        return grant

    # ------------------------------------------------------------------
    # Voice confirmation helpers
    # ------------------------------------------------------------------

    def _ask_voice(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        request_id: str,
        policy_mode: str,
        policy_version: str,
    ) -> bool:
        """Ask a simple voiced yes/no question for eligible RESTRICTED tools."""

        if permission_level != PermissionLevel.RESTRICTED or tool_name not in _VOICE_SIMPLE_TOOLS:
            return False

        question = self._simple_voice_question(tool_name, arguments)
        try:
            accepted = voice_confirm.ask(question)
        except (Exception, KeyboardInterrupt):
            accepted = False
        if not accepted:
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="voice_negative", source="voice",
            )
        return bool(accepted)

    def _simple_voice_question(self, tool_name: str, arguments: dict) -> str:
        if tool_name == "open_app":
            return f"Should I open {arguments.get('name', 'that application')}?"
        return f"Should I run {tool_name}?"

    # ------------------------------------------------------------------
    # Typed confirmation helpers
    # ------------------------------------------------------------------

    def _ask_typed(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        *,
        request_id: str | None = None,
    ) -> bool:
        if permission_level == PermissionLevel.RESTRICTED:
            response = input("Approve this action? (yes/no): ")
            if response.strip().lower() != "yes":
                record_security_event(
                    "approval_denied", operation=tool_name,
                    request_id=request_id, decision="denied",
                    reason_code="typed_negative", source="typed",
                )
                print("Action rejected.")
                return False
            return True

        if permission_level == PermissionLevel.SENSITIVE:
            print("\nWARNING: This is a sensitive action.")
            response = input("Type CONFIRM to authorize this action: ")
            if response.strip() != "CONFIRM":
                record_security_event(
                    "approval_denied", operation=tool_name,
                    request_id=request_id, decision="denied",
                    reason_code="strong_confirmation_failed", source="typed",
                )
                print("Strong confirmation rejected.")
                return False
            return True

        return False

    # ------------------------------------------------------------------
    # Grant issuance / validation
    # ------------------------------------------------------------------

    def _issue_grant(
        self,
        tool_name: str,
        request_hash: str,
        permission_level: PermissionLevel,
        request_id: str,
        policy_mode: str,
        policy_version: str,
    ) -> ApprovalGrant:
        token = secrets.token_urlsafe(32)
        grant = ApprovalGrant(
            grant_id=uuid4().hex,
            request_id=request_id,
            tool_name=tool_name,
            request_hash=request_hash,
            permission_level=permission_level,
            token=token,
            expires_at=time.monotonic() + self.expiry_seconds,
            policy_mode=policy_mode,
            policy_version=policy_version,
        )
        with self._lock:
            self._pending_grants[token] = grant
        return grant

    def discard(self, grant: "ApprovalGrant") -> bool:
        """Revoke an unused grant when current policy no longer needs it."""
        if not isinstance(grant, ApprovalGrant) or not isinstance(grant.token, str):
            return False
        with self._lock:
            return self._pending_grants.pop(grant.token, None) is grant

    def validate_and_consume(
        self,
        grant: "ApprovalGrant",
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        *,
        policy_mode: str = "controlled",
        policy_version: str = "1",
    ) -> bool:

        if not isinstance(grant, ApprovalGrant) or not isinstance(grant.token, str):
            return False
        if (
            not isinstance(tool_name, str)
            or not isinstance(arguments, dict)
            or not isinstance(permission_level, PermissionLevel)
            or not isinstance(policy_mode, str)
            or not isinstance(policy_version, str)
        ):
            return False

        with self._lock:
            stored_grant = self._pending_grants.pop(grant.token, None)

        if stored_grant is not grant:
            return False

        if time.monotonic() >= grant.expires_at:
            return False

        try:
            request_hash = self._create_request_hash(
                tool_name, arguments, permission_level,
                grant.request_id, policy_mode, policy_version,
            )
        except (TypeError, ValueError):
            return False

        return (
            grant.tool_name == tool_name
            and grant.permission_level == permission_level
            and grant.request_hash == request_hash
            and grant.policy_mode == policy_mode
            and grant.policy_version == policy_version
        )
