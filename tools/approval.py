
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


class ApprovalManager:

    def __init__(self, expiry_seconds: int = 60):
        if not isinstance(expiry_seconds, int) or expiry_seconds <= 0:
            raise ValueError("Expiry must be a positive integer.")

        self.expiry_seconds = expiry_seconds
        self._pending_grants = {}
        self._lock = threading.RLock()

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
            allow_nan=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def request_approval(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        *, policy_mode="controlled", policy_version="1", request_id=None
    ) -> ApprovalGrant | None:

        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Invalid tool name.")

        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a dictionary.")

        if not isinstance(permission_level, PermissionLevel):
            raise ValueError("Invalid permission level.")

        if permission_level == PermissionLevel.SAFE:
            raise ValueError("SAFE actions do not require approval.")

        request_id = request_id or uuid4().hex
        record_security_event("approval_requested", operation=tool_name,
                              request_id=request_id, decision="pending",
                              source="voice" if voice_confirm.ask else "typed",
                              policy_mode=policy_mode, policy_version=policy_version)

        try:
            request_hash = self._create_request_hash(
                tool_name,
                arguments,
                permission_level, request_id, policy_mode, policy_version
            )
        except (TypeError, ValueError):
            raise ValueError("Action arguments cannot be safely serialized.")

        # In voice mode, opening an app and writing a new note are approved
        # by voice. Reminders, searches and deletions are still typed.
        if tool_name in ("open_app", "write_note") \
                and permission_level == PermissionLevel.RESTRICTED and voice_confirm.ask:
            if tool_name == "open_app":
                question = f"Should I open {arguments.get('name')}?"
            else:
                text = str(arguments.get("text", ""))
                print(f"\nText to write:\n{text}")
                question = (f"Should I write this in TextEdit: {text}?" if len(text) <= 150
                            else "Should I write the text shown on screen in TextEdit?")
            try:
                accepted = voice_confirm.ask(question)
            except (Exception, KeyboardInterrupt):
                accepted = False
            if not accepted:
                record_security_event("approval_denied", operation=tool_name,
                                      request_id=request_id, decision="denied",
                                      reason_code="voice_negative",
                                      source="voice")
                print("Action rejected.")
                return None
            grant = self._issue_grant(tool_name, request_hash, permission_level,
                                      request_id, policy_mode, policy_version)
            record_security_event("approval_granted", operation=tool_name,
                                  request_id=request_id, grant_id=grant.grant_id,
                                  decision="approved", source="voice",
                                  policy_mode=policy_mode, policy_version=policy_version)
            return grant

        print("\n========== ACTION APPROVAL ==========")
        print(f"Tool: {tool_name}")
        print(f"Arguments: {json.dumps(arguments, indent=2)}")
        print(f"Permission: {permission_level.value}")
        print("=====================================")

        try:
            if permission_level == PermissionLevel.RESTRICTED:
                response = input("Approve this action? (yes/no): ")

                if response.strip().lower() != "yes":
                    record_security_event("approval_denied", operation=tool_name,
                                          request_id=request_id, decision="denied",
                                          reason_code="typed_negative", source="typed")
                    print("Action rejected.")
                    return None

            elif permission_level == PermissionLevel.SENSITIVE:
                print("\nWARNING: This is a sensitive action.")
                response = input("Type CONFIRM to authorize this action: ")

                if response.strip() != "CONFIRM":
                    record_security_event("approval_denied", operation=tool_name,
                                          request_id=request_id, decision="denied",
                                          reason_code="strong_confirmation_failed", source="typed")
                    print("Strong confirmation rejected.")
                    return None
        except (EOFError, KeyboardInterrupt):
            record_security_event("approval_denied", operation=tool_name,
                                  request_id=request_id, decision="denied",
                                  reason_code="approval_interrupted", source="typed")
            return None

        grant = self._issue_grant(tool_name, request_hash, permission_level,
                                  request_id, policy_mode, policy_version)
        record_security_event("approval_granted", operation=tool_name,
                              request_id=request_id, grant_id=grant.grant_id,
                              decision="approved", source="typed",
                              policy_mode=policy_mode, policy_version=policy_version)
        return grant

    def _issue_grant(self, tool_name, request_hash, permission_level,
                     request_id, policy_mode, policy_version):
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

    def discard(self, grant):
        """Revoke an unused grant when current policy no longer needs it."""
        if not isinstance(grant, ApprovalGrant) or not isinstance(grant.token, str):
            return False
        with self._lock:
            return self._pending_grants.pop(grant.token, None) is grant

    def validate_and_consume(
        self,
        grant: ApprovalGrant,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
        *, policy_mode="controlled", policy_version="1"
    ) -> bool:

        if not isinstance(grant, ApprovalGrant) or not isinstance(grant.token, str):
            return False
        if (not isinstance(tool_name, str) or not isinstance(arguments, dict)
                or not isinstance(permission_level, PermissionLevel)
                or not isinstance(policy_mode, str)
                or not isinstance(policy_version, str)):
            return False

        with self._lock:
            stored_grant = self._pending_grants.pop(grant.token, None)

        if stored_grant is not grant:
            return False

        if time.monotonic() >= grant.expires_at:
            return False

        try:
            request_hash = self._create_request_hash(
                tool_name,
                arguments,
                permission_level, grant.request_id, policy_mode, policy_version
            )
        except (TypeError, ValueError):
            return False

        if (
            grant.tool_name != tool_name
            or grant.permission_level != permission_level
            or grant.request_hash != request_hash
            or grant.policy_mode != policy_mode
            or grant.policy_version != policy_version
        ):
            return False

        return True
