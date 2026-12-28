
import hashlib
import json
import secrets
import time

from dataclasses import dataclass
from typing import Any

from assistant.voice import confirm as voice_confirm
from tools.permissions import PermissionLevel
from security.audit import record_security_event


@dataclass(frozen=True)
class ApprovalGrant:
    tool_name: str
    request_hash: str
    permission_level: PermissionLevel
    token: str
    expires_at: float


class ApprovalManager:

    def __init__(self, expiry_seconds: int = 60):
        if not isinstance(expiry_seconds, int) or expiry_seconds <= 0:
            raise ValueError("Expiry must be a positive integer.")

        self.expiry_seconds = expiry_seconds
        self._pending_grants = {}

    def _create_request_hash(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel
    ) -> str:

        request_data = {
            "tool_name": tool_name,
            "arguments": arguments,
            "permission_level": permission_level.value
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
        permission_level: PermissionLevel
    ) -> ApprovalGrant | None:

        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Invalid tool name.")

        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a dictionary.")

        if not isinstance(permission_level, PermissionLevel):
            raise ValueError("Invalid permission level.")

        if permission_level == PermissionLevel.SAFE:
            raise ValueError("SAFE actions do not require approval.")

        try:
            request_hash = self._create_request_hash(
                tool_name,
                arguments,
                permission_level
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
            if not voice_confirm.ask(question):
                record_security_event("approval_denied", operation=tool_name,
                                      decision="denied", reason_code="voice_negative",
                                      source="voice")
                print("Action rejected.")
                return None
            record_security_event("approval_granted", operation=tool_name,
                                  decision="approved", source="voice")
            return self._issue_grant(tool_name, request_hash, permission_level)

        print("\n========== ACTION APPROVAL ==========")
        print(f"Tool: {tool_name}")
        print(f"Arguments: {json.dumps(arguments, indent=2)}")
        print(f"Permission: {permission_level.value}")
        print("=====================================")

        if permission_level == PermissionLevel.RESTRICTED:
            response = input("Approve this action? (yes/no): ")

            if response.strip().lower() != "yes":
                record_security_event("approval_denied", operation=tool_name,
                                      decision="denied", reason_code="typed_negative",
                                      source="typed")
                print("Action rejected.")
                return None

        elif permission_level == PermissionLevel.SENSITIVE:
            print("\nWARNING: This is a sensitive action.")
            response = input(
                "Type CONFIRM to authorize this action: "
            )

            if response.strip() != "CONFIRM":
                record_security_event("approval_denied", operation=tool_name,
                                      decision="denied", reason_code="strong_confirmation_failed",
                                      source="typed")
                print("Strong confirmation rejected.")
                return None

        record_security_event("approval_granted", operation=tool_name,
                              decision="approved", source="typed")
        return self._issue_grant(tool_name, request_hash, permission_level)

    def _issue_grant(self, tool_name, request_hash, permission_level):
        token = secrets.token_urlsafe(32)

        grant = ApprovalGrant(
            tool_name=tool_name,
            request_hash=request_hash,
            permission_level=permission_level,
            token=token,
            expires_at=time.monotonic() + self.expiry_seconds
        )

        self._pending_grants[token] = grant

        return grant

    def validate_and_consume(
        self,
        grant: ApprovalGrant,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel
    ) -> bool:

        if not isinstance(grant, ApprovalGrant):
            return False

        stored_grant = self._pending_grants.get(grant.token)

        if stored_grant is not grant:
            return False

        if time.monotonic() >= grant.expires_at:
            del self._pending_grants[grant.token]
            return False

        try:
            request_hash = self._create_request_hash(
                tool_name,
                arguments,
                permission_level
            )
        except (TypeError, ValueError):
            return False

        if (
            grant.tool_name != tool_name
            or grant.permission_level != permission_level
            or grant.request_hash != request_hash
        ):
            return False

        del self._pending_grants[grant.token]

        return True
