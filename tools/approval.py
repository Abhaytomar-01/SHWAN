"""Approval manager: typed and voice confirmation for SHWAN tool execution.

Voice confirmation rules
------------------------
* RESTRICTED / MODERATE risk tools: a simple voiced yes/no is sufficient.
  Covered tools: open_app, write_textedit_document, write_note (legacy alias).

* SENSITIVE / HIGH risk tools (create_apple_note, write_note when risk is HIGH,
  set_reminder, search_files, delete_memory, policy_change …):
  - In voice mode: the user must speak an explicit, action-bound confirmation
    phrase, not a generic "yes".
  - If secure voice confirmation cannot complete reliably the system falls
    back to the typed CONFIRM flow — it never silently accepts.

The LLM cannot manufacture or grant approval.  The authorization layer is
independent of the planner and response generator.
"""

import hashlib
import json
import re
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


# ---------------------------------------------------------------------------
# Action-bound confirmation phrases for sensitive voice confirmation
# ---------------------------------------------------------------------------

def _sensitive_phrase(tool_name: str, arguments: dict) -> str:
    """Return a unique spoken confirmation phrase for a HIGH-risk action.

    The phrase encodes the action and key arguments so that confirming one
    action cannot accidentally authorise a different one.
    """
    if tool_name == "create_apple_note":
        title = str(arguments.get("title", ""))[:40]
        return f"confirm create note {title}".strip()

    if tool_name in ("write_note", "write_textedit_document"):
        snippet = str(arguments.get("text", ""))[:30].strip()
        return f"confirm write {snippet}".strip() if snippet else "confirm write document"

    if tool_name == "set_reminder":
        title = str(arguments.get("title", ""))[:40]
        return f"confirm reminder {title}".strip()

    if tool_name == "search_files":
        query = str(arguments.get("query", ""))[:40]
        return f"confirm search {query}".strip()

    if tool_name == "delete_memory":
        mid = str(arguments.get("memory_id", ""))
        return f"confirm delete memory {mid}".strip()

    # Generic fallback phrase for any other sensitive action.
    return f"confirm {tool_name}"


def _voice_sensitive_match(heard: str, expected_phrase: str) -> bool:
    """Return True only when the spoken phrase clearly matches.

    Accepts minor transcription noise (up to 2 word insertions/deletions at
    the boundary) but requires the core content to be present.  A generic
    "yes" or "okay" never matches.
    """
    if not heard or not expected_phrase:
        return False
    h = " ".join(heard.casefold().split())
    e = " ".join(expected_phrase.casefold().split())
    # Exact match after normalisation.
    if h == e:
        return True
    # Allow leading/trailing noise words while keeping the core phrase.
    core_words = e.split()
    heard_words = h.split()
    # Reject if the core phrase is completely absent.
    core_str = " ".join(core_words)
    if core_str not in h:
        return False
    # Accept if no more than 4 extra words surround the core.
    extra = len(heard_words) - len(core_words)
    return 0 <= extra <= 4


# Tools that may use a simple voiced yes/no.
_VOICE_SIMPLE_TOOLS = frozenset({"open_app", "write_note", "write_textedit_document"})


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
        record_security_event(
            "approval_requested", operation=tool_name,
            request_id=request_id, decision="pending",
            source="voice" if voice_confirm.ask else "typed",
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
        # Voice path
        # ------------------------------------------------------------------
        if voice_confirm.ask is not None:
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
        # Typed path
        # ------------------------------------------------------------------
        print("\n========== ACTION APPROVAL ==========")
        print(f"Tool: {tool_name}")
        print(f"Arguments: {json.dumps(arguments, indent=2)}")
        print(f"Permission: {permission_level.value}")
        print("=====================================")

        try:
            accepted = self._ask_typed(tool_name, arguments, permission_level)
        except (EOFError, KeyboardInterrupt):
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="approval_interrupted", source="typed",
            )
            return None

        if not accepted:
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="typed_negative", source="typed",
            )
            print("Action rejected.")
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
        """Route to simple voiced yes/no or action-bound phrase confirmation."""

        is_sensitive = (permission_level == PermissionLevel.SENSITIVE)

        if not is_sensitive and tool_name in _VOICE_SIMPLE_TOOLS:
            # Simple yes/no question for moderate-risk tools.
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

        # Sensitive action — require an explicit action-bound phrase.
        # If the voice stack cannot deliver a reliable result, fail closed
        # and fall back to typed CONFIRM.
        phrase = _sensitive_phrase(tool_name, arguments)
        return self._ask_voice_sensitive(
            tool_name, arguments, phrase,
            request_id, policy_mode, policy_version,
        )

    def _simple_voice_question(self, tool_name: str, arguments: dict) -> str:
        if tool_name == "open_app":
            return f"Should I open {arguments.get('name', 'that application')}?"
        if tool_name in ("write_note", "write_textedit_document"):
            text = str(arguments.get("text", ""))
            print(f"\nText to write:\n{text}")
            if len(text) <= 150:
                return f"Should I write this in TextEdit: {text}?"
            return "Should I write the text shown on screen in TextEdit?"
        return f"Should I run {tool_name}?"

    def _ask_voice_sensitive(
        self,
        tool_name: str,
        arguments: dict,
        phrase: str,
        request_id: str,
        policy_mode: str,
        policy_version: str,
    ) -> bool:
        """Ask for the action-bound confirmation phrase by voice.

        Falls back to typed CONFIRM if the voice stack cannot collect input
        reliably (ImportError, OSError, timeout, empty transcript).
        """
        from assistant.voice import handsfree

        # Describe what will happen before asking.
        description = self._action_description(tool_name, arguments)
        instruction = (
            f"{description}. "
            f"To confirm, say: \"{phrase}\". "
            f"Say anything else to cancel."
        )
        print(f"\nSHWAN: {instruction}")

        try:
            from assistant.voice.tts import Speaker
            speaker = Speaker()
            speaker.speak(instruction, language="en")
        except Exception:
            pass  # TTS failure is non-fatal; the text prompt is still shown.

        try:
            pcm = handsfree.record_utterance(wait_seconds=12, silence_seconds=1.5)
            heard = ""
            if pcm:
                from assistant.voice import stt
                lang = "en"
                try:
                    from assistant.voice_language import default_language
                    lang = default_language()
                except Exception:
                    pass
                heard = stt.transcribe_pcm(pcm, lang).strip()
        except Exception as exc:
            print(f"[Voice sensitive confirmation failed: {type(exc).__name__}; "
                  f"falling back to typed confirmation]")
            return self._typed_sensitive_fallback(tool_name, request_id)

        print(f"You said: {heard or '(nothing)'}")

        if not heard:
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="voice_sensitive_empty", source="voice",
            )
            print("No response heard. Action cancelled.")
            return False

        # Explicit cancellation phrases.
        cancel_words = re.compile(
            r"\b(no|cancel|stop|don'?t|abort|never|nahi|nah)\b", re.I
        )
        if cancel_words.search(heard):
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="voice_sensitive_cancelled", source="voice",
            )
            print("Cancelled.")
            return False

        if _voice_sensitive_match(heard, phrase):
            return True

        # Did not match the required phrase.
        record_security_event(
            "approval_denied", operation=tool_name,
            request_id=request_id, decision="denied",
            reason_code="voice_sensitive_phrase_mismatch", source="voice",
        )
        print(
            f"The confirmation phrase was not recognised. "
            f"Expected: \"{phrase}\". Action cancelled."
        )
        return False

    def _typed_sensitive_fallback(self, tool_name: str, request_id: str) -> bool:
        """Typed CONFIRM as the secure fallback when voice is unreliable."""
        print("\nWARNING: This is a sensitive action. Voice confirmation failed.")
        try:
            response = input("Type CONFIRM to authorize this action: ")
        except (EOFError, KeyboardInterrupt):
            record_security_event(
                "approval_denied", operation=tool_name,
                request_id=request_id, decision="denied",
                reason_code="strong_confirmation_interrupted", source="typed_fallback",
            )
            return False
        if response.strip() == "CONFIRM":
            return True
        record_security_event(
            "approval_denied", operation=tool_name,
            request_id=request_id, decision="denied",
            reason_code="strong_confirmation_failed", source="typed_fallback",
        )
        print("Strong confirmation rejected.")
        return False

    @staticmethod
    def _action_description(tool_name: str, arguments: dict) -> str:
        if tool_name == "create_apple_note":
            title = arguments.get("title", "")
            body = arguments.get("body", "")[:60]
            return f"I will create a note in Apple Notes titled \"{title}\" with content: {body}"
        if tool_name in ("write_note", "write_textedit_document"):
            text = str(arguments.get("text", ""))[:60]
            return f"I will create a TextEdit document with: {text}"
        if tool_name == "set_reminder":
            return f"I will create a reminder: {arguments.get('title', '')}"
        if tool_name == "search_files":
            return f"I will search your files for: {arguments.get('query', '')}"
        if tool_name == "delete_memory":
            return f"I will permanently delete memory {arguments.get('memory_id', '')}"
        return f"I will run {tool_name}"

    # ------------------------------------------------------------------
    # Typed confirmation helpers
    # ------------------------------------------------------------------

    def _ask_typed(
        self,
        tool_name: str,
        arguments: dict,
        permission_level: PermissionLevel,
    ) -> bool:
        if permission_level == PermissionLevel.RESTRICTED:
            response = input("Approve this action? (yes/no): ")
            return response.strip().lower() == "yes"

        if permission_level == PermissionLevel.SENSITIVE:
            print("\nWARNING: This is a sensitive action.")
            response = input("Type CONFIRM to authorize this action: ")
            if response.strip() != "CONFIRM":
                record_security_event(
                    "approval_denied", operation=tool_name,
                    request_id="n/a", decision="denied",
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
