"""Trusted, one-use authorization capabilities for local SHWAN operations."""

from dataclasses import dataclass, field
import hashlib
import json
import secrets
import threading
import time
from uuid import uuid4

from security.audit import record_security_event


@dataclass(frozen=True)
class AuthorizationGrant:
    grant_id: str
    request_id: str
    operation: str
    resource_id: str | int | None
    request_hash: str
    expires_at: float
    source: str
    policy_version: str | None = None
    _token: str = field(default="", repr=False)


_PENDING: dict[str, AuthorizationGrant] = {}
_LOCK = threading.RLock()
GRANT_TTL_SECONDS = 60
_MAINTENANCE_OPERATIONS = {
    "update_memory_metadata", "update_memory_embedding", "initialize_memory_schema",
    "operator_embedding_rebuild", "initialize_task_schema",
    "migrate_memory_schema_v3",
}


def _hash(operation, resource_id, request, request_id, policy_version):
    encoded = json.dumps(
        {"operation": operation, "resource_id": resource_id, "request": request,
         "request_id": request_id, "policy_version": policy_version},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _issue(operation, resource_id, request, request_id, source, policy_version=None):
    token = secrets.token_urlsafe(32)
    grant = AuthorizationGrant(
        grant_id=uuid4().hex, request_id=request_id, operation=operation,
        resource_id=resource_id,
        request_hash=_hash(operation, resource_id, request, request_id, policy_version),
        expires_at=time.monotonic() + GRANT_TTL_SECONDS, source=source,
        policy_version=policy_version, _token=token,
    )
    with _LOCK:
        _PENDING[token] = grant
    return grant


def request_user_approval(operation, request, prompt, *, spoken_prompt=None, resource_id=None,
                          request_id=None, strong=False, source="typed",
                          policy_version=None):
    """Ask the user and return a grant only after a clear, completed response."""
    if not isinstance(operation, str) or not operation:
        raise ValueError("Invalid authorization operation.")
    request_id = request_id or uuid4().hex
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Invalid request identity.")
    from assistant.voice import confirm as voice_confirm
    use_voice = not strong and voice_confirm.ask is not None
    effective_source = "voice" if (use_voice and source == "typed") else source
    record_security_event("authorization_requested", operation=operation,
                          request_id=request_id, decision="pending",
                          source=effective_source, policy_version=policy_version)
    try:
        if use_voice:
            approved = bool(voice_confirm.ask(spoken_prompt or prompt))
        elif not strong:
            approved = input(f"{prompt} [y/N] ").strip().casefold() in ("y", "yes")
        else:
            print(prompt)
            approved = input("Type CONFIRM to authorize: ").strip() == "CONFIRM"
    except (Exception, KeyboardInterrupt):
        approved = False
    if not approved:
        record_security_event("authorization_denied", operation=operation,
                              request_id=request_id, decision="denied",
                              reason_code="not_approved_or_interrupted",
                              source=effective_source, policy_version=policy_version)
        return None
    grant = _issue(operation, resource_id, request, request_id,
                   effective_source, policy_version)
    record_security_event("authorization_granted", operation=operation,
                          request_id=request_id, decision="approved",
                          source=effective_source, policy_version=policy_version,
                          grant_id=grant.grant_id)
    return grant


def _request_maintenance_grant(operation, request, *, resource_id=None, reason):
    if operation not in _MAINTENANCE_OPERATIONS or reason not in {
        "startup_metadata_backfill", "startup_embedding_backfill", "schema_initialization",
        "operator_embedding_rebuild", "task_schema_initialization",
        "schema_v3_migration",
    }:
        raise PermissionError("This maintenance operation is not authorized.")
    request_id = uuid4().hex
    record_security_event("authorization_requested", operation=operation,
                          request_id=request_id, decision="approved",
                          reason_code=reason, source="maintenance")
    grant = _issue(operation, resource_id, request, request_id, "maintenance")
    record_security_event("authorization_granted", operation=operation,
                          request_id=request_id, decision="approved", source="maintenance",
                          reason_code=reason, grant_id=grant.grant_id)
    return grant


def consume_authorization(grant, operation, request, *, resource_id=None,
                          request_id=None, policy_version=None):
    if not isinstance(grant, AuthorizationGrant):
        return False
    with _LOCK:
        stored = _PENDING.pop(grant._token, None)
    if stored is not grant:
        return False
    if time.monotonic() >= grant.expires_at:
        return False
    if (grant.operation != operation or grant.resource_id != resource_id or
            (request_id is not None and grant.request_id != request_id) or
            grant.policy_version != policy_version):
        return False
    try:
        return grant.request_hash == _hash(
            operation, resource_id, request, grant.request_id, policy_version
        )
    except (TypeError, ValueError):
        return False

