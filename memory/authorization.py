"""One-use, request-bound authorization for persistent memory writes."""

from dataclasses import dataclass
import hashlib
import json
import secrets
import threading

from security.audit import record_security_event


@dataclass(frozen=True)
class MemoryWriteGrant:
    operation: str
    request_hash: str
    token: str
    source: str


_lock = threading.Lock()
_pending = {}


def _request_hash(operation, request):
    try:
        encoded = json.dumps({"operation": operation, "request": request},
                             sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Memory write request is not safely serializable.") from exc
    return hashlib.sha256(encoded).hexdigest()


def authorize_memory_write(operation, request, *, approved, source="user"):
    """Issue a single-use grant after a caller has obtained user approval."""
    if not isinstance(operation, str) or not operation:
        raise ValueError("Invalid memory write operation.")
    record_security_event("authorization_requested", operation=operation,
                          decision="pending", source=source)
    if approved is not True:
        record_security_event("authorization_denied", operation=operation,
                              decision="denied", reason_code="user_not_approved",
                              source=source)
        return None
    digest = _request_hash(operation, request)
    token = secrets.token_urlsafe(32)
    grant = MemoryWriteGrant(operation, digest, token, source)
    with _lock:
        _pending[token] = grant
    record_security_event("authorization_granted", operation=operation,
                          decision="approved", source=source)
    return grant


def consume_memory_write_grant(grant, operation, request):
    if not isinstance(grant, MemoryWriteGrant):
        return False
    with _lock:
        stored = _pending.pop(grant.token, None)
    if stored is not grant or grant.operation != operation:
        return False
    try:
        return grant.request_hash == _request_hash(operation, request)
    except ValueError:
        return False

