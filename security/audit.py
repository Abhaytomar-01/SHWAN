"""Privacy-minimized JSONL audit with a local hash chain.

The chain detects edits, interior deletion and truncation relative to the
remaining file. It cannot detect replacement of the entire file or rollback to
an older complete copy by a process with filesystem access.
"""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from uuid import uuid4


_DEFAULT_AUDIT_PATH = (Path.home() / "Library" / "Application Support" / "SHWAN"
                       / "security-events.jsonl")
AUDIT_PATH = Path(os.environ.get("SHWAN_SECURITY_AUDIT_PATH", str(_DEFAULT_AUDIT_PATH)))
_lock = threading.RLock()
_GENESIS = "0" * 64
_LABEL = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _safe_label(value):
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else None


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _verify_bytes(raw):
    previous = _GENESIS
    count = 0
    if raw and not raw.endswith(b"\n"):
        return False, count, previous
    for line in raw.splitlines():
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                return False, count, previous
            event_hash = record.pop("event_hash")
            if record.get("previous_hash") != previous:
                return False, count, previous
            expected = hashlib.sha256(_canonical(record).encode("utf-8")).hexdigest()
            if not isinstance(event_hash, str) or event_hash != expected:
                return False, count, previous
            previous = event_hash
            count += 1
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            return False, count, previous
    return True, count, previous


def verify_audit_log():
    """Return integrity status without returning any event contents."""
    with _lock:
        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(AUDIT_PATH, flags)
            with os.fdopen(descriptor, "rb") as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
                raw = stream.read()
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except FileNotFoundError:
            return {"valid": True, "events": 0, "last_hash": _GENESIS}
    valid, count, previous = _verify_bytes(raw)
    return {"valid": valid, "events": count, "last_hash": previous if valid else None}


def record_security_event(event, *, operation=None, subject_id=None,
                          request_id=None, grant_id=None, decision=None,
                          reason_code=None, result=None, source=None,
                          policy_mode=None, policy_version=None):
    """Append one event. Raw content and arbitrary caller strings are excluded."""
    event = _safe_label(event)
    if event is None:
        raise ValueError("Invalid security event type.")
    if subject_id is not None and type(subject_id) is not int:
        subject_id = None
    if request_id is not None and not _safe_label(request_id):
        request_id = None
    if grant_id is not None and not _safe_label(grant_id):
        grant_id = None
    fields = {
        "event_id": uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        "request_id": request_id,
        "grant_id": grant_id,
        "operation": _safe_label(operation),
        "subject_id": subject_id,
        "decision": _safe_label(decision),
        "reason_code": _safe_label(reason_code),
        "result": _safe_label(result),
        "source": _safe_label(source),
        "policy_mode": _safe_label(policy_mode),
        "policy_version": _safe_label(policy_version),
    }
    with _lock:
        AUDIT_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if AUDIT_PATH == _DEFAULT_AUDIT_PATH:
            os.chmod(AUDIT_PATH.parent, 0o700)
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(AUDIT_PATH, flags, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise RuntimeError("Security audit log is not a regular file.")
            os.fchmod(descriptor, 0o600)
            with os.fdopen(os.dup(descriptor), "r+b") as stream:
                stream.seek(0)
                raw = stream.read()
                valid, _, previous = _verify_bytes(raw)
                if not valid:
                    raise RuntimeError("Security audit log integrity check failed; operation blocked.")
                fields["previous_hash"] = previous
                fields["event_hash"] = hashlib.sha256(
                    _canonical(fields).encode("utf-8")
                ).hexdigest()
                encoded = (_canonical(fields) + "\n").encode("utf-8")
                offset = 0
                while offset < len(encoded):
                    offset += os.write(descriptor, encoded[offset:])
                os.fsync(descriptor)
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

