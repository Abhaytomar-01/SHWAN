"""Append-only, privacy-minimized security event recording."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading


AUDIT_PATH = (Path.home() / "Library" / "Application Support" / "SHWAN"
              / "security-events.jsonl")
_lock = threading.Lock()


def _label(value):
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", value):
        return value
    return "unclassified"


def record_security_event(event, *, operation=None, subject_id=None,
                          decision=None, reason_code=None, source=None,
                          policy_mode=None, policy_version=None):
    """Record event metadata only. Callers must never pass content or secrets."""
    if not isinstance(event, str) or not event:
        raise ValueError("A security event name is required.")
    fields = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": _label(event) or "unclassified",
        "operation": _label(operation),
        "subject_id": subject_id if type(subject_id) in (str, int) else None,
        "decision": decision,
        "reason_code": _label(reason_code),
        "source": _label(source),
        "policy_mode": _label(policy_mode),
        "policy_version": _label(policy_version),
    }
    record = json.dumps(fields, sort_keys=True, separators=(",", ":")) + "\n"
    with _lock:
        AUDIT_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(AUDIT_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                stream.write(record)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            # Close only if fdopen did not take ownership.
            try:
                os.close(descriptor)
            except OSError:
                pass
            raise

