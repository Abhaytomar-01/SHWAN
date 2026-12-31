"""Pure rules for forgetting, finishing, expiring and replacing facts."""
import re
from datetime import datetime, timedelta

from .normalization import normalize_text, tokens


def is_current(record, now=None):
    status = record.get("status") or "current"
    if status in ("past", "archived", "soft_deleted", "superseded"):
        return False
    if status.startswith("temporary:"):
        try:
            return (now or datetime.now()) < datetime.fromisoformat(status[10:])
        except ValueError:
            return False
    return True


def temporary_status(message, now=None):
    text = message.casefold()
    days = 8 if "week" in text else 2 if "tomorrow" in text else 1
    return "temporary:" + ((now or datetime.now()) + timedelta(days=days)).isoformat()


def forget_target(message):
    match = re.match(r"\s*(?:please\s+)?forget\s+(?:that\s+|about\s+)?(.+?)[.!]*\s*$",
                     message, re.IGNORECASE)
    if not match or match.group(1).casefold() in ("it", "this", "that"):
        return None
    return match.group(1)


def finished_target(message):
    match = re.match(
        r"\s*i(?:\s+have|'ve|’ve)?\s+(?:finished|completed|stopped|quit)\s+"
        r"(?:learning|studying)\s+(.+?)[.!]*\s*$", message, re.IGNORECASE)
    return match.group(1) if match else None


def mentions(record, target):
    """True when the target names this record's value, or all its words are in it."""
    wanted = normalize_text(target).rstrip(".")
    value = normalize_text(record.get("value") or "").rstrip(".")
    if value and re.search(rf"(?<![\w+#]){re.escape(value)}(?![\w+#])", wanted):
        return True
    words = {w.rstrip(".") for w in tokens(target)}
    content_words = {w.rstrip(".") for w in tokens(record.get("content") or "")}
    return bool(words) and words <= content_words


def conflicts(fact, records):
    """Single-valued attributes that already hold a different current value."""
    attribute = fact["attribute"]
    if attribute != "name" and not attribute.startswith("favourite "):
        return []
    return [
        r for r in records
        if r.get("attribute") == attribute and is_current(r)
        and normalize_text(r.get("value") or "") != normalize_text(fact["value"])
    ]
