"""Recognize explicit TextEdit/Notepad requests from typed or spoken text."""
import re


def note_command(message):
    text = message.strip()
    match = re.fullmatch(
        r"(?:please\s+)?(?:open|launch)\s+(?:the\s+)?"
        r"(?:notepad|text\s*edit|text editor)"
        r"(?:\s+(?:and\s+)?(?:write down|type in|write|type)\b\s*[:,-]?\s*(.*))?[.!?]?",
        text, re.I | re.S,
    )
    if not match:
        return None
    content = match.group(1)
    if content is None:
        return "open_app", {"name": "TextEdit"}
    content = content.strip()
    content = re.sub(r"^(?:this|the following)\s*[:,]\s*", "", content, flags=re.I)
    if len(content) >= 2 and (content[0], content[-1]) in {
        ('"', '"'), ("“", "”"), ("'", "'"),
    }:
        content = content[1:-1]
    if not content or content.casefold() in ("this", "the following"):
        return "need_text", {}
    return "write_note", {"text": content}
