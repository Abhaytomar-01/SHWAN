"""macOS actions. No shell is used, and every tool needs the user's approval."""
import re
import subprocess
from pathlib import Path

from tools.permissions import PermissionLevel
from tools.registry import ToolDefinition
from tools.policy import ActionRisk

SEARCH_FOLDERS = ("Desktop", "Documents", "Downloads")

REMINDER_SCRIPT = """on run argv
    set minutesLater to (item 2 of argv) as integer
    tell application "Reminders"
        if minutesLater > 0 then
            make new reminder with properties {name:(item 1 of argv), remind me date:((current date) + minutesLater * 60)}
        else
            make new reminder with properties {name:(item 1 of argv)}
        end if
    end tell
end run"""

# Creates an unsaved TextEdit document — does NOT touch Apple Notes.
TEXTEDIT_SCRIPT = """on run argv
    set noteText to item 1 of argv
    tell application "TextEdit"
        activate
        make new document with properties {text:noteText}
    end tell
end run"""

# Creates a real note inside Apple Notes using the "On My Mac" account.
APPLE_NOTES_SCRIPT = """on run argv
    set noteTitle to item 1 of argv
    set noteBody to item 2 of argv
    tell application "Notes"
        activate
        tell account "On My Mac"
            make new note with properties {name:noteTitle, body:noteBody}
        end tell
    end tell
end run"""

# Fall-back when "On My Mac" account is unavailable: use the default account.
APPLE_NOTES_DEFAULT_ACCOUNT_SCRIPT = """on run argv
    set noteTitle to item 1 of argv
    set noteBody to item 2 of argv
    tell application "Notes"
        activate
        make new note with properties {name:noteTitle, body:noteBody}
    end tell
end run"""


def _run(command):
    subprocess.run(command, check=True, capture_output=True, timeout=30)


APP_FOLDERS = ("/Applications", "/System/Applications",
               "/System/Applications/Utilities")


def find_app_name(name, folders=APP_FOLDERS):
    """Match e.g. "photobooth" to the installed "Photo Booth"."""
    wanted = name.replace(" ", "").casefold()
    for folder in folders:
        for app in Path(folder).glob("*.app"):
            if app.stem.replace(" ", "").casefold() == wanted:
                return app.stem
    return name


# Explicit well-known aliases.  "notepad" on macOS is NOT Apple Notes.
_APP_ALIASES = {
    "notepad": "TextEdit",
    "text editor": "TextEdit",
    "apple notes": "Notes",
    "notes app": "Notes",
}


def open_app(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .+&'-]{0,60}", name):
        raise ValueError("Invalid application name.")
    name = _APP_ALIASES.get(name.casefold(), name)
    name = find_app_name(name)
    _run(["open", "-a", name])
    return {"opened": name}


def write_textedit_document(text):
    """Create a new, unsaved TextEdit document with the supplied text.

    This action targets TextEdit only.  It never creates an Apple Notes note.
    The document is not saved to disk until the user saves it manually.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 10_000:
        raise ValueError("Provide between 1 and 10 000 characters of document text.")
    _run(["osascript", "-e", TEXTEDIT_SCRIPT, text])
    return {
        "application": "TextEdit",
        "created": "unsaved_document",
        "characters": len(text),
        "saved_to_disk": False,
    }


def write_note(text):
    """Backwards-compatible alias for write_textedit_document.

    Kept so that existing callers referencing 'write_note' continue to work.
    Always targets TextEdit; never creates an Apple Notes note.
    """
    return write_textedit_document(text)


def create_apple_note(title, body):
    """Create a real note inside Apple Notes.

    Uses the "On My Mac" account first; falls back to the default account if
    that account is not present.  Returns a structured result that explicitly
    names the target application so callers can distinguish it from TextEdit.

    Does not claim success unless the AppleScript command completed without
    raising an exception.
    """
    if not isinstance(title, str) or len(title.strip()) == 0 or len(title) > 500:
        raise ValueError("Title must be between 1 and 500 characters.")
    if not isinstance(body, str) or len(body.strip()) == 0 or len(body) > 50_000:
        raise ValueError("Body must be between 1 and 50 000 characters.")

    title = title.strip()
    body = body.strip()

    try:
        _run(["osascript", "-e", APPLE_NOTES_SCRIPT, title, body])
    except subprocess.CalledProcessError:
        # First attempt failed — try the default-account script.
        _run(["osascript", "-e", APPLE_NOTES_DEFAULT_ACCOUNT_SCRIPT, title, body])

    return {
        "application": "Notes",
        "created": "note",
        "title": title,
        "characters": len(body),
        # Apple Notes does not expose a programmatic confirmation of the new
        # note's ID without an additional query; we report the creation call
        # succeeded but cannot independently verify the note exists.
        "verified": False,
        "verification_note": (
            "The AppleScript create command completed without error. "
            "Independent verification of note existence is not available "
            "through this interface."
        ),
    }


def search_files(query, home=None):
    """Match file names only; file contents are never read."""
    needle = query.strip().casefold()
    if len(needle) < 2:
        raise ValueError("Search text is too short.")
    home = Path(home) if home else Path.home()
    found = []
    for folder in SEARCH_FOLDERS:
        for path in (home / folder).rglob("*"):
            relative = path.relative_to(home)
            if any(part.startswith(".") or part in ("node_modules", "__pycache__")
                   for part in relative.parts):
                continue
            if needle in path.name.casefold() and path.is_file():
                found.append(str(relative))
                if len(found) == 20:
                    return {"files": found, "truncated": True}
    return {"files": found, "truncated": False}


def set_reminder(title, minutes=0):
    if not title.strip() or len(title) > 200 or not 0 <= minutes <= 525600:
        raise ValueError("Invalid reminder.")
    _run(["osascript", "-e", REMINDER_SCRIPT, title.strip(), str(minutes)])
    return {"reminder": title.strip(), "minutes": minutes}


def register_mac_tools(registry):
    text = {"type": "string"}
    for name, description, handler, properties, required, handler_risk in (
        ("open_app", "Open an application on this Mac by name.", open_app,
         {"name": text}, ["name"], ActionRisk.MODERATE),
        ("write_textedit_document",
         "Create a new unsaved TextEdit document with the supplied text. "
         "This targets TextEdit only, not Apple Notes.",
         write_textedit_document, {"text": text}, ["text"], ActionRisk.HIGH),
        # Legacy alias kept so that existing approval records and note_commands.py
        # continue to work during the migration period.
        ("write_note",
         "Create a new unsaved TextEdit document. "
         "Legacy alias for write_textedit_document; targets TextEdit only.",
         write_note, {"text": text}, ["text"], ActionRisk.HIGH),
        ("create_apple_note",
         "Create a real note in Apple Notes with a title and body text.",
         create_apple_note,
         {"title": text, "body": text}, ["title", "body"], ActionRisk.HIGH),
        ("search_files", "Find files by name in Desktop, Documents and Downloads.",
         search_files, {"query": text}, ["query"], ActionRisk.HIGH),
        ("set_reminder", "Create a reminder. minutes is how long from now; 0 means no alert time.",
         set_reminder, {"title": text, "minutes": {"type": "integer"}}, ["title"], ActionRisk.HIGH),
    ):
        registry.register(ToolDefinition(
            name=name, description=description, handler=handler,
            parameters={"type": "object", "properties": properties, "required": required},
            permission_level=PermissionLevel.RESTRICTED,
            risk=handler_risk,
        ))
