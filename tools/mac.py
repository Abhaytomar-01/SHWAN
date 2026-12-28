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

NOTE_SCRIPT = """on run argv
    set noteText to item 1 of argv
    tell application "TextEdit"
        activate
        make new document with properties {text:noteText}
    end tell
end run"""


def _run(command):
    subprocess.run(command, check=True, capture_output=True, timeout=30)


APP_FOLDERS = ("/Applications", "/System/Applications",
               "/System/Applications/Utilities")


def find_app_name(name, folders=APP_FOLDERS):
    """Match "photobooth" to the installed "Photo Booth"."""
    wanted = name.replace(" ", "").casefold()
    for folder in folders:
        for app in Path(folder).glob("*.app"):
            if app.stem.replace(" ", "").casefold() == wanted:
                return app.stem
    return name


def open_app(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .+&'-]{0,60}", name):
        raise ValueError("Invalid application name.")
    name = {"notepad": "TextEdit", "text editor": "TextEdit"}.get(
        name.casefold(), name
    )
    name = find_app_name(name)
    _run(["open", "-a", name])
    return {"opened": name}


def write_note(text):
    """Create a new, unsaved TextEdit document with the supplied text."""
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        raise ValueError("Provide between 1 and 10000 characters of note text.")
    _run(["osascript", "-e", NOTE_SCRIPT, text])
    return {"created": "TextEdit", "characters": len(text)}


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
        ("write_note", "Create a new unsaved TextEdit document with the supplied text.",
         write_note, {"text": text}, ["text"], ActionRisk.HIGH),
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
