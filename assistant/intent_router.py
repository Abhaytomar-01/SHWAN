"""Deterministic intent routing — no model calls for recognised patterns.

App-launch routing uses a two-stage gate:
  1. Command detection  — does the utterance express a launch intent?
  2. Discussion filter  — is this actually a question or discussion about the app?

Stage 2 must veto stage 1 to avoid false positives such as "What is Safari?"
"""

import re


# ---------------------------------------------------------------------------
# App name normalisation table
# Every entry maps one or more spoken aliases to the canonical installed name.
# "notepad" on macOS always maps to TextEdit, never to Apple Notes.
# ---------------------------------------------------------------------------
_APP_ALIASES: dict[str, str] = {
    "safari": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "firefox": "Firefox",
    "photo booth": "Photo Booth",
    "photobooth": "Photo Booth",
    "notes": "Notes",
    "apple notes": "Notes",
    "notes app": "Notes",
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "notepad": "TextEdit",          # macOS has no Notepad; TextEdit is the equivalent
    "text editor": "TextEdit",
    "finder": "Finder",
    "system settings": "System Settings",
    "system preferences": "System Settings",
    "settings": "System Settings",
    "terminal": "Terminal",
    "iterm": "iTerm2",
    "iterm2": "iTerm2",
    "mail": "Mail",
    "messages": "Messages",
    "facetime": "FaceTime",
    "calendar": "Calendar",
    "reminders": "Reminders",
    "photos": "Photos",
    "music": "Music",
    "podcasts": "Podcasts",
    "maps": "Maps",
    "news": "News",
    "stocks": "Stocks",
    "weather": "Weather",
    "calculator": "Calculator",
    "preview": "Preview",
    "xcode": "Xcode",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "slack": "Slack",
    "discord": "Discord",
    "zoom": "Zoom",
    "spotify": "Spotify",
    "vlc": "VLC",
    "whatsapp": "WhatsApp",
    "telegram": "Telegram",
    "1password": "1Password",
    "notion": "Notion",
    "obsidian": "Obsidian",
    "cursor": "Cursor",
}

# Build a sorted-longest-first regex alternation so "apple notes" matches
# before "notes" and "photo booth" before "photo".
_ALIAS_PATTERN = "|".join(
    re.escape(k) for k in sorted(_APP_ALIASES, key=len, reverse=True)
)

# Verbs that express a launch intent.
_LAUNCH_VERBS = (
    r"open(?:\s+up)?|launch|start(?:\s+up)?|run|fire\s+up|bring\s+up|get\s+me"
)

# Full command patterns — allow polite wrappers and mild frustration markers.
_COMMAND_PATTERNS = [
    # "open Safari" / "please open Safari" / "can you open Safari?"
    rf"^(?:(?:just|please|can\s+you|could\s+you|will\s+you|would\s+you)\s+)?"
    rf"(?:just\s+)?(?:{_LAUNCH_VERBS})\s+(?:the\s+)?({_ALIAS_PATTERN})(?:\s+(?:app(?:lication)?|for\s+me))?\s*[.!?]*$",

    # "open the Safari application"
    rf"^(?:(?:just|please|can\s+you|could\s+you|will\s+you|would\s+you)\s+)?"
    rf"(?:{_LAUNCH_VERBS})\s+the\s+({_ALIAS_PATTERN})\s+(?:app(?:lication)?|program|software)\s*[.!?]*$",

    # "Safari please open" / "Safari, open" (inverted phrasing)
    rf"^({_ALIAS_PATTERN})[,.]?\s+(?:please\s+)?(?:{_LAUNCH_VERBS})\s*[.!?]*$",

    # "I want you to open Safari"
    rf"^i\s+(?:want|need)\s+(?:you\s+)?(?:to\s+)?(?:{_LAUNCH_VERBS})\s+(?:the\s+)?({_ALIAS_PATTERN})\s*[.!?]*$",
]

# Patterns that signal the user is discussing or asking about an app,
# not commanding it to open.  Any match vetoes the command patterns.
_DISCUSSION_PATTERNS = [
    r"\bwhat\s+is\b",
    r"\bwhat's\b",
    r"\bhow\s+(?:do|does|can|to|would)\b",
    r"\bwhy\s+(?:is|does|would|should)\b",
    r"\bexplain\b",
    r"\btell\s+me\s+about\b",
    r"\bis\s+(?:safari|chrome|firefox|notes|textedit|photo\s+booth|finder|terminal)\s+(?:installed|available|good|better|safe)\b",
    r"\bi\s+(?:used|was\s+using|tried|think|like|love|hate|prefer)\b",
    r"\bdo\s+you\s+(?:know|think|recommend)\b",
    r"\bcan\s+(?:safari|chrome|notes|textedit)\b",
    r"\bcompare\b",
    r"\bdifference\b",
    r"\bbetter\s+than\b",
    r"\bwhen\s+(?:should|do)\b",
    r"\bshould\s+i\s+use\b",
    r"\bwhich\s+(?:app|browser|application)\b",
]


def _extract_app_name(text: str) -> str | None:
    """Return the canonical app name if the text matches a command pattern."""
    for pattern in _COMMAND_PATTERNS:
        match = re.search(pattern, text, re.I)
        if match:
            # Find the first non-None group (alias captured).
            alias = next((g for g in match.groups() if g is not None), None)
            if alias:
                return _APP_ALIASES.get(alias.casefold(), alias.title())
    return None


def _is_discussion(text: str) -> bool:
    """Return True when the text looks like a question or discussion."""
    return any(re.search(p, text, re.I) for p in _DISCUSSION_PATTERNS)


def _is_app_launch_intent(text: str) -> str | None:
    """Return canonical app name if text is an unambiguous launch command."""
    if _is_discussion(text):
        return None
    return _extract_app_name(text)


class IntentRouter:

    def __init__(self, registry):
        self.registry = registry

        self.intent_patterns = {

            "get_time": [
                r"\bwhat time is it\b",
                r"\bcurrent time\b",
                r"\btell me the time\b",
                r"\btime right now\b",
                r"\bwhat's the time\b",
                r"\bwhat is the time\b",
                r"\bcurrent date and time\b",
            ],

            "exit": [
                r"\bi want to exit\b",
                r"\bi want to quit\b",
                r"\bexit shwan\b",
                r"\bclose shwan\b",
                r"\bquit shwan\b",
                r"\bshut down shwan\b",
                r"\bterminate shwan\b",
                r"\bplease exit\b",
                r"\bplease quit\b",
                r"\bi am done for now\b",
                r"\blet me leave\b",
            ],
        }

    def recognize(self, user_input: str) -> dict | None:

        if not isinstance(user_input, str):
            return None

        text = user_input.lower().strip()

        # --- Exit negation guard ----------------------------------------
        exit_negations = [
            r"\bdon't exit\b",
            r"\bdo not exit\b",
            r"\bdon't quit\b",
            r"\bdo not quit\b",
            r"\bnot ready to exit\b",
            r"\bwhat happens if i exit\b",
            r"\bwhat happens when i exit\b",
        ]
        if any(re.search(p, text) for p in exit_negations):
            return None

        # --- Deterministic app-launch routing ---------------------------
        # Checked before the generic pattern loop so that obvious commands
        # never reach the LLM planner.
        app_name = _is_app_launch_intent(text)
        if app_name and self.registry.exists("open_app"):
            return {
                "intent": "tool",
                "tool_name": "open_app",
                "arguments": {"name": app_name},
                "route": "deterministic_app_launch",
            }

        # --- Generic pattern matching ------------------------------------
        for tool_name, patterns in self.intent_patterns.items():

            if tool_name == "exit":
                for pattern in patterns:
                    if re.search(pattern, text):
                        return {"intent": "exit"}
                continue

            if not self.registry.exists(tool_name):
                continue

            for pattern in patterns:
                if re.search(pattern, text):
                    return {
                        "intent": "tool",
                        "tool_name": tool_name,
                        "arguments": {},
                        "route": "deterministic_pattern",
                    }

        return None
