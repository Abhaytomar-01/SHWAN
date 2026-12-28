"""Milestone 2 — Group A: Intent recognition tests.

Tests that app-launch commands are routed deterministically and that
discussions/questions about apps are NOT misclassified as commands.
"""
import unittest
from unittest.mock import MagicMock

from assistant.intent_router import IntentRouter, _is_app_launch_intent


def _router():
    registry = MagicMock()
    registry.exists.return_value = True
    return IntentRouter(registry)


class AppLaunchCommandTests(unittest.TestCase):
    """Commands that MUST be recognised as app-launch intents."""

    def _assert_launches(self, text, expected_app=None):
        result = _router().recognize(text)
        self.assertIsNotNone(result, f"Expected app-launch intent for: {text!r}")
        self.assertEqual(result["intent"], "tool")
        self.assertEqual(result["tool_name"], "open_app")
        if expected_app:
            self.assertEqual(result["arguments"]["name"], expected_app,
                             f"Wrong app for: {text!r}")

    def test_open_safari(self):
        self._assert_launches("Open Safari.", "Safari")

    def test_launch_safari(self):
        self._assert_launches("Launch Safari.", "Safari")

    def test_please_open_safari(self):
        self._assert_launches("Please open Safari.", "Safari")

    def test_can_you_open_safari(self):
        self._assert_launches("Can you open Safari?", "Safari")

    def test_just_open_safari(self):
        self._assert_launches("Just open Safari.", "Safari")

    def test_open_apple_notes(self):
        self._assert_launches("Open Apple Notes.", "Notes")

    def test_open_notes(self):
        self._assert_launches("Open Notes.", "Notes")

    def test_open_textedit(self):
        self._assert_launches("Open TextEdit.", "TextEdit")

    def test_open_photo_booth(self):
        self._assert_launches("Open Photo Booth.", "Photo Booth")

    def test_open_photobooth(self):
        self._assert_launches("Open photobooth.", "Photo Booth")

    def test_open_finder(self):
        self._assert_launches("Open Finder.", "Finder")

    def test_open_terminal(self):
        self._assert_launches("Open Terminal.", "Terminal")

    def test_open_system_settings(self):
        self._assert_launches("Open System Settings.", "System Settings")

    def test_open_chrome(self):
        self._assert_launches("Open Google Chrome.", "Google Chrome")

    def test_launch_notes_please(self):
        self._assert_launches("Please start Notes.", "Notes")

    def test_open_the_photos_app(self):
        self._assert_launches("Open the Photos application.", "Photos")

    def test_notepad_maps_to_textedit(self):
        """'Notepad' on macOS is TextEdit — not Apple Notes."""
        self._assert_launches("Open Notepad.", "TextEdit")

    def test_mild_frustration_still_launches(self):
        """Frustration markers must not suppress the command."""
        self._assert_launches("Just open the Safari.", "Safari")


class AppDiscussionTests(unittest.TestCase):
    """Sentences that must NOT trigger an app-launch intent."""

    def _assert_no_launch(self, text):
        result = _is_app_launch_intent(text.lower())
        self.assertIsNone(result, f"Should NOT be an app-launch command: {text!r}")

    def test_what_is_safari(self):
        self._assert_no_launch("What is Safari?")

    def test_is_safari_installed(self):
        self._assert_no_launch("Is Safari installed?")

    def test_i_used_safari_yesterday(self):
        self._assert_no_launch("I used Safari yesterday.")

    def test_how_does_safari_work(self):
        self._assert_no_launch("Can you explain how Safari works?")

    def test_compare_browsers(self):
        self._assert_no_launch("Which browser is better, Safari or Chrome?")

    def test_should_i_use_notes(self):
        self._assert_no_launch("Should I use Notes or Reminders?")

    def test_what_is_textedit(self):
        self._assert_no_launch("What is TextEdit?")

    def test_do_you_know_safari(self):
        self._assert_no_launch("Do you know Safari?")


class NotepadAliasTests(unittest.TestCase):
    def test_notepad_is_textedit_not_notes(self):
        """'Open Notepad' must resolve to TextEdit, never to Apple Notes."""
        result = _router().recognize("Open Notepad.")
        self.assertIsNotNone(result)
        self.assertEqual(result["arguments"]["name"], "TextEdit")
        self.assertNotEqual(result["arguments"]["name"], "Notes")

    def test_apple_notes_is_notes_not_textedit(self):
        result = _router().recognize("Open Apple Notes.")
        self.assertIsNotNone(result)
        self.assertEqual(result["arguments"]["name"], "Notes")
        self.assertNotEqual(result["arguments"]["name"], "TextEdit")


if __name__ == "__main__":
    unittest.main()
