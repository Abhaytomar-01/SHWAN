"""Milestone 2 — Group B: Application integration tests.

All macOS operations are mocked; no real app is launched.
"""
import subprocess
import unittest
from unittest.mock import patch, MagicMock

from tools import mac


class SafariLaunchTests(unittest.TestCase):
    @patch.object(mac, "_run")
    def test_open_safari_success(self, run):
        result = mac.open_app("Safari")
        run.assert_called_once()
        cmd = run.call_args[0][0]
        self.assertEqual(cmd, ["open", "-a", "Safari"])
        self.assertEqual(result["opened"], "Safari")

    @patch.object(mac, "_run", side_effect=subprocess.CalledProcessError(1, "open"))
    def test_open_app_not_installed(self, run):
        with self.assertRaises(subprocess.CalledProcessError):
            mac.open_app("NonExistentApp12345")


class AppleNotesTests(unittest.TestCase):
    @patch.object(mac, "_run")
    def test_create_note_calls_applescript(self, run):
        result = mac.create_apple_note("Test Title", "Test body content.")
        run.assert_called_once()
        cmd = run.call_args[0][0]
        self.assertIn("osascript", cmd)
        self.assertIn("Test Title", cmd)
        self.assertIn("Test body content.", cmd)

    @patch.object(mac, "_run")
    def test_create_note_returns_notes_application(self, run):
        result = mac.create_apple_note("My Note", "Some text.")
        self.assertEqual(result["application"], "Notes")
        self.assertEqual(result["created"], "note")
        self.assertEqual(result["title"], "My Note")

    @patch.object(mac, "_run")
    def test_create_note_reports_unverified(self, run):
        """Notes creation reports verified=False because we cannot confirm."""
        result = mac.create_apple_note("Note", "body")
        self.assertFalse(result["verified"])
        self.assertIn("not available", result["verification_note"].lower())

    @patch.object(mac, "_run",
                  side_effect=[subprocess.CalledProcessError(1, "osascript"), None])
    def test_create_note_fallback_to_default_account(self, run):
        """First attempt fails; fallback to default account script should succeed."""
        result = mac.create_apple_note("Title", "Body")
        self.assertEqual(run.call_count, 2)
        self.assertEqual(result["application"], "Notes")

    @patch.object(mac, "_run",
                  side_effect=subprocess.CalledProcessError(1, "osascript"))
    def test_create_note_both_scripts_fail(self, run):
        """Both scripts failing must raise, not silently succeed."""
        with self.assertRaises(subprocess.CalledProcessError):
            mac.create_apple_note("Title", "Body")

    def test_create_note_empty_title_raises(self):
        with self.assertRaises(ValueError):
            mac.create_apple_note("", "body")

    def test_create_note_empty_body_raises(self):
        with self.assertRaises(ValueError):
            mac.create_apple_note("title", "")


class TextEditTests(unittest.TestCase):
    @patch.object(mac, "_run")
    def test_write_textedit_document(self, run):
        result = mac.write_textedit_document("Hello World")
        run.assert_called_once()
        cmd = run.call_args[0][0]
        self.assertIn("TextEdit", " ".join(str(c) for c in cmd) + " " + str(cmd[-1]))
        self.assertEqual(result["application"], "TextEdit")
        self.assertEqual(result["created"], "unsaved_document")
        self.assertFalse(result["saved_to_disk"])

    @patch.object(mac, "_run")
    def test_write_note_legacy_alias(self, run):
        """write_note() is a backwards-compat alias for write_textedit_document."""
        result = mac.write_note("some text")
        run.assert_called_once()
        self.assertEqual(result["application"], "TextEdit")


class NotesAndTextEditSeparationTests(unittest.TestCase):
    @patch.object(mac, "_run")
    def test_create_apple_note_does_not_use_textedit_script(self, run):
        mac.create_apple_note("Note", "body")
        script = run.call_args[0][0]
        script_text = " ".join(str(c) for c in script)
        self.assertNotIn("TextEdit", script_text)

    @patch.object(mac, "_run")
    def test_write_textedit_does_not_use_notes(self, run):
        mac.write_textedit_document("text")
        script = run.call_args[0][0]
        script_text = " ".join(str(c) for c in script)
        self.assertNotIn("Notes", script_text)

    def test_separate_tools_registered(self):
        from tools.registry import ToolRegistry
        from tools.mac import register_mac_tools
        registry = ToolRegistry()
        register_mac_tools(registry)
        self.assertIsNotNone(registry.get("create_apple_note"))
        self.assertIsNotNone(registry.get("write_textedit_document"))
        self.assertIsNotNone(registry.get("write_note"))  # legacy alias
        # They must be separate tools, not the same handler.
        notes_tool = registry.get("create_apple_note")
        textedit_tool = registry.get("write_textedit_document")
        self.assertIsNot(notes_tool.handler, textedit_tool.handler)


class AppleScriptPermissionTests(unittest.TestCase):
    @patch.object(mac, "_run",
                  side_effect=subprocess.CalledProcessError(1, "osascript",
                                                            stderr=b"Not authorized"))
    def test_applescript_permission_denied_propagates(self, run):
        with self.assertRaises(subprocess.CalledProcessError):
            mac.create_apple_note("Test", "body")

    @patch.object(mac, "_run",
                  side_effect=subprocess.CalledProcessError(1, "open"))
    def test_launch_failure_propagates(self, run):
        with self.assertRaises(subprocess.CalledProcessError):
            mac.open_app("Safari")


if __name__ == "__main__":
    unittest.main()
