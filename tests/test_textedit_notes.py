import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from assistant.note_commands import note_command
from assistant import main as app
from tools import mac


class TextEditNoteTests(unittest.TestCase):
    def test_dictation(self):
        self.assertEqual(note_command("Open Notepad and write Hello, world."),
                         ("write_note", {"text": "Hello, world."}))
        self.assertEqual(note_command("Open TextEdit and type: Hello"),
                         ("write_note", {"text": "Hello"}))
        self.assertEqual(note_command("Open notepad"), ("open_app", {"name": "TextEdit"}))
        self.assertEqual(note_command("Open notepad and write this"), ("need_text", {}))
        self.assertIsNone(note_command("How do I open notepad?"))

    def test_followup_uses_existing_tool(self):
        core = Mock()
        core.action_engine.execute.return_value = SimpleNamespace(success=True, message="")
        messages = []
        self.assertIn("What should", app._handle_message(core, messages, "Open notepad and write this"))
        self.assertIn("Created", app._handle_message(core, messages, "Meeting at five."))
        core.action_engine.execute.assert_called_once_with(
            "write_note", {"text": "Meeting at five."},
            approval_grant=core.action_engine.request_approval.return_value)

    @patch.object(mac, "_run")
    def test_text_is_passed_as_argument(self, run):
        text = 'Hello "Abhay"'
        mac.write_note(text)
        self.assertEqual(run.call_args.args[0][-1], text)


if __name__ == "__main__":
    unittest.main()
