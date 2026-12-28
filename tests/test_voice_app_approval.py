import unittest
from unittest.mock import patch

from assistant.core import SHWANCore
from assistant.main import _handle_message
from assistant.voice import confirm
from tools import mac
from tools.policy import AutonomyMode, AutonomyPolicy

NO_TYPING = AssertionError("asked by typing")


class VoiceAppApprovalTests(unittest.TestCase):
    @staticmethod
    def controlled_core():
        return SHWANCore(ollama_client=object(),
                         policy=AutonomyPolicy(AutonomyMode.CONTROLLED))

    def say(self, text, answer):
        questions = []

        def ask(question):
            questions.append(question)
            return answer

        with patch.object(confirm, "ask", ask), patch.object(mac, "_run") as run, \
             patch("builtins.input", side_effect=NO_TYPING):
            _handle_message(self.controlled_core(), [], text)
        return questions, run.call_count

    def test_spoken_yes_opens_textedit(self):
        self.assertEqual(self.say("open notepad", True), (["Should I open TextEdit?"], 1))

    def test_spoken_no_opens_nothing(self):
        self.assertEqual(self.say("open notepad", False)[1], 0)

    def test_planned_app_uses_voice(self):
        core = self.controlled_core()
        with patch.object(confirm, "ask", return_value=True), \
             patch("builtins.input", side_effect=NO_TYPING):
            grant = core.action_engine.request_approval("open_app", {"name": "Safari"})
        self.assertIsNotNone(grant)

    def test_sensitive_note_requires_typed_confirmation(self):
        questions = []
        with patch.object(confirm, "ask", side_effect=lambda question: questions.append(question)), \
             patch.object(mac, "_run") as run, \
             patch("builtins.input", return_value="CONFIRM"):
            _handle_message(self.controlled_core(), [], "open notepad and write hello")
        self.assertEqual(questions, [])
        self.assertEqual(run.call_count, 1)

    def test_other_actions_stay_typed(self):
        core = self.controlled_core()
        with patch.object(confirm, "ask", side_effect=AssertionError("asked by voice")), \
             patch("builtins.input", return_value="no"):
            self.assertIsNone(core.action_engine.request_approval("set_reminder", {"title": "x"}))


if __name__ == "__main__":
    unittest.main()
