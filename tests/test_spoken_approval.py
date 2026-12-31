import unittest
from unittest.mock import patch

import assistant.main as app
from assistant.voice import confirm
from memory import service as memory_service


class SpokenApprovalTests(unittest.TestCase):
    def test_authorize_user_write_is_real_service_function(self):
        self.assertIs(app.authorize_user_write, memory_service.authorize_user_write)

    def test_only_a_clear_yes_counts(self):
        for text in ("Yes.", "yeah, save it", "Haan", "हाँ"):
            self.assertTrue(confirm.is_yes(text), text)
        for text in ("", "no", "yes or no", "yes but don't", "maybe", "I said yesterday"):
            self.assertFalse(confirm.is_yes(text), text)

    def test_silence_means_no(self):
        ask = confirm.make_asker(None, "en", lambda **kwargs: None, lambda *a: "yes")
        self.assertFalse(ask("Save?"))

    def test_partner_name_is_not_saved_without_yes(self):
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app, "save_memory") as save, \
             patch.object(confirm, "ask", lambda question: False):
            app._handle_message(None, [], "My girlfriend's name is Asha.")
        save.assert_not_called()

    def test_voice_yes_saves(self):
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app, "save_memory") as save, \
             patch.object(confirm, "ask", lambda question: True), \
             patch("builtins.input", side_effect=AssertionError("asked by typing")):
            app._handle_message(None, [], "My girlfriend's name is Asha.")
        save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
