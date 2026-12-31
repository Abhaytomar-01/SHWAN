import unittest
from unittest.mock import patch

import assistant.main as app
from memory.v2.statements import is_origin_followup


class OriginFollowupTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(app, "authorize_user_write", return_value=object())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_transcribed_question_and_followup(self):
        records, messages = [], []

        def save(category, content, **fields):
            records.append({**fields, "content": content})

        with patch.object(app, "current_records", side_effect=lambda: records), \
             patch.object(app, "save_memory", side_effect=save):
            app._handle_message(
                None, messages,
                "I named you Shwan because it was my girlfriend's name Swarnim."
            )
            answer = app._handle_message(None, messages, "Why your name is Juan?")
            self.assertIn("Swarnim", answer)
            self.assertIn("Swarnim", app._handle_message(None, messages, "Why?"))
        self.assertFalse(is_origin_followup("Why?", [{"role": "user", "content": "What time is it?"}]))


if __name__ == "__main__":
    unittest.main()
