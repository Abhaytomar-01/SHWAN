import unittest
from unittest.mock import patch

import assistant.main as app
from memory.v2.statements import ORIGIN_ATTRIBUTE, relationship_answer


class RelationshipRecallTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(app, "authorize_user_write", return_value=object())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_existing_naming_story_answers_relationship(self):
        records = [{"attribute": ORIGIN_ATTRIBUTE,
                    "value": "because it was my girlfriend's name Swarnim"}]
        self.assertIn("Swarnim", relationship_answer("What's my girlfriend's name?", records))
        self.assertIn("your girlfriend", relationship_answer("Who is Swarnim?", records))
        self.assertIn("Do you mean Swarnim", relationship_answer("Who is Swannim?", records))

    def test_no_invented_relationship(self):
        self.assertIn("don't have", relationship_answer("What's my girlfriend's name?", []))

    def test_direct_statement_saved_and_recalled_without_model(self):
        records, messages = [], []

        def save(category, content, **fields):
            records.append({**fields, "content": content})

        with patch.object(app, "current_records", side_effect=lambda: records), \
             patch.object(app, "save_memory", side_effect=save):
            app._handle_message(None, messages, "My girlfriend's name is Swarnim.")
            self.assertIn("Swarnim", app._handle_message(None, messages, "What's my girlfriend's name?"))
        self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()
