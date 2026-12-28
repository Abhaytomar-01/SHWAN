import json
import unittest
from unittest.mock import Mock, patch

from memory.v2.capture import propose_facts
from memory.v2.statements import (
    ORIGIN_ATTRIBUTE, asks_naming_origin, explicit_user_name, naming_origin, origin_reply,
)
import assistant.main as app


class StatementTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(app, "authorize_user_write", return_value=object())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_name_from_negation(self):
        text = "I didn't name you. Listen. Listen."
        client = Mock()
        client.chat_json.return_value = json.dumps({"facts": [{
            "type": "personal", "attribute": "name", "value": "you",
            "quote": "I didn't name you",
        }]})
        self.assertIsNone(explicit_user_name(text))
        self.assertEqual(propose_facts(client, text), [])
        self.assertEqual(explicit_user_name("My name is Abhay."), "Abhay")

    def test_explicit_origin_and_recall(self):
        text = "Do you know I named you on the name of my girlfriend?"
        self.assertEqual(naming_origin(text), "after my girlfriend")
        self.assertIsNone(naming_origin("I didn't name you."))
        self.assertTrue(asks_naming_origin("Why are you called SHWAN?"))
        self.assertEqual(origin_reply("after my girlfriend"),
                         "You told me you named me after your girlfriend.")
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app, "save_memory") as save:
            reply = app._handle_message(None, [], text)
            self.assertIn("remember", reply)
            self.assertEqual(save.call_args.kwargs["attribute"], ORIGIN_ATTRIBUTE)
            self.assertEqual(save.call_args.kwargs["value"], "after my girlfriend")

    def test_no_invented_origin(self):
        with patch.object(app, "current_records", return_value=[]):
            self.assertIn("don't know", app._handle_message(None, [], "Why are you named SHWAN?"))


if __name__ == "__main__":
    unittest.main()
