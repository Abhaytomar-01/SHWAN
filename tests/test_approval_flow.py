import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

import assistant.main as app
from memory import database
from memory.v2.capture import recall


class ApprovalFlowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for target, name, value in (
            (database, "DATABASE_PATH", Path(folder.name) / "t.db"),
            (database, "_cipher", Fernet(Fernet.generate_key())),
            (app, "generate_embedding", lambda *a, **k: [0.1]),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        connection = database._connect_db()
        database.create_tables(connection)
        connection.close()
        app.rejected_proposals.clear()

    def say(self, message, attribute, value, *answers):
        reply = json.dumps({"facts": [{"type": "preference", "attribute": attribute,
                                       "value": value, "quote": message}]})
        with patch.object(app.OllamaClient, "chat_json", return_value=reply), \
             patch("builtins.input", side_effect=list(answers)) as asked:
            return app.capture_memories(message), asked.call_count

    def current(self):
        return sorted(r["value"] for r in app.current_records())

    def test_rejection_saves_nothing_and_is_not_repeated(self):
        args = ("I like chess", "likes", "chess")
        self.assertEqual(self.say(*args, "n"), (False, 1))
        self.assertEqual(self.say(*args), (False, 0))
        self.assertEqual(self.current(), [])

    def test_interrupted_prompt_means_no(self):
        self.say("I like chess", "likes", "chess", EOFError)
        self.assertEqual(self.current(), [])

    def test_conflict_needs_approval_to_replace(self):
        self.say("My favourite game is GTA V", "favourite game", "GTA V", "y")
        self.say("My favourite game is Chess", "favourite game", "Chess", "y", "n")
        self.assertEqual(self.current(), ["GTA V"])
        app.rejected_proposals.clear()
        self.say("My favourite game is Chess", "favourite game", "Chess", "y", "y")
        self.assertEqual(self.current(), ["Chess"])

    def test_new_language_never_overwrites_silently(self):
        self.say("I'm learning Python", "learning", "Python", "y")
        self.say("I'm learning Rust", "learning", "Rust", "y", "n")
        self.assertEqual(self.current(), ["Python", "Rust"])


class RecallTests(unittest.TestCase):
    records = [{"attribute": "learning", "value": "C++", "status": "current"},
               {"attribute": "name", "value": "Asha", "status": "current"}]

    def values(self, question):
        return [r["value"] for r in recall(question, self.records)]

    def test_different_phrasings(self):
        for question in ("What am I learning?", "Which language am I studying?",
                         "Do you remember what I'm learning?", "Am I learning C++?"):
            self.assertEqual(self.values(question), ["C++"], question)
        self.assertEqual(self.values("mera naam kya hai"), ["Asha"])
        self.assertEqual(self.values("What do you know about me?"), ["C++", "Asha"])

    def test_advice_questions_go_to_the_model(self):
        self.assertEqual(self.values("What should I be learning next?"), [])
        self.assertEqual(self.values("What is Python?"), [])


if __name__ == "__main__":
    unittest.main()
