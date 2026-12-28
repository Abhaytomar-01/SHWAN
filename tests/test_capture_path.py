import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from memory import database
from memory.service import initialize_memory_store, save_memory, authorize_user_write
from memory.v2.capture import propose_facts, recall, replaced_by, should_propose


class FakeModel:
    def __init__(self, *facts):
        self.reply = json.dumps({"facts": list(facts)})

    def chat_json(self, messages):
        return self.reply


def fact(value, quote):
    return {"type": "learning", "attribute": "studying", "value": value, "quote": quote}


class CapturePathTests(unittest.TestCase):
    def test_statements_only(self):
        for text in ("I'm learning C++.", "Currently studying C++.",
                     "C++ is the language I'm learning."):
            self.assertTrue(should_propose(text), text)
        self.assertFalse(should_propose("What am I learning?"))

    def test_unsupported_values_are_dropped(self):
        model = FakeModel(fact("Rust", "I'm learning C++"))
        self.assertEqual(propose_facts(model, "I'm learning C++"), [])

    def test_new_language_replaces_old_one_only(self):
        records = [{"attribute": "learning", "value": v, "status": "current"}
                   for v in ("Python", "Spanish", "guitar")]
        new = {"attribute": "learning", "value": "C++"}
        old = replaced_by(new, records, "I'm learning C++")
        self.assertEqual([r["value"] for r in old], ["Python"])
        self.assertEqual(replaced_by(new, records, "I'm also learning C++"), [])

    def test_save_encrypted_then_recall(self):
        message = "I'm learning C++"
        item = propose_facts(FakeModel(fact("C++", message)), message)[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            with patch.object(database, "DATABASE_PATH", path), \
                 patch.object(database, "_cipher", Fernet(Fernet.generate_key())):
                initialize_memory_store()
                request = dict(category="personal", content=message, embedding=None,
                               memory_type=None, subject=None, status="current",
                               attribute=item["attribute"], value=item["value"], source=None)
                with patch("builtins.input", return_value="yes"):
                    grant = authorize_user_write(
                        "save_memory", request, "Approve isolated security test operation?",
                        source="isolated_test",
                    )
                save_memory("personal", message, attribute=item["attribute"],
                            value=item["value"], status="current", authorization=grant)
                self.assertNotIn(b"C++", path.read_bytes())
                found = recall("What am I learning?", database.get_structured_memories())
        self.assertEqual([r["value"] for r in found], ["C++"])


if __name__ == "__main__":
    unittest.main()
