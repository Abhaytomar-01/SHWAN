"""Milestone 2 — Group F: Memory retrieval accuracy tests.

Uses isolated in-memory databases; never touches the real personal database.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from cryptography.fernet import Fernet

import assistant.main as app
from memory import database
from memory.service import initialize_memory_store


def _isolated_db():
    folder = tempfile.TemporaryDirectory()
    patchers = [
        patch.object(database, "DATABASE_PATH", Path(folder.name) / "test.db"),
        patch.object(database, "_cipher", Fernet(Fernet.generate_key())),
        patch.object(app, "generate_embedding", lambda *a, **k: [0.5] * 10),
    ]
    return folder, patchers


class ExistingVerifiedFactTests(unittest.TestCase):
    def setUp(self):
        self.folder, self.patchers = _isolated_db()
        for p in self.patchers:
            p.start()
        initialize_memory_store()
        app.rejected_proposals.clear()

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self.folder.cleanup()

    def _save_name(self, name):
        from tests.security_fixtures import approved_grant
        from memory.service import save_memory
        content = f"My name is {name}"
        embedding = [0.5] * 10
        request = dict(category="personal", content=content, embedding=embedding,
                       memory_type="identity", subject=name, status="current",
                       attribute="name", value=name, source="test")
        grant = approved_grant("save_memory", request, source="test_save_name")
        if grant:
            save_memory(
                "personal", content, embedding=embedding,
                memory_type="identity", subject=name, status="current",
                attribute="name", value=name, source="test",
                authorization=grant,
            )

    def test_missing_name_says_not_saved(self):
        """With no saved name, answer_from_facts returns a 'not saved yet'
        message rather than inventing one."""
        with patch.object(app, "current_records", return_value=[]):
            reply = app.answer_from_facts("What is my name?")
        self.assertIsNotNone(reply)
        self.assertNotIn("Abhay", (reply or ""))
        self.assertIn("don't have", (reply or "").lower())

    def test_no_invented_information_for_other_facts(self):
        """answer_from_facts returns None (falls to LLM) when no match."""
        with patch.object(app, "current_records", return_value=[]):
            reply = app.answer_from_facts("What is my girlfriend's name?")
        self.assertIsNone(reply)

    def test_existing_name_returned(self):
        self._save_name("Abhay")
        reply = app.answer_from_facts("What is my name?")
        self.assertIsNotNone(reply)
        self.assertIn("Abhay", reply)

    def test_repeated_question_gives_same_answer(self):
        self._save_name("Priya")
        r1 = app.answer_from_facts("What is my name?")
        r2 = app.answer_from_facts("What is my name?")
        self.assertEqual(r1, r2)


class LowConfidenceMemoryTests(unittest.TestCase):
    def setUp(self):
        self.folder, self.patchers = _isolated_db()
        for p in self.patchers:
            p.start()
        initialize_memory_store()
        app.rejected_proposals.clear()

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self.folder.cleanup()

    def test_low_confidence_does_not_assert_fact(self):
        with patch.object(app, "retrieve_relevant_memories", return_value=[
            {"id": 1, "category": "personal", "content": "I like chess",
             "similarity": 0.3, "created_at": "2024-01-01"}
        ]):
            result = app.generate_local_memory_answer("What is my girlfriend's name?")
        self.assertNotEqual(result["status"], "success")

    def test_ambiguous_records_not_asserted(self):
        with patch.object(app, "retrieve_relevant_memories", return_value=[
            {"id": 1, "category": "personal", "content": "My name is Asha",
             "similarity": 0.80, "created_at": "2024-01-01"},
            {"id": 2, "category": "personal", "content": "My name is Priya",
             "similarity": 0.79, "created_at": "2024-01-02"},
        ]):
            result = app.generate_local_memory_answer("What is my name?")
        self.assertNotEqual(result["status"], "success")


class MemoryAnswerInHistoryTests(unittest.TestCase):
    def test_memory_answer_recorded_in_history(self):
        from assistant.core import SHWANCore
        from tools.policy import AutonomyPolicy, AutonomyMode
        client = MagicMock()
        client.chat_text.return_value = "dummy"
        client.chat_json.return_value = '{"type":"response","response":"dummy"}'
        core = SHWANCore(ollama_client=client, policy=AutonomyPolicy(AutonomyMode.MAXIMUM))
        messages = []
        with patch.object(app, "answer_from_facts", return_value="Your name is Abhay."), \
             patch.object(app, "current_records", return_value=[]):
            app._handle_message(core, messages, "What is my name?")
        asst = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(asst), 1)
        self.assertIn("Abhay", asst[0]["content"])


class ConflictingFactTests(unittest.TestCase):
    def test_conflicting_names_not_resolved_by_invention(self):
        from memory.v2.statements import relationship_answer
        records = [
            {"attribute": "girlfriend name", "value": "Asha", "status": "current"},
            {"attribute": "girlfriend name", "value": "Priya", "status": "current"},
        ]
        reply = relationship_answer("What is my girlfriend's name?", records)
        self.assertIsNotNone(reply)
        self.assertIn("conflict", reply.lower())


if __name__ == "__main__":
    unittest.main()
