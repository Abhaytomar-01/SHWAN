import os
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from memory import tasks, database
from tests.security_fixtures import approved_grant
from memory.v2.capture import recall
from memory.v2.statements import relationship_answer
from assistant import model_router as router
from assistant.evaluate import word_error_rate


class RoadmapTests(unittest.TestCase):
    def test_recurring_task_creates_one_successor(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "tasks.sqlite"
            with patch.object(database, "DATABASE_PATH", db), \
                 patch.object(tasks, "encrypt_value", side_effect=lambda x: x), \
                 patch.object(tasks, "decrypt_value", side_effect=lambda x: x):
                tasks.initialize_store()
                with patch("builtins.input", return_value="yes"):
                    tasks.handle_command("Add a task to read due today every week")
                grant = approved_grant("finish_task", {"task_id": 1}, resource_id=1)
                self.assertTrue(tasks.finish_task(1, authorization=grant))
                pending = tasks.list_tasks("pending")
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0]["due_date"], (date.today() + timedelta(days=7)).isoformat())
                grant = approved_grant("reopen_task", {"task_id": 1}, resource_id=1)
                self.assertTrue(tasks.reopen_task(1, authorization=grant))
                grant = approved_grant("finish_task", {"task_id": 1}, resource_id=1)
                self.assertTrue(tasks.finish_task(1, authorization=grant))
                self.assertEqual(len(tasks.list_tasks("pending")), 1)

    def test_recall_paraphrases(self):
        records = [{"attribute": "goal", "value": "Graduate", "status": "current"}]
        self.assertEqual(recall("What am I trying to achieve?", records), records)
        pairs = [{"attribute": "girlfriend name", "value": "Alex Morgan"}]
        self.assertIn("Alex Morgan", relationship_answer("Who is Alex Morgan?", pairs))
        self.assertIn("Alex Morgan", relationship_answer("Who is my girlfriend?", pairs))

    def test_repeated_fast_failures_change_next_route(self):
        with patch.dict(os.environ, {"SHWAN_ROUTING": "on"}, clear=True), \
             patch.object(router, "_override", None), patch.object(router, "_recent_failures", {}):
            for _ in range(2):
                with router.model_turn("Hello"):
                    router.record_turn_outcome(False)
            with router.model_turn("Hello"):
                self.assertEqual(router.current_chat_model("default"), "gemma4:12b")
            with router.model_turn("Open Safari"):
                self.assertEqual(router.current_chat_model("default"), "llama3.2:3b")

    def test_word_error_rate(self):
        self.assertEqual(word_error_rate("hello world", "hello word"), 0.5)
        self.assertIsNone(word_error_rate("", "invented words"))


if __name__ == "__main__":
    unittest.main()
