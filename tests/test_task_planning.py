import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from memory import tasks, database
from tests.security_fixtures import approved_grant
from assistant.intelligence.schemas import parse_plan, PlanValidationError
from assistant.intelligence.engine import IntelligenceEngine
from assistant import main as app


class TaskPlanningTests(unittest.TestCase):
    def test_persistence_and_matching(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite"
            with patch.object(database, "DATABASE_PATH", path), \
                 patch.object(tasks, "encrypt_value", side_effect=lambda s: "stored:" + s), \
                 patch.object(tasks, "decrypt_value", side_effect=lambda s: s.removeprefix("stored:")):
                tasks.initialize_store()
                with patch("builtins.input", return_value="yes"):
                    self.assertIn("Added task", tasks.handle_command("Add a task to buy milk"))
                due = (tasks.date.today() + tasks.timedelta(days=1)).isoformat()
                grant = approved_grant(
                    "add_task", {"text": "Buy milk tomorrow", "due_date": due, "recurrence": None},
                )
                tasks.add_task("Buy milk tomorrow", due, authorization=grant)
                self.assertIn("Which task", tasks.handle_command("I finished milk"))
                with patch("builtins.input", return_value="yes"):
                    self.assertIn("Marked task 1", tasks.handle_command("I finished task 1"))
                self.assertEqual(len(tasks.list_tasks("pending")), 1)
                done = tasks.list_tasks("done")[0]
                self.assertTrue(done["created_at"] and done["completed_at"])
                self.assertIn("Buy milk tomorrow", tasks.handle_command("What's left?"))
                with sqlite3.connect(path) as conn:
                    self.assertEqual(conn.execute("SELECT text FROM tasks WHERE id=1").fetchone()[0],
                                     "stored:buy milk")

    def test_question_plan_and_continuation(self):
        self.assertEqual(parse_plan('{"type":"question","question":"Which file?"}').kind, "question")
        with self.assertRaises(PlanValidationError):
            parse_plan('{"type":"question","question":""}')
        core = Mock()
        core.process_message.side_effect = [
            SimpleNamespace(kind="question", message="Which file?"),
            SimpleNamespace(kind="response", message="Understood."),
        ]
        core.recognize_intent.return_value = None
        messages = []
        with patch.object(app, "capture_memories", return_value=False), \
             patch.object(app, "answer_from_facts", return_value=None), \
             patch.object(app, "get_context_memories", return_value=[]), \
             patch.object(app, "control_memories", return_value=False):
            self.assertEqual(app._handle_message(core, messages, "Help me edit a document"), "Which file?")
            self.assertEqual(app._handle_message(core, messages, "The notes file"), "Understood.")
        self.assertIn("Help me edit a document", core.process_message.call_args.args[0])
        self.assertIn("The notes file", core.process_message.call_args.args[0])

    def test_suggestion_never_executes(self):
        core = Mock()
        core.ollama_client.chat_text.return_value = "Review the project notes."
        with patch.object(tasks, "list_tasks", return_value=[{"id": 1, "text": "Review notes"}]), \
             patch.object(app, "current_records", return_value=[]):
            messages = []
            reply = app._handle_message(core, messages, "What should I do now?")
        self.assertIn("Review the project notes", reply)
        core.process_message.assert_not_called()
        core.execute_tool.assert_not_called()
        self.assertTrue(messages[-1]["suggested_step"])

    def test_capabilities_use_registry(self):
        core = Mock()
        core.registry.list_tools.return_value = [SimpleNamespace(name="example", description="Do a thing")]
        self.assertIn("example: Do a thing", app._handle_message(core, [], "What can you do?"))


if __name__ == "__main__":
    unittest.main()
