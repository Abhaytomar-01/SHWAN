import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from memory import tasks, database
from tests.security_fixtures import approved_grant


class TaskDateTests(unittest.TestCase):
    def test_due_date_parsing(self):
        today = date(2026, 1, 31)
        self.assertEqual(tasks.split_due_date("Pay rent due tomorrow", today),
                         ("Pay rent", "2026-02-01"))
        self.assertEqual(tasks.split_due_date("Read a book", today), ("Read a book", None))
        with self.assertRaises(ValueError):
            tasks.split_due_date("Pay rent due 2026-02-30", today)

    def test_existing_tasks_migrate_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.sqlite"
            with sqlite3.connect(path) as conn:
                conn.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                             "text TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, "
                             "updated_at TEXT NOT NULL, completed_at TEXT)")
                conn.execute("INSERT INTO tasks VALUES (1, 'old task', 'pending', 'a', 'a', NULL)")
            with patch.object(database, "DATABASE_PATH", path), \
                 patch.object(tasks, "encrypt_value", side_effect=lambda s: s), \
                 patch.object(tasks, "decrypt_value", side_effect=lambda s: s):
                tasks.initialize_store()
                self.assertIsNone(tasks.list_tasks()[0]["due_date"])
                with patch("builtins.input", return_value="yes"):
                    self.assertIn("due", tasks.handle_command("Add a task to pay rent due today"))
                self.assertIn("pay rent", tasks.handle_command("What's due today?"))
                due = (date.today() - timedelta(days=1)).isoformat()
                grant = approved_grant(
                    "add_task", {"text": "Past task", "due_date": due, "recurrence": None},
                )
                tasks.add_task("Past task", due, authorization=grant)
                self.assertIn("Past task", tasks.handle_command("What's overdue?"))
                grant = approved_grant("finish_task", {"task_id": 2}, resource_id=2)
                self.assertTrue(tasks.finish_task(2, authorization=grant))
                with patch("builtins.input", return_value="yes"):
                    self.assertIn("Reopened task 2", tasks.handle_command("Reopen task 2"))
                self.assertIsNone(tasks.list_tasks("pending")[1]["completed_at"])


if __name__ == "__main__":
    unittest.main()
