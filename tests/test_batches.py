import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from assistant.core import SHWANCore
from memory import database
from memory.service import save_memory, update_memory_with_history, purge_memory
from memory.v2.control import (conflicts, finished_target, forget_target, is_current,
                               mentions, temporary_status)
from memory.v2.retrieval import retrieve
from tools import mac


class MemoryControlTests(unittest.TestCase):
    def test_commands(self):
        self.assertEqual(forget_target("Forget that I'm learning Rust."), "I'm learning Rust")
        self.assertIsNone(forget_target("forget it"))
        self.assertEqual(finished_target("I finished learning C++"), "C++")

    def test_value_match_is_exact(self):
        self.assertFalse(mentions({"value": "C", "content": "I'm learning C"}, "learning C++"))

    def test_temporary_facts_expire(self):
        status = temporary_status("I have an exam tomorrow")
        self.assertTrue(is_current({"status": status}))
        self.assertFalse(is_current({"status": status}, datetime.now() + timedelta(days=3)))

    def test_only_single_valued_facts_conflict(self):
        old = [{"attribute": "favourite game", "value": "GTA V", "status": "current"}]
        self.assertEqual(conflicts({"attribute": "favourite game", "value": "Chess"}, old), old)
        self.assertEqual(conflicts({"attribute": "likes", "value": "Chess"}, old), [])

    def test_common_words_do_not_match(self):
        self.assertEqual(retrieve("what is my filename", [{"content": "My dog is small"}]), [])

    def test_forget_removes_row_and_history(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(database, "DATABASE_PATH", Path(folder) / "t.db"), \
             patch.object(database, "_cipher", Fernet(Fernet.generate_key())):
            connection = database._connect_db()
            database.create_tables(connection)
            connection.close()
            memory_id = save_memory("personal", "old", approved=True,
                                    authorization_source="test_fixture")
            update_memory_with_history(memory_id, "personal", "new", [0.1],
                                       approved=True, authorization_source="test_fixture")
            self.assertTrue(purge_memory(memory_id, approved=True,
                                         authorization_source="test_fixture"))
            self.assertEqual(database.get_structured_memories(), [])
            self.assertEqual(database.get_memory_history(memory_id), [])


class Model:
    def __init__(self, *plans):
        self.plans = list(plans)

    def chat_json(self, messages):
        return json.dumps(self.plans.pop(0))

    def chat_text(self, messages):
        return "done"


def step(tool, **arguments):
    return {"type": "tool_plan", "steps": [{"tool": tool, "arguments": arguments}]}


class ActionTests(unittest.TestCase):
    def test_plans_next_step_from_results(self):
        core = SHWANCore(Model(step("get_time"), step("open_app", name="Safari"),
                               {"type": "response", "response": "ok"}))
        with patch("builtins.input", return_value="yes"), patch.object(mac, "_run") as run:
            result = core.process_message("check the time then open Safari")
        self.assertEqual([r["status"] for r in result.execution_records], ["success", "success"])
        run.assert_called_once_with(["open", "-a", "Safari"])

    def test_nothing_runs_without_approval(self):
        core = SHWANCore(Model(step("open_app", name="Safari")))
        with patch("builtins.input", return_value="no"), patch.object(mac, "_run") as run:
            core.process_message("open Safari")
        run.assert_not_called()

    def test_app_name_ignores_spaces_and_case(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "Photo Booth.app").mkdir()
            self.assertEqual(mac.find_app_name("photobooth", (folder,)), "Photo Booth")

    def test_bad_app_name_is_refused(self):
        with self.assertRaises(ValueError):
            mac.open_app("../evil")

    def test_search_skips_hidden_files(self):
        with tempfile.TemporaryDirectory() as home:
            docs = Path(home) / "Documents"
            docs.mkdir()
            (docs / "notes.txt").write_text("x")
            (docs / ".notes").write_text("x")
            self.assertEqual(mac.search_files("notes", home)["files"], ["Documents/notes.txt"])


if __name__ == "__main__":
    unittest.main()
