"""Regression tests for Memory 2.0 Batch 1 fixes and filesystem hardening."""

import json
import sqlite3
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.core import SHWANCore
from assistant.voice import confirm
from memory import database, recover_encryption, service as memory_service, setup_key
from security import audit
from tools.policy import AutonomyMode, AutonomyPolicy


class MemoryBatch1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_path = self.root / "memory.db"
        self.audit_path = self.root / "security-events.jsonl"
        self.key = Fernet.generate_key()
        self.cipher = Fernet(self.key)
        patchers = (
            patch.object(database, "DATABASE_PATH", self.db_path),
            patch.object(database, "_cipher", self.cipher),
            patch.object(audit, "AUDIT_PATH", self.audit_path),
        )
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

    def _approve(self, operation, request, *, resource_id=None, strong=False):
        with patch.object(confirm, "ask", None), \
             patch("builtins.input", return_value="CONFIRM" if strong else "yes"):
            return memory_service.authorize_user_write(
                operation, request, "Approve test write?",
                resource_id=resource_id, strong=strong, source="batch1_test",
            )

    def test_setup_key_handles_empty_database_without_schema(self):
        # Create an empty SQLite file with no memories table.
        sqlite3.connect(self.db_path).close()
        self.assertFalse(setup_key.has_saved_memories())

    def test_get_cipher_is_thread_safe_and_queries_keychain_once(self):
        calls = []

        def fake_get_password(service, account):
            calls.append((service, account))
            return self.key.decode("utf-8")

        results = []
        errors = []
        barrier = threading.Barrier(6)

        def worker():
            try:
                barrier.wait()
                results.append(database.get_cipher())
            except Exception as exc:
                errors.append(exc)

        with patch.object(database, "_cipher", None), \
             patch.object(database.keyring, "get_password", side_effect=fake_get_password):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(c is results[0] for c in results))

    def test_connect_db_rejects_symlink_and_preserves_read_only(self):
        memory_service.initialize_memory_store()
        # Normal read-only open works and blocks writes.
        conn = database.connect_db()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM memories")
        finally:
            conn.close()

        # Symlink DB path must be rejected.
        link = self.root / "symlink.db"
        link.symlink_to(self.db_path)
        with patch.object(database, "DATABASE_PATH", link):
            with self.assertRaises(RuntimeError):
                database.connect_db()

        # Symlink parent directory must be rejected.
        link_dir = self.root / "linkdir"
        link_dir.symlink_to(self.root)
        with patch.object(database, "DATABASE_PATH", link_dir / "memory.db"):
            with self.assertRaises(RuntimeError):
                database.connect_db()

    def test_recover_encryption_rejects_symlink_and_tightens_permissions(self):
        memory_service.initialize_memory_store()
        self.db_path.chmod(0o644)
        conn = recover_encryption._open_secure_db(self.db_path)
        try:
            self.assertEqual(stat.S_IMODE(self.db_path.stat().st_mode), 0o600)
        finally:
            conn.close()

        link = self.root / "recover_link.db"
        link.symlink_to(self.db_path)
        with self.assertRaises(RuntimeError):
            recover_encryption._open_secure_db(link)

        backup_link = self.root / "backup_link.db"
        backup_link.symlink_to(self.db_path)
        with patch.object(recover_encryption, "BACKUP_PATH", backup_link):
            with self.assertRaises((RuntimeError, FileExistsError)):
                recover_encryption._create_backup()

    def test_update_memory_with_history_preserves_and_intentionally_clears_metadata(self):
        memory_service.initialize_memory_store()
        create_req = dict(
            category="personal", content="My favourite language is C++.",
            embedding=[0.1, 0.2], memory_type="preference", subject="C++",
            status="current", attribute="favourite language", value="C++",
            source="user_chat",
        )
        mid = memory_service.save_memory(
            **create_req, authorization=self._approve("save_memory", create_req)
        )

        # 1. Omitted attribute/value/source MUST preserve existing metadata.
        upd_req = dict(
            memory_id=mid, new_category="personal",
            new_content="My favourite language is still C++.",
            new_embedding=[0.1, 0.3], memory_type="preference",
            subject="C++", status="current",
        )
        grant1 = self._approve("update_memory_with_history", upd_req, resource_id=mid, strong=True)
        self.assertTrue(memory_service.update_memory_with_history(
            mid, "personal", "My favourite language is still C++.", [0.1, 0.3],
            "preference", "C++", "current", authorization=grant1,
        ))
        rec = database.get_structured_memories()[0]
        self.assertEqual(rec["attribute"], "favourite language")
        self.assertEqual(rec["value"], "C++")
        self.assertEqual(rec["source"], "user_chat")
        hist = database.get_memory_history(mid)[0]
        self.assertEqual(hist["old_attribute"], "favourite language")
        self.assertEqual(hist["new_attribute"], "favourite language")
        self.assertEqual(hist["request_id"], grant1.request_id)

        # 2. Explicit update changes attribute/value/source cleanly.
        upd_req2 = dict(
            memory_id=mid, new_category="personal",
            new_content="My favourite language is Rust.",
            new_embedding=[0.2, 0.3], memory_type="preference",
            subject="Rust", status="current",
            attribute="favourite language", value="Rust", source="correction",
        )
        grant2 = self._approve("update_memory_with_history", upd_req2, resource_id=mid, strong=True)
        self.assertTrue(memory_service.update_memory_with_history(
            mid, "personal", "My favourite language is Rust.", [0.2, 0.3],
            "preference", "Rust", "current",
            attribute="favourite language", value="Rust", source="correction",
            authorization=grant2,
        ))
        rec2 = database.get_structured_memories()[0]
        self.assertEqual(rec2["value"], "Rust")
        self.assertEqual(rec2["source"], "correction")

        # 3. Explicit None intentionally clears attribute and value.
        clr_req = dict(
            memory_id=mid, new_category="personal",
            new_content="Unstructured note about languages.",
            new_embedding=[0.2, 0.4], memory_type="general",
            subject="languages", status="current",
            attribute=None, value=None,
        )
        grant3 = self._approve("update_memory_with_history", clr_req, resource_id=mid, strong=True)
        self.assertTrue(memory_service.update_memory_with_history(
            mid, "personal", "Unstructured note about languages.", [0.2, 0.4],
            "general", "languages", "current",
            attribute=None, value=None, authorization=grant3,
        ))
        rec3 = database.get_structured_memories()[0]
        self.assertIsNone(rec3["attribute"])
        self.assertIsNone(rec3["value"])
        self.assertEqual(rec3["source"], "correction")  # omitted -> still preserved
        hist3 = database.get_memory_history(mid)[0]
        self.assertEqual(hist3["old_value"], "Rust")
        self.assertIsNone(hist3["new_value"])

    def test_project_category_recall_includes_relevant_and_excludes_unrelated(self):
        memory_service.initialize_memory_store()
        for content, subject, value in (
            ("I am building a local AI assistant called SHWAN.", "SHWAN", "SHWAN"),
            ("I am building a baking timer web app.", "Baking Timer", "Baking Timer"),
        ):
            req = dict(
                category="project", content=content, embedding=None,
                memory_type="project", subject=subject, status="active",
                attribute="project", value=value, source="user_chat",
            )
            memory_service.save_memory(**req, authorization=self._approve("save_memory", req))

        # Relevant project query retrieves SHWAN project and excludes unrelated project.
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            shwan_ctx = app.get_context_memories("What am I building for my SHWAN project?")
        self.assertIn("I am building a local AI assistant called SHWAN.", shwan_ctx)
        self.assertNotIn("I am building a baking timer web app.", shwan_ctx)

        # Personal query unrelated to projects excludes project memories.
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            unrelated = app.get_context_memories("What is my favourite colour?")
        self.assertEqual(unrelated, [])

    def test_capture_memories_uses_existing_core_ollama_client(self):
        fake_client = MagicMock()
        fake_client.chat_json.side_effect = [
            json.dumps({"facts": []}),
            json.dumps({"type": "response", "response": "Sounds interesting."}),
        ]
        core = SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        )
        with patch.object(app, "OllamaClient", side_effect=AssertionError("created duplicate client")), \
             patch.object(app, "current_records", return_value=[]):
            app._handle_message(core, [], "I am building a compiler.")
        self.assertEqual(fake_client.chat_json.call_count, 2)
        first_system = fake_client.chat_json.call_args_list[0].args[0][0]["content"]
        self.assertIn("Extract facts", first_system)


if __name__ == "__main__":
    unittest.main()
