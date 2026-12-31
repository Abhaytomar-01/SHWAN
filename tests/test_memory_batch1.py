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
        # Legacy v2 history has no sensitivity column -> fails closed without strong grant.
        self.assertEqual(database.get_memory_history(mid), [])
        hgrant1 = self._approve(
            "read_sensitive_memory",
            {"memory_id": mid, "scope": "sensitive_memory_history_read"},
            resource_id=mid, strong=True,
        )
        hist = database.get_memory_history(mid, sensitive_access_authorization=hgrant1)[0]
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
        hgrant3 = self._approve(
            "read_sensitive_memory",
            {"memory_id": mid, "scope": "sensitive_memory_history_read"},
            resource_id=mid, strong=True,
        )
        hist3 = database.get_memory_history(mid, sensitive_access_authorization=hgrant3)[0]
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

    def test_connect_db_resists_path_replacement_and_cleans_up_fd(self):
        import os

        memory_service.initialize_memory_store()
        req = dict(
            category="personal", content="original secret", embedding=None,
            memory_type="personal", subject="orig", status="current",
            attribute=None, value=None, source="test",
        )
        memory_service.save_memory(**req, authorization=self._approve("save_memory", req))

        # Build attacker DB at another path.
        evil_path = self.root / "evil.db"
        with sqlite3.connect(evil_path) as conn:
            conn.execute(
                "CREATE TABLE memories (id INTEGER PRIMARY KEY, category TEXT, content TEXT, "
                "created_at TEXT, embedding TEXT, memory_type TEXT, subject TEXT, status TEXT, "
                "attribute TEXT, value TEXT, source TEXT, request_id TEXT)"
            )
            conn.execute("INSERT INTO memories (id, category, content) VALUES (1, 'evil', 'attacker')")
            conn.commit()

        real_sqlite_connect = sqlite3.connect
        replaced = False

        def connect_after_swap(*args, **kwargs):
            nonlocal replaced
            if not replaced and str(args[0]).startswith("file:/dev/fd/"):
                replaced = True
                os.replace(evil_path, self.db_path)
            return real_sqlite_connect(*args, **kwargs)

        with patch.object(database.sqlite3, "connect", side_effect=connect_after_swap):
            ro = database.connect_db()
        self.assertTrue(replaced)
        fd = ro._verified_fd
        self.assertIsNotNone(fd)
        # Verified fd is alive while connection is open.
        self.assertTrue(stat.S_ISREG(os.fstat(fd).st_mode))
        # Read comes strictly from the originally verified inode, NOT evil.db!
        rows = ro.execute("SELECT content FROM memories").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(database.decrypt_value(rows[0][0]), "original secret")
        ro.close()
        # Verified fd is closed after connection closes (EBADF).
        with self.assertRaises(OSError):
            os.fstat(fd)

        # If sqlite3.connect fails, descriptor must still be closed (no leak).
        opened_fds = []
        real_open = os.open

        def track_open(path, flags, *args):
            res = real_open(path, flags, *args)
            if Path(path) == self.db_path:
                opened_fds.append(res)
            return res

        with patch.object(database.os, "open", side_effect=track_open), \
             patch.object(database.sqlite3, "connect", side_effect=sqlite3.OperationalError("boom")):
            with self.assertRaises(sqlite3.OperationalError):
                database.connect_db()
        self.assertEqual(len(opened_fds), 1)
        with self.assertRaises(OSError):
            os.fstat(opened_fds[0])

    def test_connect_db_rejects_non_regular_files_and_supports_concurrent_reads(self):
        import os

        # Directory rejected.
        sub_dir = self.root / "adir"
        sub_dir.mkdir()
        with patch.object(database, "DATABASE_PATH", sub_dir):
            with self.assertRaises((RuntimeError, OSError)):
                database.connect_db()

        # FIFO rejected (open with O_NONBLOCK to avoid hang on POSIX).
        fifo_path = self.root / "afifo"
        os.mkfifo(fifo_path)
        with patch.object(database, "DATABASE_PATH", fifo_path), \
             patch.object(database.os, "open", side_effect=lambda p, f, *a: os.open(p, f | os.O_NONBLOCK, *a)):
            with self.assertRaises((RuntimeError, OSError)):
                database.connect_db()

        # Live concurrent read-only visibility while writer commits.
        memory_service.initialize_memory_store()
        req1 = dict(category="personal", content="row1", embedding=None,
                    memory_type="personal", subject="r1", status="current",
                    attribute=None, value=None, source="test")
        memory_service.save_memory(**req1, authorization=self._approve("save_memory", req1))
        ro = database.connect_db()
        try:
            self.assertEqual(ro.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
            req2 = dict(category="personal", content="row2", embedding=None,
                        memory_type="personal", subject="r2", status="current",
                        attribute=None, value=None, source="test")
            memory_service.save_memory(**req2, authorization=self._approve("save_memory", req2))
            self.assertEqual(ro.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)
        finally:
            ro.close()

    def test_backup_creation_rejects_overwrite_and_cleans_up_partial_backup(self):
        memory_service.initialize_memory_store()
        backup_path = self.root / "backup.db"
        with patch.object(recover_encryption, "DATABASE_PATH", self.db_path), \
             patch.object(recover_encryption, "BACKUP_PATH", backup_path):
            # Successful backup creates verified 0o600 copy.
            recover_encryption._create_backup()
            self.assertTrue(backup_path.exists())
            self.assertEqual(stat.S_IMODE(backup_path.stat().st_mode), 0o600)
            original_bytes = backup_path.read_bytes()

            # Existing backup is never overwritten.
            with self.assertRaises(FileExistsError):
                recover_encryption._create_backup()
            self.assertEqual(backup_path.read_bytes(), original_bytes)

            # Integrity failure cleans up partial backup and leaves primary DB intact.
            backup_path.unlink()
            real_sqlite_connect = sqlite3.connect

            class BadIntegrityConnection(sqlite3.Connection):
                def execute(self, sql, *args):
                    if "integrity_check" in sql:
                        return MagicMock(fetchone=lambda: ("corrupt",))
                    return super().execute(sql, *args)

            with patch.object(
                recover_encryption.sqlite3, "connect",
                side_effect=lambda p, *a, **kw: real_sqlite_connect(
                    p, *a,
                    **(kw if "factory" in kw else {**kw, "factory": BadIntegrityConnection}),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    recover_encryption._create_backup()
            self.assertFalse(backup_path.exists())
            self.assertTrue(self.db_path.exists())

            # Failed backup creation stops recover_database() before modifying primary DB.
            primary_bytes_before = self.db_path.read_bytes()
            request = {"operation": "re_encrypt_memory_fields", "database": "primary"}
            with patch.object(confirm, "ask", None), \
                 patch("builtins.input", return_value="CONFIRM"):
                grant = memory_service.authorize_user_write(
                    "encryption_recovery", request, "Recover?",
                    strong=True, source="batch1_test",
                )
            with patch.object(recover_encryption, "get_existing_cipher", return_value=self.cipher), \
                 patch.object(recover_encryption, "_create_backup", side_effect=RuntimeError("backup failed")):
                with self.assertRaises(RuntimeError):
                    recover_encryption.recover_database(authorization=grant)
            self.assertEqual(self.db_path.read_bytes(), primary_bytes_before)

    def test_end_to_end_project_isolation_blocks_semantic_fallback_and_prompt_leak(self):
        memory_service.initialize_memory_store()
        ids = {}
        for cat, content, mtype, subject, attr, val in (
            ("project", "I am building a local AI assistant called SHWAN.", "project", "SHWAN", "project", "SHWAN"),
            ("project", "I am building a baking timer web app.", "project", "Baking Timer", "project", "Baking Timer"),
            ("personal", "My name is Abhay.", "personal", "user", "name", "Abhay"),
            ("general", "I use a MacBook Air M5.", "possession", "MacBook Air M5", "possession", "MacBook Air M5"),
        ):
            req = dict(category=cat, content=content, embedding=None,
                       memory_type=mtype, subject=subject, status="current",
                       attribute=attr, value=val, source="user_chat")
            ids[val] = memory_service.save_memory(**req, authorization=self._approve("save_memory", req))

        # Even if semantic fallback returns Baking Timer with high score, SHWAN query excludes it.
        fake_semantic = [
            {"id": ids["Baking Timer"], "category": "project",
             "content": "I am building a baking timer web app.", "similarity": 0.95},
            {"id": ids["SHWAN"], "category": "project",
             "content": "I am building a local AI assistant called SHWAN.", "similarity": 0.90},
            {"id": ids["SHWAN"], "category": "project",
             "content": "I am building a local AI assistant called SHWAN.", "similarity": 0.90},
        ]
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic):
            ctx = app.get_context_memories("What am I building for my SHWAN project?", limit=2)
        self.assertEqual(ctx, ["I am building a local AI assistant called SHWAN."])
        self.assertLessEqual(len(ctx), 2)

        # Specific unmatched project query must NOT dump unrelated projects.
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic):
            unmatched_ctx = app.get_context_memories("What am I building for my compiler project?")
        self.assertEqual(unmatched_ctx, [])

        # Generic non-project personal query must not leak project memories via semantic fallback.
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic):
            personal_ctx = app.get_context_memories("What is my name?")
        self.assertIn("My name is Abhay.", personal_ctx)
        self.assertNotIn("I am building a baking timer web app.", personal_ctx)
        self.assertNotIn("I am building a local AI assistant called SHWAN.", personal_ctx)

        # generate_local_memory_answer must also isolate unrelated project records.
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic):
            local_ans = app.generate_local_memory_answer("What is my name?")
        self.assertEqual(local_ans["status"], "not_found")
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic):
            shwan_ans = app.generate_local_memory_answer("What am I building for my SHWAN project?")
        self.assertEqual(shwan_ans["status"], "success")
        self.assertIn("SHWAN", shwan_ans["answer"])
        self.assertNotIn("Baking Timer", shwan_ans["answer"])

        # General project overview query still lists projects.
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            all_projects_ctx = app.get_context_memories("What projects am I building?")
        self.assertIn("I am building a local AI assistant called SHWAN.", all_projects_ctx)
        self.assertIn("I am building a baking timer web app.", all_projects_ctx)

        # answer_from_facts isolates specific project questions too.
        ans = app.answer_from_facts("What am I building for my SHWAN project?")
        self.assertIn("SHWAN", ans)
        self.assertNotIn("Baking Timer", ans)

        # End-to-end LLM prompt receives only isolated SHWAN context.
        fake_client = MagicMock()
        fake_client.chat_json.return_value = json.dumps({"type": "response", "response": "SHWAN is your local assistant."})
        core = SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        )
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_semantic), \
             patch.object(app, "capture_memories", return_value=False), \
             patch.object(app, "answer_from_facts", return_value=None), \
             patch.object(app, "generate_local_memory_answer", return_value={"status": "not_found", "answer": None}):
            app._handle_message(core, [], "What am I building for my SHWAN project?")
        system_prompt = fake_client.chat_json.call_args.args[0][0]["content"]
        self.assertIn("SHWAN", system_prompt)
        self.assertNotIn("baking timer", system_prompt.casefold())

    def test_missing_core_client_does_not_bypass_routing_and_error_fails_closed(self):
        memory_service.initialize_memory_store()
        with patch.object(app, "OllamaClient", side_effect=AssertionError("bypassed core client")):
            self.assertFalse(
                app.capture_memories("I am building a router.", client=None, allow_standalone_client=False)
            )

        failing = MagicMock()
        failing.chat_json.side_effect = RuntimeError("local ollama offline")
        with patch.object(app, "OllamaClient", side_effect=AssertionError("unsafe fallback")):
            self.assertFalse(
                app.capture_memories("I am building a router.", client=failing, allow_standalone_client=False)
            )
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Malicious/invalid model JSON without user approval must write zero rows.
        malicious = MagicMock()
        malicious.chat_json.return_value = json.dumps({
            "facts": [{
                "attribute": "project",
                "value": "pwned",
                "quote": "I am building a router.",
                "type": "project",
            }]
        })
        with patch.object(app, "OllamaClient", side_effect=AssertionError("bypassed core client")), \
             patch.object(app, "authorize_user_write", return_value=None):
            self.assertFalse(
                app.capture_memories("I am building a router.", client=malicious, allow_standalone_client=False)
            )
        self.assertEqual(memory_service.get_structured_memories(), [])


if __name__ == "__main__":
    unittest.main()
