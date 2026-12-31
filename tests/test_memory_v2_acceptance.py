"""Comprehensive acceptance, adversarial, migration, and parity tests for Memory 2.0.

All operations run on isolated temporary databases with ephemeral Fernet keys.
Never touches the live ``memory/memory.db`` database.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.voice import confirm
from memory import database, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.episodes import EpisodeProposal
from memory.v2.retrieval import retrieve_unified, sensitive_query_request
from memory.v2.schema_v3 import (
    LEGACY_DEFAULT_CONFIDENCE,
    SCHEMA_VERSION,
    apply_v3_schema,
    get_schema_version,
)
from security import audit, authorization as auth_mod


class MemoryV2AcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        os.chmod(self.root, 0o700)
        self.db_path = self.root / "memory.db"
        self.audit_path = self.root / "security-events.jsonl"
        self.key = Fernet.generate_key()
        self.cipher = Fernet(self.key)
        for p in (
            patch.object(database, "DATABASE_PATH", self.db_path),
            patch.object(database, "_cipher", self.cipher),
            patch.object(database, "_digest_key_bytes", self.key),
            patch.object(audit, "AUDIT_PATH", self.audit_path),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _approve(self, operation, request, *, resource_id=None, strong=False,
                 request_id=None, policy_version=None, source="test"):
        with patch.object(confirm, "ask", None), \
             patch("builtins.input", return_value="CONFIRM" if strong else "yes"):
            grant = auth_mod.request_user_approval(
                operation, request, "Approve?",
                resource_id=resource_id, request_id=request_id,
                strong=strong, source=source, policy_version=policy_version,
            )
        self.assertIsNotNone(grant)
        return grant

    def _init_v3(self):
        memory_service.initialize_memory_store()
        grant = request_memory_maintenance_grant(
            "migrate_memory_schema_v3",
            {"target_schema_version": SCHEMA_VERSION},
            reason="schema_v3_migration",
        )
        return memory_service.migrate_to_v3(
            authorization=grant,
            backup_path=self.root / f"pre_v3_{os.urandom(3).hex()}.db",
        )

    def _save_mem(self, content, *, category="personal", memory_type="personal",
                  subject="user", status="current", attribute=None, value=None,
                  source="user_chat", sensitivity="normal", embedding=None,
                  project_id=None):
        req = dict(
            category=category, content=content, embedding=embedding,
            memory_type=memory_type, subject=subject, status=status,
            attribute=attribute, value=value, source=source,
            sensitivity=sensitivity,
        )
        kwargs = dict(sensitivity=sensitivity)
        if project_id is not None:
            req["project_id"] = project_id
            kwargs["project_id"] = project_id
        return memory_service.save_memory(
            category, content, embedding, memory_type, subject, status,
            attribute, value, source, **kwargs,
            authorization=self._approve("save_memory", req),
        )

    # ------------------------------------------------------------------
    # 1. Close EVERY legacy sensitive/restricted read bypass
    # ------------------------------------------------------------------
    def test_all_legacy_retrieval_display_and_search_paths_hide_sensitive_and_restricted(self):
        self._init_v3()
        self._save_mem("My favourite drink is matcha.", attribute="favourite drink", value="matcha",
                       embedding=[1.0, 0.0, 0.0], sensitivity="normal")
        self._save_mem("My bank PIN is SENSITIVE-PIN-777.", attribute="bank pin", value="SENSITIVE-PIN-777",
                       embedding=[1.0, 0.0, 0.0], sensitivity="sensitive")
        self._save_mem("My SSH key passphrase is RESTRICTED-KEY-888.", attribute="ssh passphrase",
                       value="RESTRICTED-KEY-888", embedding=[1.0, 0.0, 0.0], sensitivity="restricted")

        # Raw DB readers exclude sensitive & restricted at the SQL boundary by default.
        self.assertEqual(len(memory_service.get_memories()), 1)
        self.assertEqual(len(memory_service.get_structured_memories()), 1)
        self.assertEqual(len(app.current_records()), 1)

        # answer_from_facts() / recall() never reveal protected values.
        self.assertIsNone(app.answer_from_facts("What is my bank pin?"))
        self.assertIsNone(app.answer_from_facts("What is my ssh passphrase?"))

        # Display & search commands never print sensitive/restricted secrets.
        with patch.object(app, "generate_embedding", return_value=[1.0, 0.0, 0.0]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                app.display_memories()
                app.display_structured_memory()
                app.search_memory_command("bank pin passphrase")
            output = buf.getvalue()
            self.assertIn("matcha", output)
            self.assertNotIn("SENSITIVE-PIN-777", output)
            self.assertNotIn("RESTRICTED-KEY-888", output)

            # retrieve_relevant_memories & generate_local_memory_answer also hide them.
            sem = app.retrieve_relevant_memories("bank pin", limit=10)
            self.assertTrue(all("SENSITIVE-PIN-777" not in m["content"] for m in sem))
            self.assertTrue(all("RESTRICTED-KEY-888" not in m["content"] for m in sem))
            ctx = app.get_context_memories("What is my bank pin?")
            self.assertTrue(all("SENSITIVE-PIN-777" not in c for c in ctx))
            self.assertTrue(all("RESTRICTED-KEY-888" not in c for c in ctx))

        # Sensitive episodes hidden from get_episodes() by default too.
        ep_req = EpisodeProposal(
            summary="Rotated SECRET-EPISODE-999.", event_type="decision", sensitivity="sensitive"
        ).to_request_dict()
        memory_service.save_episode(
            ep_req["summary"], ep_req["event_type"], sensitivity="sensitive",
            authorization=self._approve("save_episode", ep_req),
        )
        self.assertEqual(memory_service.get_episodes(), [])

    # ------------------------------------------------------------------
    # 2. Concurrent grant replay, policy_version, request_id, audit failure
    # ------------------------------------------------------------------
    def test_sensitive_grant_concurrency_policy_version_request_id_and_audit_fail_closed(self):
        self._init_v3()
        self._save_mem("Secret token is TOK-12345.", attribute="token",
                       value="TOK-12345", sensitivity="sensitive")
        query = "What is my secret token?"

        # Policy-version mismatch rejected.
        g_pv = self._approve(
            "read_sensitive_memory",
            sensitive_query_request(query),
            strong=True,
            policy_version="policy-v1",
        )
        with self.assertRaises(PermissionError):
            memory_service.retrieve_memories_unified(
                query,
                sensitive_access_authorization=g_pv,
                expected_policy_version="policy-v2",
            )

        # Request-ID mismatch rejected.
        g_rid = self._approve(
            "read_sensitive_memory",
            sensitive_query_request(query),
            strong=True,
            request_id="req_expected_A",
        )
        with self.assertRaises(PermissionError):
            memory_service.retrieve_memories_unified(
                query,
                sensitive_access_authorization=g_rid,
                expected_request_id="req_other_B",
            )

        # Audit write failure MUST fail closed (block sensitive read!).
        g_aud = self._approve(
            "read_sensitive_memory",
            sensitive_query_request(query),
            strong=True,
        )
        with patch("memory.v2.retrieval.record_security_event", side_effect=OSError("audit disk full")):
            with self.assertRaises(OSError):
                memory_service.retrieve_memories_unified(
                    query, sensitive_access_authorization=g_aud
                )

        # Concurrent replay of a single grant: EXACTLY 1 thread succeeds!
        g_race = self._approve(
            "read_sensitive_memory",
            sensitive_query_request(query),
            strong=True,
        )

        def try_read(_):
            try:
                res = memory_service.retrieve_memories_unified(
                    query, sensitive_access_authorization=g_race
                )
                return ("ok", any("TOK-12345" in h.content for h in res.hits))
            except PermissionError:
                return ("denied", False)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(try_read, range(8)))
        ok_runs = [r for r in results if r[0] == "ok"]
        self.assertEqual(len(ok_runs), 1)
        self.assertTrue(ok_runs[0][1])

    # ------------------------------------------------------------------
    # 3. Task outcome missing-default fix & atomic episode+link rollback
    # ------------------------------------------------------------------
    def test_missing_task_outcome_never_defaults_to_success_and_atomic_link_rollback(self):
        self._init_v3()

        # Episode saved with event_type='task_outcome' and NO task_outcome key in provenance.
        req_missing = {
            "summary": "Background sync task ran.",
            "event_type": "task_outcome",
            "source": "task_execution",
            "confidence": 0.6,
            "sensitivity": "normal",
            "project_id": None,
            "task_run_id": "t_missing_outcome",
            "provenance": {"task_run_id": "t_missing_outcome"},
            "dedup_key_basis": "task_outcome|t_missing_outcome|missing",
        }
        memory_service.save_episode(
            req_missing["summary"], "task_outcome",
            source="task_execution", confidence=0.6,
            task_run_id="t_missing_outcome",
            provenance=req_missing["provenance"],
            dedup_key_basis=req_missing["dedup_key_basis"],
            authorization=self._approve("save_episode", req_missing),
        )
        # "What did I finish recently?" must NOT report it as completed!
        self.assertNotIn("Background sync", app.handle_memory_lifecycle("What did I finish recently?"))
        # "What happened when we last worked on this task?" reports 'unknown' honestly!
        last_reply = app.handle_memory_lifecycle("What happened when we last worked on this task?")
        self.assertIn("unknown", last_reply.casefold())

        # Atomic save_episode_with_task_link rolls back episode when link insert fails!
        prop = EpisodeProposal(
            summary="Completed atomic link test.",
            event_type="task_outcome",
            source="task_execution",
            confidence=0.85,
            task_run_id="t_atomic_rb",
            provenance={"task_run_id": "t_atomic_rb", "task_outcome": "success"},
            dedup_key_basis="task_outcome|t_atomic_rb|success",
        )
        req_atomic = {**prop.to_request_dict(), "atomic_links": True}
        grant_rb = self._approve("save_episode_with_links", req_atomic)

        class FailLinkCursor(sqlite3.Cursor):
            def execute(self, sql, *args):
                if "INSERT OR IGNORE INTO memory_links" in sql:
                    raise sqlite3.OperationalError("forced link failure")
                return super().execute(sql, *args)

        class FailLinkConn(sqlite3.Connection):
            def cursor(self, *args, **kwargs):
                return super().cursor(FailLinkCursor)

        with patch.object(database, "_connect_db", side_effect=lambda: sqlite3.connect(self.db_path, factory=FailLinkConn)):
            with self.assertRaises(sqlite3.OperationalError):
                memory_service.save_episode_with_task_link(
                    prop.summary, prop.event_type,
                    source=prop.source, confidence=prop.confidence,
                    task_run_id=prop.task_run_id, provenance=prop.provenance,
                    dedup_key_basis=prop.dedup_key_basis, authorization=grant_rb,
                )
        self.assertEqual(memory_service.get_episodes(task_run_id="t_atomic_rb"), [])
        self.assertEqual(memory_service.get_memory_links(target_type="task_run", target_id="t_atomic_rb"), [])

    # ------------------------------------------------------------------
    # 4. Multi-turn correction & project archival lifecycle
    # ------------------------------------------------------------------
    def test_multiturn_correction_and_project_archival(self):
        self._init_v3()
        mid = self._save_mem("My favourite language is Java.", attribute="favourite language", value="Java")
        pid = memory_service.save_project(
            "Old CLI", "Legacy tool",
            authorization=self._approve("save_project", {
                "name": "Old CLI", "description": "Legacy tool",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )

        # Turn 1: user flags incorrect info -> pending_memory_action set.
        msgs = []
        r1 = app.handle_memory_lifecycle("That information is incorrect.", messages=msgs)
        self.assertIn("<id>: <corrected text>", r1)
        self.assertEqual(msgs[-1]["pending_memory_action"], "correct")

        # Turn 2: denial clears pending state and changes nothing.
        with patch.object(confirm, "ask", return_value=True), patch("builtins.input", return_value="no"):
            r_cancel = app.handle_memory_lifecycle(f"{mid}: My favourite language is Rust.", messages=msgs)
        self.assertIn("cancelled", r_cancel.casefold())
        self.assertIsNone(msgs[-1].get("pending_memory_action"))
        self.assertEqual(memory_service.get_structured_memories()[0]["content"], "My favourite language is Java.")

        # Re-initiate correction cleanly, then confirm with strong typed CONFIRM.
        app.handle_memory_lifecycle("That information is incorrect.", messages=msgs)
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            r_ok = app.handle_memory_lifecycle(f"{mid}: My favourite language is Rust.", messages=msgs)
        self.assertIn(f"Updated memory {mid}", r_ok)
        self.assertEqual(memory_service.get_structured_memories()[0]["content"], "My favourite language is Rust.")
        self.assertEqual(len(database.get_memory_history(mid)), 1)

        # Archive retired project while preserving memories.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            arch = app.handle_memory_lifecycle("I no longer work on Old CLI.")
        self.assertIn("Archived project 'Old CLI'", arch)
        self.assertEqual(memory_service.get_projects(status="archived")[0]["project_id"], pid)

    # ------------------------------------------------------------------
    # 5. Isolated migration matrix (v0->v3, partial, interrupted, corrupt)
    # ------------------------------------------------------------------
    def test_isolated_migration_matrix_and_corrupted_ciphertext_fail_closed(self):
        # 5a. Interrupted migration rolls back cleanly leaving user_version=0.
        memory_service.initialize_memory_store()
        self._save_mem("Legacy note preserved.", attribute="note", value="preserved")
        conn = database._connect_db()
        try:
            conn.execute("BEGIN IMMEDIATE")
            with patch("memory.v2.schema_v3.sqlite3.Cursor", side_effect=RuntimeError("boom")):
                try:
                    apply_v3_schema(conn, request_id="r_int")
                    raise RuntimeError("simulated mid-migration crash")
                except RuntimeError:
                    conn.rollback()
            self.assertEqual(get_schema_version(conn), 0)
        finally:
            conn.close()

        # 5b. Partially migrated DB (updated_at exists, other v3 columns/tables missing) completes cleanly.
        conn = database._connect_db()
        try:
            conn.execute("ALTER TABLE memories ADD COLUMN updated_at TEXT")
            conn.commit()
        finally:
            conn.close()
        g_mig = request_memory_maintenance_grant(
            "migrate_memory_schema_v3",
            {"target_schema_version": SCHEMA_VERSION},
            reason="schema_v3_migration",
        )
        backup = self.root / "partial_before_v3.db"
        res = memory_service.migrate_to_v3(authorization=g_mig, backup_path=backup)
        self.assertTrue(res["upgraded"])
        self.assertEqual(res["schema_version"], SCHEMA_VERSION)
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
        with sqlite3.connect(backup) as bconn:
            self.assertEqual(bconn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        recs = memory_service.get_structured_memories()
        self.assertEqual(recs[0]["confidence"], LEGACY_DEFAULT_CONFIDENCE)
        self.assertEqual(recs[0]["content"], "Legacy note preserved.")

        # 5c. Corrupted ciphertext fails closed with NO plaintext fallback!
        conn = database._connect_db()
        try:
            conn.execute("UPDATE memories SET content = 'gAAAAABcorruptedciphertext!!!' WHERE id = ?", (recs[0]["id"],))
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(RuntimeError):
            memory_service.get_structured_memories()


if __name__ == "__main__":
    unittest.main()
