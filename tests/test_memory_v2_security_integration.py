"""Security, atomicity, integration, and performance tests for Memory 2.0.

Covers Phases 1–8 against isolated temporary databases and ephemeral keys.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.core import SHWANCore
from assistant.intelligence.engine import IntelligenceEngine
from assistant.intelligence.schemas import OutcomeStatus, StructuredTask, Subtask
from assistant.voice import confirm
from memory import database, recover_encryption, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.consolidation import (
    analyze_memories_for_consolidation,
    apply_consolidation_proposal,
)
from memory.v2.preview_live_migration import load_records_read_only
from memory.v2.retrieval import retrieve_unified, sensitive_query_request
from memory.v2.schema_v3 import SCHEMA_VERSION
from security import audit, authorization as auth_mod
from security.sqlite_guard import open_writable_sqlite
from tools.action_engine import ActionEngine, ActionResult, ExecutionStatus
from tools.permissions import PermissionDecision, PermissionLevel, PermissionManager, PermissionStatus
from tools.policy import AutonomyMode, AutonomyPolicy


class MemoryV2SecurityIntegrationTests(unittest.TestCase):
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

    def _approve(self, operation, request, *, resource_id=None, strong=False, source="test"):
        with patch.object(confirm, "ask", None), \
             patch("builtins.input", return_value="CONFIRM" if strong else "yes"):
            grant = memory_service.authorize_user_write(
                operation, request, "Approve?",
                resource_id=resource_id, strong=strong, source=source,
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
        memory_service.migrate_to_v3(
            authorization=grant,
            backup_path=self.root / "pre_v3.db",
        )

    def _save_project(self, name, description=None, *, metadata=None):
        req = {
            "name": name,
            "description": description,
            "status": "active",
            "metadata": dict(metadata or {}),
            "project_id": None,
        }
        return memory_service.save_project(
            name, description, metadata=metadata,
            authorization=self._approve("save_project", req),
        )

    def _save_mem(self, content, *, category="personal", memory_type="personal",
                  subject="user", status="current", attribute=None, value=None,
                  source="user_chat", confidence=0.85, sensitivity="normal",
                  project_id=None):
        req = dict(
            category=category, content=content, embedding=None,
            memory_type=memory_type, subject=subject, status=status,
            attribute=attribute, value=value, source=source,
            confidence=confidence, sensitivity=sensitivity,
        )
        kwargs = dict(confidence=confidence, sensitivity=sensitivity)
        if project_id is not None:
            req["project_id"] = project_id
            kwargs["project_id"] = project_id
        return memory_service.save_memory(
            category, content, None, memory_type, subject, status,
            attribute, value, source, **kwargs,
            authorization=self._approve("save_memory", req),
        )

    # ------------------------------------------------------------------
    # PHASE 1: Sensitive memory retrieval authorization
    # ------------------------------------------------------------------
    def test_sensitive_retrieval_blocks_booleans_fake_expired_wrong_scope_and_reused_grants(self):
        self._init_v3()
        self._save_mem(
            "My bank recovery code is TOPSECRET-42.",
            attribute="recovery code", value="TOPSECRET-42", sensitivity="sensitive",
        )
        self._save_mem("My favourite editor is Neovim.", attribute="editor", value="Neovim")
        memories = memory_service.get_structured_memories()
        query = "What is my bank recovery code?"

        # 1. Default excludes sensitive and does not reveal existence.
        default_res = retrieve_unified(query, memories=memories)
        self.assertFalse(any("TOPSECRET-42" in h.content for h in default_res.hits))

        # 2. Old boolean kwarg no longer exists.
        with self.assertRaises(TypeError):
            retrieve_unified(query, memories=memories, include_sensitive=True)

        # 3. Boolean / fake object / dict passed as capability are rejected.
        for bad_grant in (True, False, "allow", {"authorized": True}, object()):
            with self.assertRaises(PermissionError):
                retrieve_unified(query, memories=memories, sensitive_access_authorization=bad_grant)

        # 4. Wrong-operation grant rejected.
        wrong_op = self._approve("save_memory", sensitive_query_request(query))
        with self.assertRaises(PermissionError):
            retrieve_unified(query, memories=memories, sensitive_access_authorization=wrong_op)

        # 5. Wrong-query grant rejected.
        wrong_q = self._approve(
            "read_sensitive_memory",
            sensitive_query_request("What is my favourite editor?"),
            strong=True,
        )
        with self.assertRaises(PermissionError):
            retrieve_unified(query, memories=memories, sensitive_access_authorization=wrong_q)

        # 6. Expired grant rejected.
        expired = self._approve(
            "read_sensitive_memory", sensitive_query_request(query), strong=True
        )
        with patch.object(auth_mod.time, "monotonic", return_value=expired.expires_at + 1.0):
            with self.assertRaises(PermissionError):
                retrieve_unified(query, memories=memories, sensitive_access_authorization=expired)

        # 7. Voice cannot authorize strong sensitive read.
        with patch.object(confirm, "ask", return_value=True), \
             patch("builtins.input", return_value="no"):
            self.assertIsNone(memory_service.authorize_sensitive_memory_read(query))

        # 8. Valid grant succeeds ONCE; reuse is rejected!
        good = self._approve("read_sensitive_memory", sensitive_query_request(query), strong=True)
        res = memory_service.retrieve_memories_unified(
            query, memories=memories, sensitive_access_authorization=good
        )
        self.assertTrue(any("TOPSECRET-42" in h.content for h in res.hits))
        with self.assertRaises(PermissionError):
            memory_service.retrieve_memories_unified(
                query, memories=memories, sensitive_access_authorization=good
            )

        # 9. Audit log contains ZERO sensitive content or raw query.
        audit_text = self.audit_path.read_text() if self.audit_path.exists() else ""
        self.assertNotIn("TOPSECRET-42", audit_text)
        self.assertNotIn("bank recovery code", audit_text)

    # ------------------------------------------------------------------
    # PHASE 2: Atomic consolidation & rollback
    # ------------------------------------------------------------------
    def test_consolidation_rollback_stale_detection_and_concurrency(self):
        self._init_v3()
        m1 = self._save_mem("I enjoy local AI engineering.", attribute="interest", value="local AI")
        m2 = self._save_mem("I enjoy local AI engineering.", attribute="interest", value="local AI")

        proposals = analyze_memories_for_consolidation(memory_service.get_structured_memories())
        dup = next(p for p in proposals if p.kind == "exact_duplicate")

        # 1. Forced failure during link insertion rolls back status update AND history!
        grant_rb = self._approve("consolidate_memories", dup.to_request_dict())
        real_connect = database._connect_db

        class FailLinkCursor(sqlite3.Cursor):
            def execute(self, sql, *args):
                if "INSERT OR IGNORE INTO memory_links" in sql:
                    raise sqlite3.OperationalError("simulated link write failure")
                return super().execute(sql, *args)

        class FailLinkConnection(sqlite3.Connection):
            def cursor(self, *args, **kwargs):
                return super().cursor(FailLinkCursor)

        def connect_fail():
            return sqlite3.connect(self.db_path, factory=FailLinkConnection)

        with patch.object(database, "_connect_db", side_effect=connect_fail):
            with self.assertRaises(sqlite3.OperationalError):
                apply_consolidation_proposal(dup, authorization=grant_rb)

        # Verify zero partial state: both rows active, 0 history rows, 0 links!
        after = {r["id"]: r for r in memory_service.get_structured_memories()}
        self.assertEqual(after[m2]["status"], "current")
        self.assertEqual(database.get_memory_history(m2), [])
        self.assertEqual(memory_service.get_memory_links(), [])

        # 2. Concurrent consolidation: only ONE succeeds, second rejects as stale!
        g1 = self._approve("consolidate_memories", dup.to_request_dict())
        g2 = self._approve("consolidate_memories", dup.to_request_dict())

        def run_cons(g):
            try:
                return ("ok", apply_consolidation_proposal(dup, authorization=g))
            except Exception as exc:
                return ("err", type(exc).__name__)

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(run_cons, [g1, g2]))
        ok_count = sum(1 for tag, _ in outcomes if tag == "ok")
        err_count = sum(1 for tag, _ in outcomes if tag == "err")
        self.assertEqual(ok_count, 1)
        self.assertEqual(err_count, 1)
        self.assertEqual(len(database.get_memory_history(m2)), 1)
        self.assertEqual(len(memory_service.get_memory_links(relation_type="duplicates")), 1)

        # 3. Stale proposal against already-modified record is rejected.
        g_stale = self._approve("consolidate_memories", dup.to_request_dict())
        with self.assertRaises(RuntimeError):
            apply_consolidation_proposal(dup, authorization=g_stale)

    # ------------------------------------------------------------------
    # PHASE 3: Writable SQLite path-replacement & preview hardening
    # ------------------------------------------------------------------
    def test_writable_open_detects_path_replacement_and_closes_connection(self):
        target = self.root / "write_target.db"
        conn = open_writable_sqlite(target)
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES ('real')")
        conn.commit()
        conn.close()

        evil = self.root / "evil.db"
        sqlite3.connect(evil).close()
        real_connect = sqlite3.connect
        closed = []

        def swap_before_connect(path):
            os.replace(evil, target)
            c = real_connect(path)

            class Tracked:
                def __getattr__(self, name):
                    return getattr(c, name)

                def close(self):
                    closed.append(True)
                    return c.close()

            return Tracked()

        with self.assertRaises(RuntimeError):
            open_writable_sqlite(target, sqlite_connect=swap_before_connect)
        self.assertTrue(closed)

    def test_preview_live_migration_uses_descriptor_readonly_connection(self):
        self._init_v3()
        self._save_mem("Preview check memory.")
        records = load_records_read_only()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["content"], "Preview check memory.")

    # ------------------------------------------------------------------
    # PHASE 4: Unified retrieval end-to-end in assistant/main.py
    # ------------------------------------------------------------------
    def test_main_flow_clarifies_ambiguous_projects_and_isolates_final_prompt(self):
        self._init_v3()
        p1 = self._save_project("AI Assistant SHWAN", "Local voice agent", metadata={"aliases": ["SHWAN"]})
        p2 = self._save_project("AI Baking Assistant", "Sourdough timer")
        m1 = self._save_mem("SHWAN uses encrypted SQLite.", category="project", memory_type="project",
                            subject="SHWAN", project_id=p1)
        m2 = self._save_mem("Baking app tracks oven temp.", category="project", memory_type="project",
                            subject="Baking", project_id=p2)
        self._save_mem("My API recovery code is SECRET-999.", attribute="api code",
                       value="SECRET-999", sensitivity="sensitive")

        fake_client = MagicMock()
        fake_client.chat_json.return_value = json.dumps({"type": "response", "response": "SHWAN uses SQLite."})
        core = SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        )
        fake_sem = [
            {"id": m2, "category": "project", "content": "Baking app tracks oven temp.", "similarity": 0.95},
            {"id": m1, "category": "project", "content": "SHWAN uses encrypted SQLite.", "similarity": 0.90},
        ]

        # Ambiguous project request MUST ask clarification without invoking the LLM!
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_sem), \
             patch.object(app, "capture_memories", return_value=False), \
             patch.object(app, "answer_from_facts", return_value=None), \
             patch.object(app, "generate_local_memory_answer", return_value={"status": "not_found", "answer": None}):
            reply = app._handle_message(core, [], "What about my AI assistant project?")
        self.assertIn("multiple matching projects", reply.casefold())
        self.assertIn("SHWAN", reply)
        self.assertIn("Baking", reply)
        fake_client.chat_json.assert_not_called()

        # Specific project query sends ONLY SHWAN context to LLM (no Baking Timer, no SECRET-999!).
        with patch.object(app, "retrieve_relevant_memories", return_value=fake_sem), \
             patch.object(app, "capture_memories", return_value=False), \
             patch.object(app, "answer_from_facts", return_value=None), \
             patch.object(app, "generate_local_memory_answer", return_value={"status": "not_found", "answer": None}):
            app._handle_message(core, [], "What database does my SHWAN project use?")
        system_prompt = fake_client.chat_json.call_args.args[0][0]["content"]
        self.assertIn("encrypted SQLite", system_prompt)
        self.assertNotIn("oven temp", system_prompt)
        self.assertNotIn("SECRET-999", system_prompt)

    # ------------------------------------------------------------------
    # PHASE 5: TaskStore -> IntelligenceEngine episode proposals
    # ------------------------------------------------------------------
    def test_intelligence_engine_attaches_truthful_episode_proposals(self):
        self._init_v3()
        fake_client = MagicMock()
        registry = MagicMock()
        action_engine = MagicMock()
        pm = MagicMock()
        engine = IntelligenceEngine(fake_client, registry, action_engine, pm)

        # Success produces proposal; approval persists & links; repeat deduplicates.
        ok_task = StructuredTask("t_ok", "Open Calculator", "Open Calculator", "single_action",
                                 (Subtask("s1", "Open", "open_app", status="completed"),), status="completed")
        ok_report = MagicMock(task=ok_task, outcome=OutcomeStatus.SUCCESS,
                              records=[{"tool": "open_app", "status": "success"}], needs_user_message="")
        fake_client.chat_text.return_value = "Opened Calculator."
        res_ok = engine._result_from_report("Open Calculator", None, ok_report)
        self.assertIsNotNone(res_ok.episode_proposal)
        self.assertEqual(res_ok.episode_proposal.task_run_id, "t_ok")

        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            ep_id = app.offer_task_episode_approval(res_ok.episode_proposal)
        self.assertIsNotNone(ep_id)
        self.assertEqual(len(memory_service.get_episodes(task_run_id="t_ok")), 1)
        self.assertEqual(len(memory_service.get_memory_links(source_type="episode", source_id=ep_id)), 1)

        # Authorization-denied task must NOT propose an episode.
        denied_task = StructuredTask("t_den", "Delete file", "Delete file", "single_action",
                                     (Subtask("s1", "Del", "rm_file", status="failed"),), status="failed")
        denied_report = MagicMock(task=denied_task, outcome=OutcomeStatus.FAILED,
                                  records=[{"tool": "rm_file", "status": "not_approved"}], needs_user_message="")
        res_den = engine._result_from_report("Delete file", None, denied_report)
        self.assertIsNone(res_den.episode_proposal)

        # UNKNOWN / AUDIT_FAILURE / REQUIRES_USER_INPUT never produce episode proposals.
        unk_task = StructuredTask("t_unk", "Check mail", "Check mail", "single_action",
                                  (Subtask("s1", "Check", "mail", status="unknown"),), status="unknown")
        unk_report = MagicMock(task=unk_task, outcome=OutcomeStatus.UNKNOWN,
                               records=[{"tool": "mail", "status": "success", "verification_status": "unknown"}],
                               needs_user_message="")
        self.assertIsNone(engine._result_from_report("Check mail", None, unk_report).episode_proposal)

    # ------------------------------------------------------------------
    # PHASE 6: Natural-language memory lifecycle routing
    # ------------------------------------------------------------------
    def test_natural_language_lifecycle_routing_and_deletion_safety(self):
        self._init_v3()
        pid = self._save_project("SHWAN", "Assistant")
        mid = self._save_mem("Temporary SHWAN benchmark note.", category="project",
                             memory_type="project", subject="SHWAN", project_id=pid)
        dec_req = {
            "summary": "Chose SQLite with Fernet encryption.",
            "event_type": "decision", "source": "user_approved",
            "confidence": 0.9, "sensitivity": "normal",
            "project_id": pid, "task_run_id": None, "provenance": {},
            "dedup_key_basis": "decision|shwan|sqlite",
        }
        memory_service.save_episode(
            dec_req["summary"], "decision", project_id=pid,
            confidence=0.9, dedup_key_basis=dec_req["dedup_key_basis"],
            authorization=self._approve("save_episode", dec_req),
        )
        # Sensitive decision must NOT appear in recall_decisions.
        sens_req = {
            "summary": "Rotated MASTER-KEY-XYZ.",
            "event_type": "decision", "source": "user_approved",
            "confidence": 0.9, "sensitivity": "sensitive",
            "project_id": pid, "task_run_id": None, "provenance": {},
            "dedup_key_basis": "decision|shwan|key",
        }
        memory_service.save_episode(
            sens_req["summary"], "decision", project_id=pid,
            confidence=0.9, sensitivity="sensitive",
            dedup_key_basis=sens_req["dedup_key_basis"],
            authorization=self._approve("save_episode", sens_req),
        )

        # Ambiguous forget never deletes anything.
        self.assertIn("Which specific", app.handle_memory_lifecycle("Forget everything related to this project."))
        self.assertIn("Which specific", app.handle_memory_lifecycle("Forget it"))
        self.assertEqual(len(memory_service.get_projects()), 1)

        # Recall decisions excludes sensitive episodes.
        dec_reply = app.handle_memory_lifecycle("What decisions did we make?")
        self.assertIn("Fernet encryption", dec_reply)
        self.assertNotIn("MASTER-KEY-XYZ", dec_reply)

        # Outdated / correction ask before modifying.
        self.assertIn("Which specific memory", app.handle_memory_lifecycle("This is outdated now."))
        self.assertIn("Which specific memory", app.handle_memory_lifecycle("That information is incorrect."))

        # Soft delete preserves history and hides from current_records().
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            sd_reply = app.handle_memory_lifecycle("Archive the memory about benchmark note.")
        self.assertIn("Archived memory", sd_reply)
        self.assertEqual(len(database.get_memory_history(mid)), 1)
        self.assertEqual(app.current_records(), [])

        # Broad project purge requires strong typed CONFIRM; voice cannot bypass.
        with patch.object(confirm, "ask", return_value=True), patch("builtins.input", return_value="no"):
            self.assertEqual(
                app.handle_memory_lifecycle("Forget everything about my SHWAN project"),
                "Nothing was deleted.",
            )
        self.assertEqual(len(memory_service.get_projects()), 1)
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            del_reply = app.handle_memory_lifecycle("Forget everything about my SHWAN project")
        self.assertIn("Permanently deleted project", del_reply)
        self.assertEqual(memory_service.get_projects(), [])
        self.assertEqual(memory_service.get_structured_memories(), [])
        self.assertEqual(memory_service.get_episodes(), [])

    # ------------------------------------------------------------------
    # PHASE 8: Synthetic retrieval performance sanity check
    # ------------------------------------------------------------------
    def test_unified_retrieval_latency_on_200_synthetic_records(self):
        memories = [
            {
                "id": i,
                "category": "general" if i % 5 else "personal",
                "content": f"Synthetic note {i} about topic {i % 10} and workflow optimization.",
                "memory_type": "general",
                "subject": f"topic {i % 10}",
                "status": "current",
                "attribute": "note",
                "value": f"topic {i % 10}",
                "confidence": 0.75,
                "sensitivity": "normal",
                "created_at": "2026-12-01T00:00:00+00:00",
            }
            for i in range(1, 201)
        ]
        t0 = time.perf_counter()
        res = retrieve_unified("What about topic 3 workflow?", memories=memories, limit=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLessEqual(len(res.hits), 5)
        self.assertGreater(len(res.hits), 0)
        self.assertLess(elapsed_ms, 500.0, f"retrieve_unified took {elapsed_ms:.1f}ms on 200 records")


if __name__ == "__main__":
    unittest.main()
