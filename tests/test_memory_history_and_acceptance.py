"""Adversarial tests for memory-history sensitivity, link privacy,
authoritative episodic persistence, outcome classification, and LLM prompt safety.

Runs strictly against isolated temporary databases and ephemeral test keys.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.core import SHWANCore
from assistant.intelligence.schemas import OutcomeStatus, StructuredTask, Subtask
from assistant.voice import confirm
from memory import database, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.episodes import EpisodeProposal, classify_episode_outcome
from memory.v2.schema_v3 import SCHEMA_VERSION
from memory.v2.task_bridge import propose_episode_from_task, record_approved_task_episode
from security import audit, authorization as auth_mod
from tools.policy import AutonomyMode, AutonomyPolicy


class MemoryHistoryAndAcceptanceTests(unittest.TestCase):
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
            authorization=grant, backup_path=self.root / f"bak_{os.urandom(3).hex()}.db"
        )

    def _save_mem(self, content, *, category="personal", memory_type="personal",
                  subject="user", status="current", attribute=None, value=None,
                  source="user_chat", sensitivity="normal", project_id=None):
        req = dict(
            category=category, content=content, embedding=None,
            memory_type=memory_type, subject=subject, status=status,
            attribute=attribute, value=value, source=source,
            sensitivity=sensitivity,
        )
        kwargs = dict(sensitivity=sensitivity)
        if project_id is not None:
            req["project_id"] = project_id
            kwargs["project_id"] = project_id
        return memory_service.save_memory(
            category, content, None, memory_type, subject, status,
            attribute, value, source, **kwargs,
            authorization=self._approve("save_memory", req),
        )

    def _update_mem(self, mid, new_content, *, category="personal",
                    memory_type="personal", subject="user", status="current"):
        req = dict(
            memory_id=mid, new_category=category, new_content=new_content,
            new_embedding=[0.1], memory_type=memory_type, subject=subject,
            status=status,
        )
        grant = self._approve("update_memory_with_history", req, resource_id=mid, strong=True)
        self.assertTrue(memory_service.update_memory_with_history(
            mid, category, new_content, [0.1], memory_type, subject, status,
            authorization=grant,
        ))

    # ------------------------------------------------------------------
    # 1. Memory-history sensitivity bypasses closed
    # ------------------------------------------------------------------
    def test_memory_history_protects_sensitive_restricted_orphan_downgraded_and_malformed(self):
        self._init_v3()
        m_norm = self._save_mem("Normal fact v1.", sensitivity="normal")
        self._update_mem(m_norm, "Normal fact v2.")
        m_sens = self._save_mem("Sensitive secret v1.", sensitivity="sensitive")
        self._update_mem(m_sens, "Sensitive secret v2.")
        m_rest = self._save_mem("Restricted secret v1.", sensitivity="restricted")
        self._update_mem(m_rest, "Restricted secret v2.")

        # Normal history readable without extra grant.
        norm_hist = memory_service.get_memory_history(m_norm)
        self.assertEqual(len(norm_hist), 1)
        self.assertEqual(norm_hist[0]["old_sensitivity"], "normal")

        # Sensitive & restricted history hidden by default (no content, no decryption).
        self.assertEqual(memory_service.get_memory_history(m_sens), [])
        self.assertEqual(memory_service.get_memory_history(m_rest), [])

        # display_memory_history() prints zero secrets.
        buf = io.StringIO()
        with redirect_stdout(buf):
            app.display_memory_history(m_sens)
            app.display_memory_history(m_rest)
        self.assertNotIn("Sensitive secret", buf.getvalue())
        self.assertNotIn("Restricted secret", buf.getvalue())

        # Downgraded parent (sensitive -> normal) STILL hides prior sensitive history row!
        conn = database._connect_db()
        try:
            conn.execute("UPDATE memories SET sensitivity = 'normal' WHERE id = ?", (m_sens,))
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(memory_service.get_memory_history(m_sens), [])

        # Authorized single-use strong grant reads sensitive history ONCE.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="CONFIRM"):
            grant = memory_service.authorize_sensitive_history_read(m_sens)
        hist_ok = memory_service.get_memory_history(m_sens, sensitive_access_authorization=grant)
        self.assertEqual(len(hist_ok), 1)
        self.assertEqual(hist_ok[0]["old_content"], "Sensitive secret v1.")

        # Reused grant rejected.
        with self.assertRaises(PermissionError):
            memory_service.get_memory_history(m_sens, sensitive_access_authorization=grant)

        # Fake, boolean, expired, wrong-resource, wrong-operation, wrong-request, wrong-policy grants rejected.
        for bad in (True, False, "yes", {"authorized": True}, object()):
            with self.assertRaises(PermissionError):
                memory_service.get_memory_history(m_sens, sensitive_access_authorization=bad)

        wrong_res = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_norm, "scope": "sensitive_memory_history_read"},
            resource_id=m_norm, strong=True,
        )
        with self.assertRaises(PermissionError):
            memory_service.get_memory_history(m_sens, sensitive_access_authorization=wrong_res)

        wrong_op = self._approve(
            "save_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True,
        )
        with self.assertRaises(PermissionError):
            memory_service.get_memory_history(m_sens, sensitive_access_authorization=wrong_op)

        expired = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True,
        )
        with patch.object(auth_mod.time, "monotonic", return_value=expired.expires_at + 5.0):
            with self.assertRaises(PermissionError):
                memory_service.get_memory_history(m_sens, sensitive_access_authorization=expired)

        g_pv = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True, policy_version="v1",
        )
        with self.assertRaises(PermissionError):
            memory_service.get_memory_history(
                m_sens, sensitive_access_authorization=g_pv, expected_policy_version="v2"
            )

        g_req = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True, request_id="req_1",
        )
        with self.assertRaises(PermissionError):
            memory_service.get_memory_history(
                m_sens, sensitive_access_authorization=g_req, expected_request_id="req_2"
            )

        # Voice cannot bypass strong typed CONFIRM for sensitive history.
        with patch.object(confirm, "ask", return_value=True), patch("builtins.input", return_value="no"):
            self.assertIsNone(memory_service.authorize_sensitive_history_read(m_sens))

        # Audit write failure blocks sensitive history read (fail closed).
        g_aud = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True,
        )
        with patch("memory.database.record_security_event", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                memory_service.get_memory_history(m_sens, sensitive_access_authorization=g_aud)

        # Concurrent replay of a single history grant: EXACTLY 1 thread succeeds!
        g_race = self._approve(
            "read_sensitive_memory",
            {"memory_id": m_sens, "scope": "sensitive_memory_history_read"},
            resource_id=m_sens, strong=True,
        )

        def try_hist(_):
            try:
                return ("ok", len(memory_service.get_memory_history(m_sens, sensitive_access_authorization=g_race)))
            except PermissionError:
                return ("denied", 0)

        with ThreadPoolExecutor(max_workers=8) as pool:
            race_res = list(pool.map(try_hist, range(8)))
        self.assertEqual(sum(1 for t, _ in race_res if t == "ok"), 1)

        # Malformed sensitivity metadata on parent fails closed.
        conn = database._connect_db()
        try:
            conn.execute("UPDATE memories SET sensitivity = 'weird_invalid' WHERE id = ?", (m_norm,))
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(memory_service.get_memory_history(m_norm), [])

        # Orphan history row (deleted parent) fails closed without grant.
        conn = database._connect_db()
        try:
            conn.execute("DELETE FROM memories WHERE id = ?", (m_rest,))
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(memory_service.get_memory_history(m_rest), [])

    # ------------------------------------------------------------------
    # 2. memory_links hides links referencing sensitive/restricted items
    # ------------------------------------------------------------------
    def test_memory_links_excludes_sensitive_endpoints_without_grant(self):
        self._init_v3()
        pid = memory_service.save_project(
            "SHWAN", "Assistant",
            authorization=self._approve("save_project", {
                "name": "SHWAN", "description": "Assistant",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        m_pub = self._save_mem("Public note.", category="project", project_id=pid, sensitivity="normal")
        m_sec = self._save_mem("Secret key note.", category="project", project_id=pid, sensitivity="sensitive")
        for mid in (m_pub, m_sec):
            req = {
                "source_type": "memory", "source_id": str(mid),
                "target_type": "project", "target_id": pid,
                "relation_type": "relates_to_project",
                "provenance": {}, "confidence": 0.9,
            }
            memory_service.create_memory_link(
                "memory", mid, "project", pid, "relates_to_project", confidence=0.9,
                authorization=self._approve("create_memory_link", req),
            )
        public_links = memory_service.get_memory_links(target_type="project", target_id=pid)
        self.assertEqual([l["source_id"] for l in public_links], [str(m_pub)])

    # ------------------------------------------------------------------
    # 3. Canonical task outcome & milestone classification
    # ------------------------------------------------------------------
    def test_classify_episode_outcome_never_infers_success(self):
        self.assertEqual(classify_episode_outcome({"event_type": "task_outcome", "status": "active", "provenance": {}}), "unknown")
        self.assertEqual(classify_episode_outcome({"event_type": "task_outcome", "status": "active", "provenance": {"task_outcome": 123}}), "unknown")
        self.assertEqual(classify_episode_outcome({"event_type": "outcome", "status": "active", "provenance": {}}), "unknown")
        self.assertEqual(classify_episode_outcome({"event_type": "milestone", "status": "active", "provenance": {}}), "milestone")
        self.assertEqual(classify_episode_outcome({"event_type": "task_outcome", "status": "archived", "provenance": {"task_outcome": "success"}}), "inactive")
        for status in ("success", "failed", "partial", "unknown", "requires_user_input", "interrupted", "cancelled", "pending"):
            self.assertEqual(
                classify_episode_outcome({"event_type": "task_outcome", "status": "active", "provenance": {"task_outcome": status}}),
                status,
            )

        self._init_v3()
        ms_req = EpisodeProposal(summary="Reached beta milestone.", event_type="milestone").to_request_dict()
        memory_service.save_episode(
            ms_req["summary"], "milestone", authorization=self._approve("save_episode", ms_req)
        )
        ok_req = EpisodeProposal(
            summary="Completed build.", event_type="task_outcome",
            provenance={"task_outcome": "success"}, task_run_id="t_ok_cls",
        ).to_request_dict()
        memory_service.save_episode(
            ok_req["summary"], "task_outcome", task_run_id="t_ok_cls",
            provenance=ok_req["provenance"], authorization=self._approve("save_episode", ok_req)
        )
        reply = app.handle_memory_lifecycle("What did I finish recently?")
        self.assertIn("Completed tasks: Completed build.", reply)
        self.assertIn("Milestones (progress only): Reached beta milestone.", reply)

    # ------------------------------------------------------------------
    # 4. Authoritative single episodic persistence path
    # ------------------------------------------------------------------
    def test_record_approved_task_episode_is_single_atomic_path(self):
        self._init_v3()
        task = StructuredTask(
            "t_single_1", "Run check", "Run check", "single_action",
            (Subtask("s1", "Run", "check", status="completed"),), status="completed",
        )
        prop = propose_episode_from_task(task, OutcomeStatus.SUCCESS)
        with self.assertRaises(PermissionError):
            record_approved_task_episode(prop, authorization=None)

        req = {**prop.to_request_dict(), "atomic_links": True}
        res = record_approved_task_episode(
            prop, authorization=self._approve("save_episode_with_links", req)
        )
        self.assertEqual(len(res["links"]), 1)
        # Replay deduplicates cleanly.
        res2 = record_approved_task_episode(
            prop, authorization=self._approve("save_episode_with_links", req)
        )
        self.assertEqual(res2["episode_id"], res["episode_id"])

    # ------------------------------------------------------------------
    # 5. End-to-end LLM prompt check across voice and text parity
    # ------------------------------------------------------------------
    def test_actual_llm_prompt_excludes_sensitive_restricted_and_cross_project_for_voice_and_text(self):
        self._init_v3()
        p1 = memory_service.save_project(
            "SHWAN", "Local voice agent",
            authorization=self._approve("save_project", {
                "name": "SHWAN", "description": "Local voice agent",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        self._save_mem("SHWAN uses encrypted SQLite.", category="project", memory_type="project",
                       subject="SHWAN", project_id=p1, sensitivity="normal")
        self._save_mem("SHWAN PIN is SENS-PROMPT-111.", category="project", memory_type="project",
                       subject="SHWAN", project_id=p1, sensitivity="sensitive")
        self._save_mem("SHWAN KEY is REST-PROMPT-222.", category="project", memory_type="project",
                       subject="SHWAN", project_id=p1, sensitivity="restricted")

        for channel in ("text", "voice"):
            fake_client = MagicMock()
            fake_client.chat_json.return_value = json.dumps({"type": "response", "response": "SHWAN uses SQLite."})
            core = SHWANCore(
                ollama_client=fake_client,
                policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
            )
            with patch.object(app, "retrieve_relevant_memories", return_value=[]), \
                 patch.object(app, "capture_memories", return_value=False), \
                 patch.object(app, "answer_from_facts", return_value=None), \
                 patch.object(app, "generate_local_memory_answer", return_value={"status": "not_found", "answer": None}):
                app._handle_message(core, [], "What database does my SHWAN project use?", source=channel)
            prompt = fake_client.chat_json.call_args.args[0][0]["content"]
            self.assertIn("encrypted SQLite", prompt)
            self.assertNotIn("SENS-PROMPT-111", prompt)
            self.assertNotIn("REST-PROMPT-222", prompt)

    def test_unified_retrieval_suppresses_contradictions_and_prefetches_before_legacy(self):
        self._init_v3()
        p1 = memory_service.save_project(
            "AI Assistant SHWAN", "Local voice agent",
            authorization=self._approve("save_project", {
                "name": "AI Assistant SHWAN", "description": "Local voice agent",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        memory_service.save_project(
            "AI Baking Assistant", "Sourdough timer",
            authorization=self._approve("save_project", {
                "name": "AI Baking Assistant", "description": "Sourdough timer",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        self._save_mem("SHWAN runs locally.", category="project", memory_type="project",
                       subject="SHWAN", project_id=p1)
        # Contradictory single-valued attribute facts.
        self._save_mem("My favourite game is GTA V.", attribute="favourite game", value="GTA V")
        self._save_mem("My favourite game is Portal.", attribute="favourite game", value="Portal")

        res = memory_service.retrieve_memories_unified("What is my favourite game?")
        self.assertTrue(res.conflict_detected)
        self.assertIn("favourite game", res.conflicting_attributes)
        self.assertFalse(any("GTA V" in h.content or "Portal" in h.content for h in res.hits))

        # Ambiguous project request MUST short-circuit BEFORE answer_from_facts & LLM.
        fake_client = MagicMock()
        core = SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        )
        with patch.object(app, "answer_from_facts", side_effect=AssertionError("legacy ran first")), \
             patch.object(app, "generate_local_memory_answer", side_effect=AssertionError("legacy semantic ran")):
            reply = app._handle_message(core, [], "What is my AI assistant project?")
        self.assertIn("multiple matching projects", reply.casefold())
        fake_client.chat_json.assert_not_called()

        # Unified retrieval failure never silently falls back to legacy retrieval.
        with patch.object(app, "retrieve_memories_unified", side_effect=RuntimeError("boom")), \
             patch.object(app, "retrieve_relevant_memories", return_value=[]):
            lines, failed = app.get_unified_context_memories("What is my favourite game?")
        self.assertEqual(lines, [])
        self.assertEqual(failed.hits, ())

    def test_partial_schema_history_fails_closed_without_grant(self):
        # Schema v2 DB has memories & memory_history WITHOUT sensitivity columns.
        memory_service.initialize_memory_store()
        mid = memory_service.save_memory(
            "personal", "Legacy private note.", None, "personal", "note",
            "current", "note", "private", "test",
            authorization=self._approve("save_memory", dict(
                category="personal", content="Legacy private note.", embedding=None,
                memory_type="personal", subject="note", status="current",
                attribute="note", value="private", source="test",
            )),
        )
        upd_req = dict(
            memory_id=mid, new_category="personal", new_content="Updated legacy note.",
            new_embedding=[0.1], memory_type="personal", subject="note", status="current",
        )
        memory_service.update_memory_with_history(
            mid, "personal", "Updated legacy note.", [0.1], "personal", "note", "current",
            authorization=self._approve("update_memory_with_history", upd_req, resource_id=mid, strong=True),
        )
        # Without strong grant: MUST return [] (never assume unclassified legacy history is normal).
        self.assertEqual(database.get_memory_history(mid), [])
        # With strong resource-bound grant: succeeds once.
        grant = self._approve(
            "read_sensitive_memory",
            {"memory_id": mid, "scope": "sensitive_memory_history_read"},
            resource_id=mid, strong=True,
        )
        rows = database.get_memory_history(mid, sensitive_access_authorization=grant)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["old_content"], "Legacy private note.")


if __name__ == "__main__":
    unittest.main()
