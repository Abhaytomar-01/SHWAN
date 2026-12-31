"""Final closure tests: interactive conflict resolution, soft-delete restore,
structured fuzzing/invariants, barrier-based concurrency stress, and voice/text parity.

Runs strictly against isolated temporary databases and ephemeral Fernet keys.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.core import SHWANCore
from assistant.voice import confirm
from memory import database, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.episodes import (
    EpisodeProposal,
    classify_episode_outcome,
    validate_episode_proposal,
)
from memory.v2.projects import resolve_project
from memory.v2.retrieval import retrieve_unified
from memory.v2.schema_v3 import SCHEMA_VERSION
from security import audit, authorization as auth_mod
from tools.policy import AutonomyMode, AutonomyPolicy


class MemoryV2FinalClosureTests(unittest.TestCase):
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
            grant = auth_mod.request_user_approval(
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
        return memory_service.migrate_to_v3(
            authorization=grant, backup_path=self.root / f"bak_{os.urandom(3).hex()}.db"
        )

    def _save_mem(self, content, *, category="personal", memory_type="personal",
                  subject="user", status="current", attribute=None, value=None,
                  source="user_chat", sensitivity="normal", project_id=None,
                  valid_until=None):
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
        if valid_until is not None:
            req["valid_until"] = valid_until
            kwargs["valid_until"] = valid_until
        return memory_service.save_memory(
            category, content, None, memory_type, subject, status,
            attribute, value, source, **kwargs,
            authorization=self._approve("save_memory", req),
        )

    # ------------------------------------------------------------------
    # 1. Interactive conflict resolution (text + voice) & rollback
    # ------------------------------------------------------------------
    def test_interactive_conflict_resolution_e2e_and_voice_parity(self):
        self._init_v3()
        m1 = self._save_mem("My favourite game is GTA V.", attribute="favourite game",
                            value="GTA V", source="session_1")
        m2 = self._save_mem("My favourite game is Portal.", attribute="favourite game",
                            value="Portal", source="session_2")
        fake_client = MagicMock()
        core = SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        )
        messages = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            reply = app._handle_message(core, messages, "What is my favourite game?", source="voice")
        self.assertIn("conflicting saved facts", reply.casefold())
        self.assertIn(f"[{m1}]", reply)
        self.assertIn(f"[{m2}]", reply)
        self.assertEqual(messages[-1]["pending_memory_action"], "resolve_conflict")
        fake_client.chat_json.assert_not_called()

        # Out-of-scope ID rejected.
        self.assertIn("not one of the conflicting", app.handle_memory_lifecycle("keep 999", messages=messages))
        # Voice denial clears pending state and leaves both records unchanged.
        with patch.object(confirm, "ask", return_value=False):
            denied = app.handle_memory_lifecycle(f"keep {m2}", messages=messages)
        self.assertIn("cancelled", denied.casefold())
        self.assertIsNone(messages[-1].get("pending_memory_action"))
        self.assertNotIn("pending_conflict", messages[-1])
        self.assertEqual(len(app.current_records()), 2)

        # Re-ask conflict to get a fresh pending prompt, then cancel explicitly.
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, messages, "What is my favourite game?", source="voice")
        self.assertEqual(messages[-1]["pending_memory_action"], "resolve_conflict")
        self.assertIn("cancelled", app.handle_memory_lifecycle("cancel", messages=messages).casefold())
        self.assertIsNone(messages[-1].get("pending_memory_action"))
        self.assertEqual(len(app.current_records()), 2)

        # Re-ask again and approve via voice to resolve atomically, preserving history + supersedes link.
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, messages, "What is my favourite game?", source="voice")
        with patch.object(confirm, "ask", return_value=True):
            ok = app.handle_memory_lifecycle(f"keep {m2}", messages=messages)
        self.assertIn(f"kept memory {m2}", ok)
        self.assertIn(f"superseded {m1}", ok)
        active = app.current_records()
        self.assertEqual([r["id"] for r in active], [m2])
        self.assertEqual(len(memory_service.get_memory_links(relation_type="supersedes")), 1)
        h_grant = self._approve(
            "read_sensitive_memory",
            {"memory_id": m1, "scope": "sensitive_memory_history_read"},
            resource_id=m1, strong=True,
        )
        hist = memory_service.get_memory_history(m1, sensitive_access_authorization=h_grant)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["new_status"], "superseded")

    def test_conflict_resolution_rollback_and_concurrent_race(self):
        self._init_v3()
        m1 = self._save_mem("My favourite editor is Vim.", attribute="favourite editor", value="Vim")
        m2 = self._save_mem("My favourite editor is Helix.", attribute="favourite editor", value="Helix")

        # 1. Forced link-insert error rolls back status + history completely.
        req_rb = {"keep_id": m1, "supersede_ids": (m2,)}
        g_rb = self._approve("resolve_memory_conflict", req_rb, resource_id=m1)

        class FailLinkCursor(sqlite3.Cursor):
            def execute(self, sql, *args):
                if "INSERT OR IGNORE INTO memory_links" in sql:
                    raise sqlite3.OperationalError("simulated link failure")
                return super().execute(sql, *args)

        class FailLinkConn(sqlite3.Connection):
            def cursor(self, *args, **kwargs):
                return super().cursor(FailLinkCursor)

        with patch.object(database, "_connect_db", side_effect=lambda: sqlite3.connect(self.db_path, factory=FailLinkConn)):
            with self.assertRaises(sqlite3.OperationalError):
                memory_service.resolve_memory_conflict(m1, (m2,), authorization=g_rb)
        self.assertEqual(len(app.current_records()), 2)
        self.assertEqual(memory_service.get_memory_links(), [])

        # 2. Barrier-synchronized opposite resolutions: EXACTLY 1 succeeds!
        g1 = self._approve("resolve_memory_conflict", {"keep_id": m1, "supersede_ids": (m2,)}, resource_id=m1)
        g2 = self._approve("resolve_memory_conflict", {"keep_id": m2, "supersede_ids": (m1,)}, resource_id=m2)
        barrier = threading.Barrier(2)

        def run(keep_id, sup_id, grant):
            barrier.wait()
            try:
                memory_service.resolve_memory_conflict(keep_id, (sup_id,), authorization=grant)
                return "ok"
            except Exception:
                return "err"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run, m1, m2, g1)
            f2 = pool.submit(run, m2, m1, g2)
            outcomes = [f1.result(), f2.result()]
        self.assertEqual(outcomes.count("ok"), 1)
        self.assertEqual(outcomes.count("err"), 1)
        self.assertEqual(len(app.current_records()), 1)

    def test_project_scoped_expired_past_and_sensitive_do_not_falsely_conflict(self):
        self._init_v3()
        pid = memory_service.save_project(
            "SHWAN", "Assistant",
            authorization=self._approve("save_project", {
                "name": "SHWAN", "description": "Assistant",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        # Global vs project-scoped attribute -> no conflict.
        self._save_mem("My favourite editor is Neovim.", attribute="favourite editor", value="Neovim")
        self._save_mem("My favourite editor is VSCode.", attribute="favourite editor",
                       value="VSCode", category="project", project_id=pid)
        # Expired vs active -> no conflict.
        self._save_mem("My favourite colour is blue.", attribute="favourite colour",
                       value="blue", valid_until="2020-01-01T00:00:00+00:00")
        self._save_mem("My favourite colour is green.", attribute="favourite colour", value="green")
        # Superseded/past vs active -> no conflict.
        self._save_mem("My favourite food is ramen.", attribute="favourite food", value="ramen", status="past")
        self._save_mem("My favourite food is tacos.", attribute="favourite food", value="tacos")
        # Sensitive fact with same attribute -> never enters conflict_options!
        self._save_mem("My favourite food is SECRET-DISH.", attribute="favourite food",
                       value="SECRET-DISH", sensitivity="sensitive")

        res_ed = memory_service.retrieve_memories_unified("What is my favourite editor?")
        self.assertFalse(res_ed.conflict_detected)
        res_col = memory_service.retrieve_memories_unified("What is my favourite colour?")
        self.assertFalse(res_col.conflict_detected)
        res_food = memory_service.retrieve_memories_unified("What is my favourite food?")
        self.assertFalse(res_food.conflict_detected)
        self.assertTrue(any("tacos" in h.content for h in res_food.hits))
        self.assertFalse(any("SECRET-DISH" in h.content for h in res_food.hits))

    # ------------------------------------------------------------------
    # 2. Soft-delete & restore lifecycle
    # ------------------------------------------------------------------
    def test_soft_delete_and_restore_memory_lifecycle(self):
        self._init_v3()
        mid = self._save_mem("Temporary restore test note.")
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            arch = app.handle_memory_lifecycle("Archive the memory about restore test note.")
        self.assertIn("Archived memory", arch)
        self.assertEqual(app.current_records(), [])

        # Missing grant rejected at service boundary.
        with self.assertRaises(PermissionError):
            memory_service.restore_memory(mid, authorization="fake")

        # Natural-language restore brings memory back with full history preserved.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            rest = app.handle_memory_lifecycle(f"Restore memory {mid}.")
        self.assertIn(f"Restored memory {mid}", rest)
        self.assertEqual([r["id"] for r in app.current_records()], [mid])
        self.assertEqual(len(memory_service.get_memory_history(mid)), 2)

    # ------------------------------------------------------------------
    # 3. Deterministic structured fuzz / property-invariant tests
    # ------------------------------------------------------------------
    def test_structured_fuzz_invariants(self):
        rng = random.Random(2026)

        # Invariant 1: classify_episode_outcome never turns missing/malformed into "success".
        bad_outcomes = [None, "", "  ", 123, [], {}, "done", "ok", "completed", "maybe", "ERR"]
        for _ in range(200):
            ev_type = rng.choice(["task_outcome", "outcome", "milestone", "decision", "user_note"])
            status = rng.choice(["active", "archived", "soft_deleted", "pending"])
            raw = rng.choice(bad_outcomes)
            out = classify_episode_outcome({
                "event_type": ev_type,
                "status": status,
                "provenance": {"task_outcome": raw} if rng.random() > 0.3 else None,
            })
            if status != "active":
                self.assertEqual(out, "inactive")
            else:
                self.assertNotEqual(out, "success")
                if ev_type == "milestone":
                    self.assertEqual(out, "milestone")

        # Invariant 2: validate_episode_proposal always rejects transcript dumps & fake successes.
        for _ in range(100):
            prefix = rng.choice(["User: ", "Assistant: ", "SHWAN: ", "System: "])
            with self.assertRaises(ValueError):
                validate_episode_proposal(EpisodeProposal(
                    summary=f"{prefix}message {rng.randint(1, 999)}",
                    event_type="user_note",
                ))
            bad_state = rng.choice(["failed", "unknown", "interrupted", "cancelled"])
            with self.assertRaises(ValueError):
                validate_episode_proposal(
                    EpisodeProposal(summary="Completed step successfully.", event_type="task_outcome"),
                    actual_task_outcome=bad_state,
                )

        # Invariant 3: sensitive/restricted records never surface without genuine grant.
        for i in range(100):
            sens = rng.choice(["sensitive", "restricted", "SENSITIVE", "Restricted"])
            token = f"FUZZSECRET_{i}"
            mems = [{
                "id": i, "category": "personal", "content": f"My secret is {token}.",
                "memory_type": "personal", "subject": "secret", "status": "current",
                "attribute": "secret", "value": token, "sensitivity": sens,
                "created_at": "2026-12-01T00:00:00+00:00",
            }]
            res = retrieve_unified(f"What is my secret {token}?", memories=mems)
            self.assertEqual(res.hits, ())

        # Invariant 4: generic terms alone never uniquely resolve a project.
        projs = [
            {"project_id": "p1", "name": "AI Assistant Alpha"},
            {"project_id": "p2", "name": "Web App Beta"},
        ]
        generic_queries = [
            "my AI project", "the app", "assistant system", "my tool",
            "web app", "ai assistant", "what projects am I building",
        ]
        for q in generic_queries:
            self.assertNotEqual(resolve_project(q, projs).status, "unique", f"Failed on {q!r}")


if __name__ == "__main__":
    unittest.main()
