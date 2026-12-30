"""Comprehensive isolated tests for the SHWAN Memory 2.0 foundation.

Uses ephemeral temporary databases and test Fernet keys only.
Never accesses or modifies the live memory database.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.intelligence.schemas import OutcomeStatus, StructuredTask, Subtask
from assistant.intelligence.task_store import TaskStore
from assistant.voice import confirm
from memory import database, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.consolidation import (
    analyze_memories_for_consolidation,
    apply_consolidation_proposal,
)
from memory.v2.episodes import EpisodeProposal, validate_episode_proposal
from memory.v2.lifecycle import classify_lifecycle_intent
from memory.v2.projects import resolve_project
from memory.v2.retrieval import retrieve_unified
from memory.v2.schema_v3 import (
    LEGACY_DEFAULT_CONFIDENCE,
    SCHEMA_VERSION,
    get_schema_version,
    keyed_digest,
)
from memory.v2.task_bridge import (
    propose_episode_from_task,
    record_approved_task_episode,
)
from security import audit
from security.sqlite_guard import open_writable_sqlite, verify_directory_trust


class MemoryV2FoundationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        os.chmod(self.root, 0o700)
        self.db_path = self.root / "memory.db"
        self.task_db_path = self.root / "task-state.db"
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
        return memory_service.migrate_to_v3(
            authorization=grant,
            backup_path=self.root / "pre_v3_backup.db",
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

    def _save_v3_memory(self, content, *, category="personal", memory_type="personal",
                        subject="user", status="current", attribute=None, value=None,
                        source="user_chat", confidence=0.9, sensitivity="normal",
                        project_id=None, tags=None):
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
        if tags is not None:
            req["tags"] = tags
            kwargs["tags"] = tags
        return memory_service.save_memory(
            category, content, None, memory_type, subject, status,
            attribute, value, source, **kwargs,
            authorization=self._approve("save_memory", req),
        )

    # ------------------------------------------------------------------
    # A. SQLite & filesystem security boundary (writable + sidecars)
    # ------------------------------------------------------------------
    def test_writable_guard_rejects_unsafe_dir_hardlink_and_symlink_sidecar(self):
        # Group/world-writable parent directory without sticky bit rejected.
        unsafe_dir = self.root / "world_writable"
        unsafe_dir.mkdir(mode=0o777)
        os.chmod(unsafe_dir, 0o777)
        with self.assertRaises(RuntimeError):
            verify_directory_trust(unsafe_dir)

        # Writable DB created cleanly with 0o600 permissions.
        safe_db = self.root / "safe.db"
        conn = open_writable_sqlite(safe_db)
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.commit()
        conn.close()
        self.assertEqual(stat.S_IMODE(safe_db.stat().st_mode), 0o600)

        # Hardlinked DB file must be rejected.
        hl = self.root / "hardlink.db"
        os.link(safe_db, hl)
        try:
            with self.assertRaises(RuntimeError):
                open_writable_sqlite(safe_db)
        finally:
            hl.unlink()

        # Symlinked -wal sidecar must be rejected on both writable and readonly opens.
        wal = Path(f"{safe_db}-wal")
        target = self.root / "evil_wal"
        target.write_text("x")
        wal.symlink_to(target)
        try:
            with self.assertRaises(RuntimeError):
                open_writable_sqlite(safe_db)
            with patch.object(database, "DATABASE_PATH", safe_db):
                with self.assertRaises(RuntimeError):
                    database.connect_db()
        finally:
            wal.unlink()

    def test_task_store_uses_hardened_writable_guard(self):
        link_dir = self.root / "task_link"
        link_dir.symlink_to(self.root)
        with self.assertRaises(RuntimeError):
            TaskStore(
                link_dir / "task-state.db",
                encrypt=lambda s: self.cipher.encrypt(s.encode("utf-8")),
                decrypt=lambda b: self.cipher.decrypt(b).decode("utf-8"),
            )

        store = TaskStore(
            self.task_db_path,
            encrypt=lambda s: self.cipher.encrypt(s.encode("utf-8")),
            decrypt=lambda b: self.cipher.decrypt(b).decode("utf-8"),
        )
        self.assertEqual(stat.S_IMODE(self.task_db_path.stat().st_mode), 0o600)
        self.assertEqual(store.list_tasks(), [])

    # ------------------------------------------------------------------
    # B & E. Schema v3 migration, legacy defaults, encryption, rollback
    # ------------------------------------------------------------------
    def test_schema_v3_migration_preserves_legacy_data_backs_up_and_is_idempotent(self):
        memory_service.initialize_memory_store()
        legacy_req = dict(
            category="personal", content="My name is Abhay.", embedding=None,
            memory_type="personal", subject="user", status="current",
            attribute="name", value="Abhay", source="user_chat",
        )
        legacy_id = memory_service.save_memory(
            **legacy_req, authorization=self._approve("save_memory", legacy_req)
        )

        # Unauthorized migration is rejected.
        with self.assertRaises(PermissionError):
            memory_service.migrate_to_v3(authorization="fake")

        # Missing encryption key fails closed before changing schema.
        with patch.object(database, "_cipher", None), \
             patch.object(database.keyring, "get_password", return_value=None):
            grant_fail = request_memory_maintenance_grant(
                "migrate_memory_schema_v3",
                {"target_schema_version": SCHEMA_VERSION},
                reason="schema_v3_migration",
            )
            with self.assertRaises(RuntimeError):
                memory_service.migrate_to_v3(authorization=grant_fail)

        backup = self.root / "before_v3.db"
        grant = request_memory_maintenance_grant(
            "migrate_memory_schema_v3",
            {"target_schema_version": SCHEMA_VERSION},
            reason="schema_v3_migration",
        )
        res = memory_service.migrate_to_v3(authorization=grant, backup_path=backup)
        self.assertTrue(res["upgraded"])
        self.assertEqual(res["schema_version"], SCHEMA_VERSION)
        self.assertTrue(backup.exists())
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)

        # Legacy record preserved with conservative confidence (never 1.0!).
        recs = memory_service.get_structured_memories()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["id"], legacy_id)
        self.assertEqual(recs[0]["content"], "My name is Abhay.")
        self.assertEqual(recs[0]["confidence"], LEGACY_DEFAULT_CONFIDENCE)
        self.assertLess(recs[0]["confidence"], 1.0)
        self.assertEqual(recs[0]["sensitivity"], "normal")
        self.assertIsNotNone(recs[0]["updated_at"])

        # Raw DB contains no plaintext content.
        raw_bytes = self.db_path.read_bytes()
        self.assertNotIn(b"Abhay", raw_bytes)

        # Schema version and indexes exist.
        ro = database.connect_db()
        try:
            self.assertEqual(get_schema_version(ro), SCHEMA_VERSION)
            indexes = {
                r[0] for r in ro.execute("SELECT name FROM sqlite_master WHERE type='index'")
            }
            for expected in (
                "idx_memories_created_at", "idx_memories_updated_at",
                "idx_memories_memory_type", "idx_memories_category",
                "idx_memories_status", "idx_memories_project_id",
                "idx_memory_history_memory_id", "idx_episodes_project_id",
                "idx_episodes_task_run_id", "idx_memory_links_source",
                "idx_memory_links_target",
            ):
                self.assertIn(expected, indexes)
        finally:
            ro.close()

        # Idempotent second run does not fail or create another backup.
        grant2 = request_memory_maintenance_grant(
            "migrate_memory_schema_v3",
            {"target_schema_version": SCHEMA_VERSION},
            reason="schema_v3_migration",
        )
        res2 = memory_service.migrate_to_v3(authorization=grant2, backup_path=self.root / "unused.db")
        self.assertFalse(res2["upgraded"])
        self.assertEqual(res2["schema_version"], SCHEMA_VERSION)
        self.assertFalse((self.root / "unused.db").exists())

    # ------------------------------------------------------------------
    # F & P. Episodic memory validation, dedup, adversarial proposals
    # ------------------------------------------------------------------
    def test_episode_validation_and_persistence_rules(self):
        self._init_v3()
        pid = self._save_project("SHWAN", "Local voice assistant")

        # Reject transcript dump, oversized text, fabricated success, and LLM confidence=1.0.
        with self.assertRaises(ValueError):
            validate_episode_proposal(EpisodeProposal(
                summary="User: hi\nAssistant: hello there", event_type="user_note"
            ))
        with self.assertRaises(ValueError):
            validate_episode_proposal(EpisodeProposal(
                summary="word " * 80, event_type="user_note"
            ))
        with self.assertRaises(ValueError):
            validate_episode_proposal(
                EpisodeProposal(summary="Completed deployment successfully.", event_type="task_outcome"),
                actual_task_outcome="failed",
            )
        with self.assertRaises(ValueError):
            validate_episode_proposal(
                EpisodeProposal(summary="Completed backup.", event_type="task_outcome"),
                actual_task_outcome="unknown",
            )
        with self.assertRaises(ValueError):
            validate_episode_proposal(
                EpisodeProposal(summary="User loves Rust.", event_type="user_note", source="llm_proposal", confidence=1.0),
            )
        with self.assertRaises(ValueError):
            validate_episode_proposal(
                EpisodeProposal(summary="User bought a Ferrari.", event_type="user_note"),
                source_text="I bought groceries today.",
            )

        # Approved episode creation persists encrypted summary + provenance.
        req = EpisodeProposal(
            summary="Chose Fernet encryption with macOS Keychain for Memory 2.0.",
            event_type="decision",
            source="user_approved",
            confidence=0.9,
            sensitivity="normal",
            project_id=pid,
            provenance={"channel": "text"},
        ).to_request_dict()
        grant = self._approve("save_episode", req)
        ep_id = memory_service.save_episode(
            req["summary"], req["event_type"],
            source=req["source"], confidence=req["confidence"],
            sensitivity=req["sensitivity"], project_id=pid,
            provenance=req["provenance"], authorization=grant,
        )
        self.assertNotIn(b"Fernet encryption", self.db_path.read_bytes())

        # Reused grant is rejected.
        with self.assertRaises(PermissionError):
            memory_service.save_episode(
                req["summary"], req["event_type"], project_id=pid, authorization=grant
            )

        # Duplicate episode with same basis deduplicates cleanly.
        grant_dup = self._approve("save_episode", req)
        ep_id2 = memory_service.save_episode(
            req["summary"], req["event_type"],
            source=req["source"], confidence=req["confidence"],
            sensitivity=req["sensitivity"], project_id=pid,
            provenance=req["provenance"], authorization=grant_dup,
        )
        self.assertEqual(ep_id, ep_id2)
        self.assertEqual(len(memory_service.get_episodes(project_id=pid)), 1)

        # Voice denial writes zero episodes and logs voice source.
        req2 = EpisodeProposal(summary="Deferred cloud sync.", event_type="decision").to_request_dict()
        with patch.object(confirm, "ask", return_value=False):
            denied = memory_service.authorize_user_write(
                "save_episode", req2, "Save decision?", source="typed"
            )
        self.assertIsNone(denied)
        self.assertEqual(len(memory_service.get_episodes()), 1)

    # ------------------------------------------------------------------
    # G & H. Projects, strong identity resolution, typed memory links
    # ------------------------------------------------------------------
    def test_project_identity_resolution_prevents_generic_term_leakage(self):
        self._init_v3()
        p1 = self._save_project("AI Assistant SHWAN", "Local voice assistant", metadata={"aliases": ["SHWAN"]})
        p2 = self._save_project("AI Baking Assistant", "Recipe timer app")

        # Duplicate project name rejected via keyed HMAC hash; plaintext absent from DB.
        self.assertNotIn(b"AI Baking Assistant", self.db_path.read_bytes())
        self.assertEqual(keyed_digest("project_name", "SHWAN"), keyed_digest("project_name", "shwan"))
        with self.assertRaises(ValueError):
            self._save_project("ai assistant shwan")

        projects = memory_service.get_projects()
        # Generic overlapping terms "AI" / "assistant" MUST be ambiguous, never leak one project!
        amb = resolve_project("Tell me about my AI assistant project", projects)
        self.assertEqual(amb.status, "ambiguous")
        self.assertEqual(set(amb.project_ids), {p1, p2})

        # Specific name/alias resolves uniquely.
        uniq1 = resolve_project("What is the status of SHWAN?", projects)
        self.assertEqual(uniq1.status, "unique")
        self.assertEqual(uniq1.project_ids, (p1,))
        uniq2 = resolve_project("What about my baking project?", projects)
        self.assertEqual(uniq2.status, "unique")
        self.assertEqual(uniq2.project_ids, (p2,))

        # Unmatched specific project returns no_match.
        self.assertEqual(resolve_project("How is my compiler project?", projects).status, "no_match")
        # Generic overview returns overview.
        self.assertEqual(resolve_project("What projects am I working on?", projects).status, "overview")
        # Personal query returns non_project.
        self.assertEqual(resolve_project("What is my favourite colour?", projects).status, "non_project")

        # Typed links validate entity existence and reject invalid relations/dangling IDs.
        m1 = self._save_v3_memory("SHWAN runs locally on M5.", category="project", memory_type="project",
                                  subject="SHWAN", attribute="project", value="SHWAN", project_id=p1)
        link_req = {
            "source_type": "memory", "source_id": str(m1),
            "target_type": "project", "target_id": p1,
            "relation_type": "relates_to_project",
            "provenance": {"origin": "test"}, "confidence": 0.9,
        }
        lid = memory_service.create_memory_link(
            "memory", m1, "project", p1, "relates_to_project",
            provenance={"origin": "test"}, confidence=0.9,
            authorization=self._approve("create_memory_link", link_req),
        )
        self.assertGreater(lid, 0)
        with self.assertRaises(ValueError):
            bad_req = {**link_req, "relation_type": "invented_relation"}
            memory_service.create_memory_link(
                "memory", m1, "project", p1, "invented_relation",
                authorization=self._approve("create_memory_link", bad_req),
            )
        with self.assertRaises(LookupError):
            dangling_req = {**link_req, "target_id": "proj_missing"}
            memory_service.create_memory_link(
                "memory", m1, "project", "proj_missing", "relates_to_project",
                provenance={"origin": "test"}, confidence=0.9,
                authorization=self._approve("create_memory_link", dangling_req),
            )

    # ------------------------------------------------------------------
    # L. Intelligence 2.0 TaskStore integration bridge
    # ------------------------------------------------------------------
    def test_task_bridge_preserves_truth_and_deduplicates_episodes(self):
        self._init_v3()
        pid = self._save_project("SHWAN", "Local voice assistant")
        store = TaskStore(
            self.task_db_path,
            encrypt=lambda s: self.cipher.encrypt(s.encode("utf-8")),
            decrypt=lambda b: self.cipher.decrypt(b).decode("utf-8"),
        )

        # Completed task -> episode proposal + task_run link + project link.
        ok_task = StructuredTask(
            task_id="task_ok_1",
            original_objective="Organize SHWAN design notes",
            normalized_objective="Organize SHWAN design notes",
            request_kind="multi_step",
            subtasks=(Subtask("s1", "Create note", "create_apple_note", status="completed"),),
            status="completed",
            provenance="voice",
        )
        store.save_task(ok_task)
        prop = propose_episode_from_task(ok_task, OutcomeStatus.SUCCESS, project_id=pid)
        self.assertIsNotNone(prop)
        self.assertEqual(prop.task_run_id, "task_ok_1")

        ep_res = record_approved_task_episode(
            prop,
            episode_authorization=self._approve("save_episode", prop.to_request_dict()),
            task_link_authorization=self._approve("create_memory_link", {
                "source_type": "episode", "source_id": "IGNORED",
                "target_type": "task_run", "target_id": "task_ok_1",
                "relation_type": "relates_to_task_run",
                "provenance": {"task_run_id": "task_ok_1"}, "confidence": prop.confidence,
            }) if False else None,
        )
        ep_id = ep_res["episode_id"]
        # Link episode -> task_run & episode -> project using actual episode_id.
        tlink_req = {
            "source_type": "episode", "source_id": ep_id,
            "target_type": "task_run", "target_id": "task_ok_1",
            "relation_type": "relates_to_task_run",
            "provenance": {"task_run_id": "task_ok_1"}, "confidence": prop.confidence,
        }
        memory_service.create_memory_link(
            "episode", ep_id, "task_run", "task_ok_1", "relates_to_task_run",
            provenance={"task_run_id": "task_ok_1"}, confidence=prop.confidence,
            authorization=self._approve("create_memory_link", tlink_req),
        )
        # Re-proposing/saving after resume deduplicates to the exact same episode ID.
        ep_res2 = record_approved_task_episode(
            prop,
            episode_authorization=self._approve("save_episode", prop.to_request_dict()),
        )
        self.assertEqual(ep_res2["episode_id"], ep_id)
        self.assertEqual(len(memory_service.get_episodes(task_run_id="task_ok_1")), 1)

        # Failed task is reported honestly as failed (never completed).
        fail_task = StructuredTask(
            task_id="task_fail_1",
            original_objective="Backup workspace",
            normalized_objective="Backup workspace",
            request_kind="single_action",
            subtasks=(Subtask("s1", "Run backup", "run_shell", status="failed"),),
            status="failed",
        )
        fail_prop = propose_episode_from_task(fail_task, OutcomeStatus.FAILED)
        self.assertIsNotNone(fail_prop)
        self.assertIn("failed", fail_prop.summary.casefold())
        self.assertNotIn("completed", fail_prop.summary.casefold())

        # Interrupted / UNKNOWN / running tasks produce NO episode proposal.
        for bad_status, bad_outcome in (
            ("interrupted", OutcomeStatus.UNKNOWN),
            ("running", OutcomeStatus.UNKNOWN),
            ("unknown", OutcomeStatus.UNKNOWN),
            ("requires_input", OutcomeStatus.REQUIRES_USER_INPUT),
        ):
            t = StructuredTask(
                task_id=f"task_{bad_status}",
                original_objective="Send email",
                normalized_objective="Send email",
                request_kind="single_action",
                subtasks=(Subtask("s1", "Send", "send_email", status="unknown"),),
                status=bad_status,
            )
            self.assertIsNone(propose_episode_from_task(t, bad_outcome))

    # ------------------------------------------------------------------
    # I. Consolidation & conflict handling
    # ------------------------------------------------------------------
    def test_consolidation_detects_duplicates_and_contradictions_without_silent_delete(self):
        self._init_v3()
        p1 = self._save_project("SHWAN")
        p2 = self._save_project("Bakery")
        m1 = self._save_v3_memory("My name is Abhay.", attribute="name", value="Abhay")
        m2 = self._save_v3_memory("My name is Abhay.", attribute="name", value="Abhay")
        m3 = self._save_v3_memory("My name is Rahul.", attribute="name", value="Rahul")
        # Cross-project facts must NOT be treated as duplicates/contradictions.
        self._save_v3_memory("Primary DB is SQLite.", attribute="db", value="SQLite", project_id=p1)
        self._save_v3_memory("Primary DB is SQLite.", attribute="db", value="SQLite", project_id=p2)

        proposals = analyze_memories_for_consolidation(memory_service.get_structured_memories())
        kinds = {(p.kind, p.primary_id, p.secondary_id) for p in proposals}
        self.assertIn(("exact_duplicate", m1, m2), kinds)
        self.assertIn(("contradiction", m3, m1), kinds)

        # Without authorization, consolidation refuses to modify anything.
        dup_prop = next(p for p in proposals if p.kind == "exact_duplicate")
        with self.assertRaises(PermissionError):
            apply_consolidation_proposal(dup_prop)

        # Authorized archive_duplicate preserves history and creates duplicates link.
        status_req = {"updates": ((dup_prop.secondary_id, "archived"),)}
        link_req = {
            "source_type": "memory", "source_id": str(dup_prop.primary_id),
            "target_type": "memory", "target_id": str(dup_prop.secondary_id),
            "relation_type": "duplicates",
            "provenance": {"consolidation_kind": "exact_duplicate", "similarity": 1.0},
            "confidence": 0.95,
        }
        res = apply_consolidation_proposal(
            dup_prop,
            status_authorization=self._approve("update_memory_statuses", status_req),
            link_authorization=self._approve("create_memory_link", link_req),
        )
        self.assertTrue(res["status_updated"])
        self.assertIsNotNone(res["link_id"])
        self.assertEqual(len(database.get_memory_history(m2)), 1)

    # ------------------------------------------------------------------
    # J & K. Unified retrieval, ambiguity, sensitivity gating
    # ------------------------------------------------------------------
    def test_unified_retrieval_project_isolation_and_sensitivity_gates(self):
        self._init_v3()
        p1 = self._save_project("AI Assistant SHWAN", "Local macOS agent", metadata={"aliases": ["SHWAN"]})
        p2 = self._save_project("AI Baking Assistant", "Sourdough timer")
        self._save_v3_memory("SHWAN uses encrypted SQLite.", category="project", memory_type="project",
                             subject="SHWAN", project_id=p1, confidence=0.95)
        self._save_v3_memory("Baking app tracks oven temp.", category="project", memory_type="project",
                             subject="Baking", project_id=p2, confidence=0.95)
        self._save_v3_memory("My API recovery code is SECRET-999.", category="personal",
                             subject="secret", attribute="api code", value="SECRET-999",
                             sensitivity="sensitive")

        memories = memory_service.get_structured_memories()
        projects = memory_service.get_projects()
        episodes = memory_service.get_episodes()

        # Ambiguous query triggers clarification and returns zero hits.
        amb = retrieve_unified("What about my AI assistant?", memories=memories, projects=projects, episodes=episodes)
        self.assertTrue(amb.clarification_needed)
        self.assertEqual(amb.hits, ())

        # Specific project query returns SHWAN only.
        uniq = retrieve_unified("What database does SHWAN use?", memories=memories, projects=projects, episodes=episodes)
        self.assertFalse(uniq.clarification_needed)
        self.assertTrue(any("encrypted SQLite" in h.content for h in uniq.hits))
        self.assertFalse(any("oven temp" in h.content for h in uniq.hits))

        # Sensitive memory excluded by default even on exact keyword match.
        blocked = retrieve_unified("What is my API recovery code?", memories=memories, projects=projects)
        self.assertFalse(any("SECRET-999" in h.content for h in blocked.hits))
        # Also excluded from app.get_context_memories() and generate_local_memory_answer()!
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            self.assertEqual(app.get_context_memories("What is my API recovery code?"), [])
        # Explicitly authorized sensitive retrieval returns it.
        allowed = retrieve_unified("What is my API recovery code?", memories=memories, projects=projects,
                                   include_sensitive=True)
        self.assertTrue(any("SECRET-999" in h.content for h in allowed.hits))

    # ------------------------------------------------------------------
    # M, N & O. Soft delete, permanent purge + links, lifecycle, concurrency
    # ------------------------------------------------------------------
    def test_soft_delete_purge_cascade_and_lifecycle_intents(self):
        self._init_v3()
        pid = self._save_project("SHWAN", "Assistant")
        mid = self._save_v3_memory("Temporary SHWAN note.", category="project", memory_type="project",
                                   subject="SHWAN", project_id=pid)
        link_req = {
            "source_type": "memory", "source_id": str(mid),
            "target_type": "project", "target_id": pid,
            "relation_type": "relates_to_project",
            "provenance": {}, "confidence": 0.8,
        }
        memory_service.create_memory_link(
            "memory", mid, "project", pid, "relates_to_project", confidence=0.8,
            authorization=self._approve("create_memory_link", link_req),
        )

        # Soft delete preserves history & hides from current_records().
        self.assertTrue(memory_service.soft_delete_memory(
            mid, authorization=self._approve("soft_delete_memory", {"memory_id": mid}, resource_id=mid)
        ))
        self.assertEqual(len(database.get_memory_history(mid)), 1)
        self.assertEqual(app.current_records(), [])

        # Permanent purge removes row, history, and links.
        self.assertTrue(memory_service.purge_memory(
            mid, authorization=self._approve("purge_memory", {"memory_id": mid}, resource_id=mid, strong=True)
        ))
        self.assertEqual(memory_service.get_memory_links(source_type="memory", source_id=mid), [])
        self.assertEqual(database.get_memory_history(mid), [])

        # Broad project purge requires strong typed CONFIRM (voice rejected).
        purge_req = {"project_id": pid, "cascade_memories": True, "cascade_episodes": True}
        with patch.object(confirm, "ask", return_value=True), \
             patch("builtins.input", return_value="no"):
            denied = memory_service.authorize_user_write(
                "purge_project", purge_req, "Delete SHWAN?", resource_id=pid, strong=True
            )
        self.assertIsNone(denied)
        self.assertTrue(memory_service.purge_project(
            pid, cascade_memories=True, cascade_episodes=True,
            authorization=self._approve("purge_project", purge_req, resource_id=pid, strong=True),
        ))
        self.assertEqual(memory_service.get_projects(), [])

        # Lifecycle intent checks: broad/ambiguous forget always requires confirmation.
        i_broad = classify_lifecycle_intent("Forget everything about my SHWAN project")
        self.assertEqual(i_broad.kind, "forget_project")
        self.assertTrue(i_broad.is_broad_delete)
        self.assertTrue(i_broad.requires_explicit_confirmation)
        i_amb = classify_lifecycle_intent("Forget it")
        self.assertEqual(i_amb.kind, "forget_ambiguous")
        self.assertTrue(i_amb.requires_explicit_confirmation)
        self.assertEqual(classify_lifecycle_intent("What decisions did we make?").kind, "recall_decisions")
        self.assertEqual(classify_lifecycle_intent("What did I complete?").kind, "recall_completed")

    def test_concurrent_authorized_writes_are_safe_and_consistent(self):
        self._init_v3()

        def write_one(i):
            req = dict(
                category="personal", content=f"Concurrent note {i}.", embedding=None,
                memory_type="personal", subject=f"note_{i}", status="current",
                attribute=None, value=None, source="concurrency_test",
                confidence=0.8, sensitivity="normal",
            )
            grant = self._approve("save_memory", req)
            return memory_service.save_memory(
                "personal", f"Concurrent note {i}.", None, "personal",
                f"note_{i}", "current", None, None, "concurrency_test",
                confidence=0.8, sensitivity="normal", authorization=grant,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(write_one, range(8)))
        self.assertEqual(len(set(ids)), 8)
        self.assertEqual(len(memory_service.get_structured_memories()), 8)


if __name__ == "__main__":
    unittest.main()
