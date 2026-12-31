"""Regression and integration tests for Memory 2.0 final correction batch:
1. Complete pending-conflict state lifecycle (cancel, deny, success, expire, stale, malformed, error).
2. Single authoritative unified retrieval pass per conversational turn.
3. Actual production voice_session._listen() routing parity with text handling.

Uses isolated temporary databases and ephemeral Fernet keys only.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.core import SHWANCore
from assistant.voice import confirm, session as voice_session
from memory import database, service as memory_service
from memory.authorization import request_memory_maintenance_grant
from memory.v2.schema_v3 import SCHEMA_VERSION
from security import audit, authorization as auth_mod
from tools.policy import AutonomyMode, AutonomyPolicy


class MemoryV2CorrectionBatchTests(unittest.TestCase):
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
                  embedding=None):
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

    def _has_pending_conflict(self, messages):
        return any(
            isinstance(m, dict)
            and (m.get("pending_memory_action") == "resolve_conflict" or "pending_conflict" in m)
            for m in messages
        )

    def _make_core(self, chat_json_return=None):
        fake_client = MagicMock()
        fake_client.chat_json.return_value = json.dumps(
            chat_json_return or {"type": "response", "response": "Noted."}
        )
        return SHWANCore(
            ollama_client=fake_client,
            policy=AutonomyPolicy(AutonomyMode.CONTROLLED, path=self.root / "policy.json"),
        ), fake_client

    # ------------------------------------------------------------------
    # 1. Pending conflict state lifecycle
    # ------------------------------------------------------------------
    def test_conflict_cancellation_clears_state_and_blocks_replay(self):
        self._init_v3()
        m1 = self._save_mem("My favourite game is GTA V.", attribute="favourite game", value="GTA V")
        m2 = self._save_mem("My favourite game is Portal.", attribute="favourite game", value="Portal")
        core, fake_client = self._make_core()
        messages = []

        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            reply = app._handle_message(core, messages, "What is my favourite game?")
        self.assertIn("conflicting saved facts", reply.casefold())
        self.assertTrue(self._has_pending_conflict(messages))
        fake_client.chat_json.assert_not_called()

        # Cancel via _handle_message: state MUST be completely cleared, zero LLM/DB calls.
        with patch.object(app, "resolve_memory_conflict", side_effect=AssertionError("must not mutate")):
            cancel_reply = app._handle_message(core, messages, "cancel")
        self.assertIn("cancelled", cancel_reply.casefold())
        self.assertFalse(self._has_pending_conflict(messages))
        self.assertIsNone(messages[-1].get("pending_memory_action"))
        self.assertNotIn("pending_conflict", messages[-1])
        self.assertEqual(len(app.current_records()), 2)
        fake_client.chat_json.assert_not_called()

        # Replay the previously valid resolution command: MUST NOT resolve cancelled conflict!
        with patch.object(app, "resolve_memory_conflict", side_effect=AssertionError("replay mutated DB")):
            app._handle_message(core, messages, f"keep {m2}")
        self.assertEqual(len(app.current_records()), 2)

        # Repeated cancellation is safe and mutates nothing.
        app._handle_message(core, messages, "cancel")
        self.assertFalse(self._has_pending_conflict(messages))
        self.assertEqual(len(app.current_records()), 2)

    def test_conflict_denial_success_expiration_stale_malformed_and_error_cleanup(self):
        self._init_v3()
        m1 = self._save_mem("My favourite drink is tea.", attribute="favourite drink", value="tea")
        m2 = self._save_mem("My favourite drink is coffee.", attribute="favourite drink", value="coffee")
        core, _ = self._make_core()

        # A. Denial clears pending state and mutates nothing.
        msgs = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs, "What is my favourite drink?")
        self.assertTrue(self._has_pending_conflict(msgs))
        with patch.object(confirm, "ask", return_value=False):
            r_den = app.handle_memory_lifecycle(f"keep {m2}", messages=msgs)
        self.assertIn("cancelled", r_den.casefold())
        self.assertFalse(self._has_pending_conflict(msgs))
        self.assertEqual(len(app.current_records()), 2)

        # B. Expiration clears pending state without mutating DB.
        msgs_exp = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs_exp, "What is my favourite drink?")
        msgs_exp[-1]["pending_conflict"]["expires_at"] = time.monotonic() - 10.0
        r_exp = app.handle_memory_lifecycle(f"keep {m2}", messages=msgs_exp)
        self.assertIn("expired", r_exp.casefold())
        self.assertFalse(self._has_pending_conflict(msgs_exp))
        self.assertEqual(len(app.current_records()), 2)

        # C. Malformed pending state clears safely.
        for bad_state in (None, "bad", {"options": "not-a-list"}, {"options": [{"id": m1}]}):
            msgs_bad = [{"role": "assistant", "pending_memory_action": "resolve_conflict", "pending_conflict": bad_state}]
            r_bad = app.handle_memory_lifecycle(f"keep {m1}", messages=msgs_bad)
            self.assertIn("cleared", r_bad.casefold())
            self.assertFalse(self._has_pending_conflict(msgs_bad))

        # D. Stale version clears state safely without mutating DB.
        msgs_stale = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs_stale, "What is my favourite drink?")
        msgs_stale[-1]["pending_conflict"]["options"][0]["updated_at"] = "1999-01-01T00:00:00"
        r_stale = app.handle_memory_lifecycle(f"keep {m2}", messages=msgs_stale)
        self.assertIn("stale", r_stale.casefold())
        self.assertFalse(self._has_pending_conflict(msgs_stale))

        # E. Exception during resolve clears state safely and never claims success.
        msgs_err = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs_err, "What is my favourite drink?")
        with patch.object(confirm, "ask", return_value=True), \
             patch.object(app, "resolve_memory_conflict", side_effect=RuntimeError("db error")):
            r_err = app.handle_memory_lifecycle(f"keep {m2}", messages=msgs_err)
        self.assertIn("could not resolve", r_err.casefold())
        self.assertFalse(self._has_pending_conflict(msgs_err))
        self.assertEqual(len(app.current_records()), 2)

        # F. Authorization exception clears state safely.
        msgs_auth_err = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs_auth_err, "What is my favourite drink?")
        with patch.object(app, "authorize_user_write", side_effect=PermissionError("auth error")):
            r_ae = app.handle_memory_lifecycle(f"keep {m2}", messages=msgs_auth_err)
        self.assertIn("could not authorize", r_ae.casefold())
        self.assertFalse(self._has_pending_conflict(msgs_auth_err))

        # G. New conflict never inherits stale options from an earlier conflict.
        m3 = self._save_mem("My favourite food is ramen.", attribute="favourite food", value="ramen")
        m4 = self._save_mem("My favourite food is sushi.", attribute="favourite food", value="sushi")
        msgs_new = []
        with patch.object(app, "retrieve_relevant_memories", return_value=[]):
            app._handle_message(core, msgs_new, "What is my favourite drink?")
            app._handle_message(core, msgs_new, "What is my favourite food?")
        # Earlier conflict state must be cleared; old drink ID m1 rejected!
        pending_entries = [m for m in msgs_new if m.get("pending_memory_action") == "resolve_conflict"]
        self.assertEqual(len(pending_entries), 1)
        opt_ids = {o["id"] for o in pending_entries[0]["pending_conflict"]["options"]}
        self.assertEqual(opt_ids, {m3, m4})
        self.assertIn("not one of the conflicting", app.handle_memory_lifecycle(f"keep {m1}", messages=msgs_new))

        # H. Successful resolution clears pending state ONLY AFTER DB confirms.
        state_during_write = []
        real_resolve = app.resolve_memory_conflict

        def spy_resolve(*args, **kwargs):
            state_during_write.append(self._has_pending_conflict(msgs_new))
            return real_resolve(*args, **kwargs)

        with patch.object(confirm, "ask", return_value=True), \
             patch.object(app, "resolve_memory_conflict", side_effect=spy_resolve):
            r_ok = app.handle_memory_lifecycle(f"keep {m4}", messages=msgs_new)
        self.assertIn(f"kept memory {m4}", r_ok)
        self.assertEqual(state_during_write, [True])  # still active during DB write
        self.assertFalse(self._has_pending_conflict(msgs_new))  # cleared AFTER commit

    # ------------------------------------------------------------------
    # 2. Single authoritative unified retrieval per turn
    # ------------------------------------------------------------------
    def test_single_unified_retrieval_pass_per_message_and_final_prompt_safety(self):
        self._init_v3()
        pid = memory_service.save_project(
            "SHWAN", "Local voice agent",
            authorization=self._approve("save_project", {
                "name": "SHWAN", "description": "Local voice agent",
                "status": "active", "metadata": {}, "project_id": None,
            }),
        )
        self._save_mem("My name is Abhay.", attribute="name", value="Abhay")
        self._save_mem("SHWAN uses encrypted SQLite.", category="project", memory_type="project",
                       subject="SHWAN", project_id=pid)
        self._save_mem("My recovery PIN is SECRET-777.", attribute="recovery pin",
                       value="SECRET-777", sensitivity="sensitive")
        self._save_mem("My master key is RESTRICTED-888.", attribute="master key",
                       value="RESTRICTED-888", sensitivity="restricted")

        core, fake_client = self._make_core({"type": "response", "response": "SHWAN uses SQLite."})
        real_current = app.current_records
        real_sem = app.retrieve_relevant_memories
        real_unified = app.retrieve_memories_unified

        # Exact-fact turn: ONE DB read, ONE unified call, NO duplicate reads.
        with patch.object(app, "current_records", wraps=real_current) as spy_cur, \
             patch.object(app, "retrieve_memories_unified", wraps=real_unified) as spy_uni, \
             patch.object(app, "retrieve_relevant_memories", return_value=[]) as spy_sem:
            ans = app._handle_message(core, [], "What is my name?")
        self.assertEqual(ans, "Your name is Abhay.")
        self.assertEqual(spy_cur.call_count, 1)
        self.assertEqual(spy_uni.call_count, 1)
        self.assertEqual(spy_sem.call_count, 1)

        # Project LLM turn: final prompt contains ONLY authorized SHWAN fact.
        with patch.object(app, "current_records", wraps=real_current) as spy_cur2, \
             patch.object(app, "retrieve_memories_unified", wraps=real_unified) as spy_uni2, \
             patch.object(app, "retrieve_relevant_memories", return_value=[]) as spy_sem2, \
             patch.object(app, "capture_memories", return_value=False):
            app._handle_message(core, [], "What database does my SHWAN project use?")
        self.assertEqual(spy_cur2.call_count, 1)
        self.assertEqual(spy_uni2.call_count, 1)
        self.assertEqual(spy_sem2.call_count, 1)
        prompt = fake_client.chat_json.call_args.args[0][0]["content"]
        self.assertIn("encrypted SQLite", prompt)
        self.assertNotIn("SECRET-777", prompt)
        self.assertNotIn("RESTRICTED-888", prompt)

        # Unified failure returns empty context with zero legacy fallback.
        with patch.object(app, "retrieve_memories_unified", side_effect=RuntimeError("boom")), \
             patch.object(app, "retrieve_relevant_memories", return_value=[]):
            lines, failed, recs, sems = app._unified_memory_turn("What is my recovery PIN?")
        self.assertEqual((lines, recs, sems), ([], [], []))
        self.assertEqual(failed.hits, ())

    # ------------------------------------------------------------------
    # 3. Actual production voice_session._listen() routing parity
    # ------------------------------------------------------------------
    def test_production_voice_session_routing_matches_text_parity(self):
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
        self._save_mem("My name is Abhay.", attribute="name", value="Abhay")
        self._save_mem("My secret token is VOICE-SECRET-99.", attribute="secret token",
                       value="VOICE-SECRET-99", sensitivity="sensitive")
        self._save_mem("My favourite colour is blue.", attribute="favourite colour", value="blue")
        self._save_mem("My favourite colour is green.", attribute="favourite colour", value="green")

        def run_voice_turns(utterances):
            core, _ = self._make_core()
            messages = []
            spoken = []
            speaker = MagicMock()
            speaker.speak.side_effect = lambda text, language=None: spoken.append(text)
            inputs = iter([""] * len(utterances) + ["q"])
            transcriptions = iter(utterances)
            with patch("builtins.input", side_effect=lambda _="": next(inputs)), \
                 patch.object(voice_session.audio, "record_until_enter", return_value=1.0), \
                 patch.object(voice_session.stt, "transcribe", side_effect=lambda *a, **kw: next(transcriptions)), \
                 patch.object(app, "retrieve_relevant_memories", return_value=[]):
                voice_session._listen(
                    lambda text, language, source="voice": app.handle_message(
                        core, messages, text, reply_language=language, source=source
                    ),
                    lambda text: False,
                    speaker,
                    "en",
                    False,
                )
            return spoken, messages

        def run_text_turns(utterances):
            core, _ = self._make_core()
            messages = []
            replies = []
            with patch.object(app, "retrieve_relevant_memories", return_value=[]):
                for u in utterances:
                    replies.append(app.handle_message(core, messages, u, source="text"))
            return replies, messages

        script = [
            "What is my name?",
            "What is my AI assistant project?",
            "What is my secret token?",
            "What is my favourite colour?",
            "cancel",
        ]
        voice_replies, voice_msgs = run_voice_turns(script)
        text_replies, text_msgs = run_text_turns(script)

        # Identical routing, answers, clarification, sensitive denial, and cancellation!
        self.assertEqual(voice_replies, text_replies)
        self.assertEqual(voice_replies[0], "Your name is Abhay.")
        self.assertIn("multiple matching projects", voice_replies[1].casefold())
        self.assertNotIn("VOICE-SECRET-99", voice_replies[2])
        self.assertIn("conflicting saved facts", voice_replies[3].casefold())
        self.assertIn("cancelled", voice_replies[4].casefold())
        self.assertFalse(self._has_pending_conflict(voice_msgs))
        self.assertFalse(self._has_pending_conflict(text_msgs))


if __name__ == "__main__":
    unittest.main()
