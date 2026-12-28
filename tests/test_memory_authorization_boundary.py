"""End-to-end memory authorization boundary tests against a real temp DB."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

import assistant.main as app
from assistant.voice import confirm
from memory import database, service as memory_service
from memory.v2.statements import ORIGIN_ATTRIBUTE
from security import audit, authorization


class MemoryAuthorizationBoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.audit_path = root / "security-events.jsonl"
        patchers = (
            patch.object(database, "DATABASE_PATH", root / "memory.sqlite"),
            patch.object(database, "_cipher", Fernet(Fernet.generate_key())),
            patch.object(audit, "AUDIT_PATH", self.audit_path),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        memory_service.initialize_memory_store()
        self.assertIs(app.authorize_user_write, memory_service.authorize_user_write)
        self.assertIs(app.save_memory, memory_service.save_memory)

    def _events(self):
        if not self.audit_path.exists():
            return []
        return [json.loads(line) for line in self.audit_path.read_text(encoding="utf-8").splitlines()]

    def test_relationship_write_uses_real_authority_and_database(self):
        # Rejection writes nothing.
        with patch.object(confirm, "ask", return_value=False):
            reply = app._handle_message(None, [], "My girlfriend's name is Asha.")
        self.assertIn("won't save", reply.lower())
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Approval writes one real encrypted row with correlated audit trail.
        self.audit_path.write_text("", encoding="utf-8")
        with patch.object(confirm, "ask", return_value=True):
            reply = app._handle_message(None, [], "My girlfriend's name is Asha.")
        self.assertIn("Asha", reply)
        rows = memory_service.get_structured_memories()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["attribute"], "girlfriend name")
        self.assertEqual(rows[0]["value"], "Asha")
        events = self._events()
        req = [e for e in events if e["event"] == "authorization_requested"]
        granted = [e for e in events if e["event"] == "authorization_granted"]
        self.assertEqual(len(req), 1)
        self.assertEqual(len(granted), 1)
        self.assertEqual(req[0]["request_id"], granted[0]["request_id"])
        self.assertEqual(granted[0]["source"], "relationship_capture")

    def test_origin_write_uses_real_authority_and_database(self):
        # Typed rejection writes nothing.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="no"):
            reply = app._handle_message(None, [], "I named you Shwan after my girlfriend.")
        self.assertIn("won't save", reply.lower())
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Typed approval writes one real row.
        self.audit_path.write_text("", encoding="utf-8")
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="y"):
            reply = app._handle_message(None, [], "I named you Shwan after my girlfriend.")
        self.assertIn("remember", reply.lower())
        rows = memory_service.get_structured_memories()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["attribute"], ORIGIN_ATTRIBUTE)
        self.assertEqual(rows[0]["value"], "after my girlfriend")
        events = self._events()
        req = [e for e in events if e["event"] == "authorization_requested"]
        granted = [e for e in events if e["event"] == "authorization_granted"]
        self.assertEqual(req[0]["request_id"], granted[0]["request_id"])
        self.assertEqual(granted[0]["source"], "naming_origin_capture")

    def test_voice_exception_fails_closed_and_logs_voice_source(self):
        self.audit_path.write_text("", encoding="utf-8")
        with patch.object(confirm, "ask", side_effect=RuntimeError("mic boom")):
            grant = authorization.request_user_approval(
                "save_memory", {"x": 1}, "Save?", source="typed"
            )
        self.assertIsNone(grant)
        events = self._events()
        self.assertEqual(events[0]["event"], "authorization_requested")
        self.assertEqual(events[0]["source"], "voice")
        self.assertEqual(events[1]["event"], "authorization_denied")
        self.assertEqual(events[1]["source"], "voice")
        self.assertEqual(events[0]["request_id"], events[1]["request_id"])

    def test_save_memory_rejects_missing_fake_expired_reused_and_mismatched_grants(self):
        req = dict(
            category="personal", content="My girlfriend's name is Asha.",
            embedding=None, memory_type="personal", subject="girlfriend",
            status="current", attribute="girlfriend name", value="Asha",
            source="user_chat",
        )

        # Missing grant.
        with self.assertRaises(PermissionError):
            memory_service.save_memory(**req, authorization=None)
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Arbitrary object (must raise PermissionError, not AttributeError).
        with self.assertRaises(PermissionError):
            memory_service.save_memory(**req, authorization=object())
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Expired grant.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            expired_grant = memory_service.authorize_user_write("save_memory", req, "Save?")
        with patch("security.authorization.time.monotonic", return_value=expired_grant.expires_at + 1):
            with self.assertRaises(PermissionError):
                memory_service.save_memory(**req, authorization=expired_grant)
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Wrong operation grant.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            wrong_op_grant = memory_service.authorize_user_write(
                "update_memory_statuses", req, "Update?"
            )
        with self.assertRaises(PermissionError):
            memory_service.save_memory(**req, authorization=wrong_op_grant)
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Modified payload grant.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            payload_grant = memory_service.authorize_user_write("save_memory", req, "Save?")
        tampered = {**req, "value": "Someone Else"}
        with self.assertRaises(PermissionError):
            memory_service.save_memory(**tampered, authorization=payload_grant)
        self.assertEqual(memory_service.get_structured_memories(), [])

        # Valid grant works once; reuse is rejected.
        with patch.object(confirm, "ask", None), patch("builtins.input", return_value="yes"):
            valid_grant = memory_service.authorize_user_write("save_memory", req, "Save?")
        memory_id = memory_service.save_memory(**req, authorization=valid_grant)
        self.assertGreater(memory_id, 0)
        self.assertEqual(len(memory_service.get_structured_memories()), 1)
        with self.assertRaises(PermissionError):
            memory_service.save_memory(**req, authorization=valid_grant)
        self.assertEqual(len(memory_service.get_structured_memories()), 1)


if __name__ == "__main__":
    unittest.main()
