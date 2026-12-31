import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from assistant.core import SHWANCore
from assistant.main import _handle_message
from assistant.voice import confirm, handsfree, tts
from security import audit
from tools import mac
from tools.action_engine import ExecutionStatus
from tools.policy import AutonomyMode, AutonomyPolicy

NO_TYPING = AssertionError("asked by typing")
NO_VOICE = AssertionError("asked by voice")


class VoiceAppApprovalTests(unittest.TestCase):
    @staticmethod
    def controlled_core():
        return SHWANCore(ollama_client=object(),
                         policy=AutonomyPolicy(AutonomyMode.CONTROLLED))

    def say(self, text, answer):
        questions = []

        def ask(question):
            questions.append(question)
            return answer

        with patch.object(confirm, "ask", ask), patch.object(mac, "_run") as run, \
             patch("builtins.input", side_effect=NO_TYPING):
            _handle_message(self.controlled_core(), [], text)
        return questions, run.call_count

    def test_spoken_yes_opens_textedit(self):
        self.assertEqual(self.say("open notepad", True), (["Should I open TextEdit?"], 1))

    def test_spoken_no_opens_nothing(self):
        self.assertEqual(self.say("open notepad", False)[1], 0)

    def test_planned_app_uses_voice(self):
        core = self.controlled_core()
        with patch.object(confirm, "ask", return_value=True), \
             patch("builtins.input", side_effect=NO_TYPING):
            grant = core.action_engine.request_approval("open_app", {"name": "Safari"})
        self.assertIsNotNone(grant)

    def test_sensitive_note_requires_typed_confirmation(self):
        questions = []
        with patch.object(confirm, "ask", side_effect=lambda question: questions.append(question)), \
             patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
             patch.object(tts, "Speaker", side_effect=NO_VOICE), \
             patch.object(mac, "_run") as run, \
             patch("builtins.input", return_value="CONFIRM") as typed:
            _handle_message(self.controlled_core(), [], "open notepad and write hello")
        self.assertEqual(questions, [])
        typed.assert_called_once()
        self.assertEqual(run.call_count, 1)

    def test_high_risk_actions_require_typed_confirm_and_never_use_voice(self):
        cases = (
            ("write_textedit_document", {"text": "hello"}),
            ("create_apple_note", {"title": "Title", "body": "Body"}),
            ("set_reminder", {"title": "x"}),
            ("search_files", {"query": "notes"}),
        )
        for tool_name, arguments in cases:
            with self.subTest(tool=tool_name, case="accepted"), tempfile.TemporaryDirectory() as folder:
                core = self.controlled_core()
                handler = MagicMock(return_value={"ok": True})
                tool = core.registry.get(tool_name)
                with patch.object(audit, "AUDIT_PATH", Path(folder) / "events.jsonl"), \
                     patch.dict(
                         core.registry._tools,
                         {tool_name: type(tool)(
                             name=tool.name,
                             description=tool.description,
                             parameters=tool.parameters,
                             handler=handler,
                             permission_level=tool.permission_level,
                             risk=tool.risk,
                         )},
                     ), \
                     patch.object(confirm, "ask", side_effect=NO_VOICE), \
                     patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                     patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                     patch("builtins.input", return_value="CONFIRM") as typed:
                    grant = core.action_engine.request_approval(tool_name, arguments)
                    self.assertIsNotNone(grant)
                    typed.assert_called_once()
                    result = core.action_engine.execute(tool_name, arguments, approval_grant=grant)
                    self.assertTrue(result.success)
                    self.assertEqual(result.status, ExecutionStatus.SUCCESS)
                    handler.assert_called_once_with(**arguments)

            for bad_input in ("yes", "confirm", ""):
                with self.subTest(tool=tool_name, bad_input=bad_input), tempfile.TemporaryDirectory() as folder:
                    core = self.controlled_core()
                    handler = MagicMock(return_value={"ok": True})
                    tool = core.registry.get(tool_name)
                    with patch.object(audit, "AUDIT_PATH", Path(folder) / "events.jsonl"), \
                         patch.dict(
                             core.registry._tools,
                             {tool_name: type(tool)(
                                 name=tool.name,
                                 description=tool.description,
                                 parameters=tool.parameters,
                                 handler=handler,
                                 permission_level=tool.permission_level,
                                 risk=tool.risk,
                             )},
                         ), \
                         patch.object(confirm, "ask", side_effect=NO_VOICE), \
                         patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                         patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                         patch("builtins.input", return_value=bad_input) as typed:
                        grant = core.action_engine.request_approval(tool_name, arguments)
                        self.assertIsNone(grant)
                        typed.assert_called_once()
                        result = core.action_engine.execute(tool_name, arguments, approval_grant=grant)
                        self.assertFalse(result.success)
                        self.assertEqual(result.status, ExecutionStatus.NOT_AUTHORIZED)
                        handler.assert_not_called()

    def test_other_actions_stay_typed(self):
        core = self.controlled_core()
        with patch.object(confirm, "ask", side_effect=NO_VOICE), \
             patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
             patch.object(tts, "Speaker", side_effect=NO_VOICE), \
             patch("builtins.input", return_value="no") as typed:
            self.assertIsNone(core.action_engine.request_approval("set_reminder", {"title": "x"}))
            typed.assert_called_once()

    def test_approval_lifecycle_and_audit_correlation(self):
        with tempfile.TemporaryDirectory() as folder:
            audit_path = Path(folder) / "security-events.jsonl"
            core = self.controlled_core()

            # 1. Denied confirmation records the exact request_id.
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.object(confirm, "ask", side_effect=NO_VOICE), \
                 patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                 patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                 patch("builtins.input", return_value="no"):
                grant = core.action_engine.request_approval("set_reminder", {"title": "x"})
            self.assertIsNone(grant)
            events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
            requested = [e for e in events if e["event"] == "approval_requested"]
            denied = [e for e in events if e["event"] == "approval_denied"]
            self.assertEqual(len(requested), 1)
            self.assertEqual(len(denied), 1)
            self.assertEqual(requested[0]["source"], "typed")
            self.assertEqual(denied[0]["source"], "typed")
            self.assertEqual(denied[0]["reason_code"], "strong_confirmation_failed")
            self.assertIsNotNone(requested[0]["request_id"])
            self.assertEqual(denied[0]["request_id"], requested[0]["request_id"])

            # 2. Cancelled approval (EOFError) cannot execute and logs request_id.
            audit_path.write_text("", encoding="utf-8")
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.object(confirm, "ask", side_effect=NO_VOICE), \
                 patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                 patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                 patch("builtins.input", side_effect=EOFError):
                cancelled = core.action_engine.request_approval("set_reminder", {"title": "x"})
            self.assertIsNone(cancelled)
            events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
            requested = [e for e in events if e["event"] == "approval_requested"]
            denied = [e for e in events if e["event"] == "approval_denied"]
            self.assertEqual(denied[0]["reason_code"], "approval_interrupted")
            self.assertEqual(denied[0]["request_id"], requested[0]["request_id"])

            # 3. Single-use grant: consumed once; reuse rejected.
            handler = MagicMock(return_value={"ok": True})
            tool = core.registry.get("write_textedit_document")
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.dict(
                     core.registry._tools,
                     {"write_textedit_document": type(tool)(
                         name=tool.name,
                         description=tool.description,
                         parameters=tool.parameters,
                         handler=handler,
                         permission_level=tool.permission_level,
                         risk=tool.risk,
                     )},
                 ), \
                 patch.object(confirm, "ask", side_effect=NO_VOICE), \
                 patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                 patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                 patch("builtins.input", return_value="CONFIRM"):
                grant = core.action_engine.request_approval("write_textedit_document", {"text": "hello"})
                first = core.action_engine.execute("write_textedit_document", {"text": "hello"}, approval_grant=grant)
                second = core.action_engine.execute("write_textedit_document", {"text": "hello"}, approval_grant=grant)
            self.assertTrue(first.success)
            self.assertFalse(second.success)
            self.assertEqual(second.status, ExecutionStatus.INVALID_GRANT)
            handler.assert_called_once()

            # 4. Expired grant cannot execute.
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.object(confirm, "ask", side_effect=NO_VOICE), \
                 patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                 patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                 patch("builtins.input", return_value="CONFIRM"):
                expiring = core.action_engine.request_approval("write_textedit_document", {"text": "hello"})
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch("tools.approval.time.monotonic", return_value=expiring.expires_at + 1):
                expired = core.action_engine.execute(
                    "write_textedit_document", {"text": "hello"}, approval_grant=expiring
                )
            self.assertFalse(expired.success)
            self.assertEqual(expired.status, ExecutionStatus.INVALID_GRANT)

            # 5. Grant for one action cannot authorize another action.
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.object(confirm, "ask", side_effect=NO_VOICE), \
                 patch.object(handsfree, "record_utterance", side_effect=NO_VOICE), \
                 patch.object(tts, "Speaker", side_effect=NO_VOICE), \
                 patch("builtins.input", return_value="CONFIRM"):
                note_grant = core.action_engine.request_approval("write_textedit_document", {"text": "hello"})
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.object(mac, "_run") as run:
                cross = core.action_engine.execute(
                    "create_apple_note", {"title": "T", "body": "B"}, approval_grant=note_grant
                )
            self.assertFalse(cross.success)
            self.assertEqual(cross.status, ExecutionStatus.INVALID_GRANT)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
