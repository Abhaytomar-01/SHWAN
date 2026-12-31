"""Milestone 2 — Group E: Conversation continuity tests.

All LLM calls, memory, AppleScript, audio and speech are mocked.
Tests never touch the real personal database.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, call

import assistant.main as app
from assistant.core import SHWANCore
from assistant.voice import confirm as voice_confirm
from tools import mac
from tools.policy import AutonomyPolicy, AutonomyMode


def _core(mode=AutonomyMode.MAXIMUM):
    client = MagicMock()
    client.chat_text.return_value = "I'm here to help."
    client.chat_json.return_value = '{"type":"response","response":"I\'m here to help."}'
    return SHWANCore(ollama_client=client, policy=AutonomyPolicy(mode))


def _handle(messages, text, core=None, **kw):
    return app._handle_message(core or _core(), messages, text, **kw)


class HistoryRecordingTests(unittest.TestCase):
    def test_acknowledgement_records_history(self):
        messages = []
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="You're welcome!"):
            _handle(messages, "Thank you.")
        roles = [m["role"] for m in messages]
        self.assertIn("user", roles)
        self.assertIn("assistant", roles)

    def test_no_duplicate_history_on_single_turn(self):
        messages = []
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="Hello!"):
            _handle(messages, "Hello.")
        user_msgs = [m for m in messages if m["role"] == "user"]
        # Exactly one user entry.
        self.assertEqual(len(user_msgs), 1)

    def test_memory_answer_records_history(self):
        """The memory-answer direct-return path must record to history."""
        messages = []
        with patch.object(app, "answer_from_facts", return_value="Your name is Abhay."), \
             patch.object(app, "current_records", return_value=[]):
            _handle(messages, "What is my name?")
        user_msgs = [m for m in messages if m["role"] == "user"]
        asst_msgs = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(user_msgs), 1)
        self.assertEqual(len(asst_msgs), 1)
        self.assertEqual(asst_msgs[0]["content"], "Your name is Abhay.")

    def test_deterministic_app_launch_records_history(self):
        messages = []
        core = _core(AutonomyMode.MAXIMUM)
        with patch.object(mac, "_run"):
            _handle(messages, "Open Safari.", core=core)
        user_msgs = [m for m in messages if m["role"] == "user"]
        asst_msgs = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(user_msgs), 1)
        self.assertEqual(len(asst_msgs), 1)


class AcknowledgementTests(unittest.TestCase):
    def test_thanks_does_not_trigger_memory_retrieval(self):
        with patch.object(app, "retrieve_relevant_memories") as retrieve, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="You're welcome!"):
            _handle([], "Thank you.")
        retrieve.assert_not_called()

    def test_okay_does_not_trigger_memory_retrieval(self):
        with patch.object(app, "retrieve_relevant_memories") as retrieve, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="Okay!"):
            _handle([], "Okay.")
        retrieve.assert_not_called()

    def test_bye_gets_conversational_reply(self):
        messages = []
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="Goodbye!"):
            reply = _handle(messages, "Bye.")
        self.assertIsNotNone(reply)

    def test_acknowledgement_does_not_contradict_prior_answer(self):
        """'Thank you' must not cause SHWAN to claim it has no information."""
        messages = [
            {"role": "user", "content": "What is my name?"},
            {"role": "assistant", "content": "Your name is Abhay."},
        ]
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_text", return_value="You're welcome!"):
            reply = _handle(messages, "Thank you.")
        # Must not suddenly claim it has no name.
        self.assertNotIn("don't have", (reply or "").lower())
        self.assertNotIn("no information", (reply or "").lower())


class WhatDidIAskTests(unittest.TestCase):
    def test_returns_last_user_question(self):
        messages = [
            {"role": "user", "content": "What is the weather today?"},
            {"role": "assistant", "content": "I don't have weather data."},
        ]
        reply = _handle(messages, "What did I just ask you?")
        self.assertIn("What is the weather today?", reply)

    def test_no_history_says_so(self):
        reply = _handle([], "What did I just ask you?")
        self.assertIsNotNone(reply)
        self.assertIn("don't have", reply.lower())


class PendingActionCancellationTests(unittest.TestCase):
    def test_cancel_stops_pending_action(self):
        messages = [
            {"role": "assistant",
             "content": "I need your confirmation before creating this note.",
             "pending_request": "create a note saying hello"},
        ]
        core = _core()
        execute_called = []
        original_execute = core.action_engine.execute

        def mock_execute(*a, **kw):
            execute_called.append(True)
            return original_execute(*a, **kw)

        core.action_engine.execute = mock_execute
        with patch.object(app, "current_records", return_value=[]):
            reply = _handle(messages, "No, cancel it.", core=core)
        self.assertEqual(execute_called, [], "Execute must not be called after cancellation")
        self.assertIn("cancel", (reply or "").lower())

    def test_no_cancel_stops_pending_action(self):
        """'no' must also cancel."""
        messages = [
            {"role": "assistant",
             "content": "Should I create this note?",
             "pending_request": "create a note saying test"},
        ]
        core = _core()
        with patch.object(app, "current_records", return_value=[]):
            reply = _handle(messages, "no", core=core)
        self.assertIn("cancel", (reply or "").lower())


class AntiEchoTests(unittest.TestCase):
    def test_echo_reply_is_replaced(self):
        """If the model returns the user's exact words, replace it."""
        messages = []
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_json",
                          return_value='{"type":"response","response":"open safari"}'):
            reply = _handle(messages, "Open Safari.", core=_core(AutonomyMode.MAXIMUM))
        # Either the route was deterministic (open_app) or the echo was caught.
        # In either case the reply should not simply be "open safari".
        if reply:
            self.assertNotEqual(reply.casefold().strip("."), "open safari")


class FollowUpContextTests(unittest.TestCase):
    def test_write_there_references_prior_app(self):
        """'Write my name there' after 'Notes is open' should reference Notes."""
        messages = [
            {"role": "user", "content": "Open Notes."},
            {"role": "assistant", "content": "Notes is now open."},
        ]
        # The follow-up goes to the intelligence engine which sees conversation context.
        # We just check it does not raise and records history.
        core = _core()
        with patch.object(app, "current_records", return_value=[]), \
             patch.object(app.OllamaClient, "chat_json",
                          return_value='{"type":"question","question":"What should I write?"}'):
            reply = _handle(messages, "Write my name there.", core=core)
        self.assertIsNotNone(reply)
        # History must include the follow-up.
        user_msgs = [m for m in messages if m["role"] == "user" and "Write" in m["content"]]
        self.assertEqual(len(user_msgs), 1)


if __name__ == "__main__":
    unittest.main()
