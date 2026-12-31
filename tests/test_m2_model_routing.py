"""Milestone 2 — Group G: Model routing efficiency tests.

Verifies that obvious deterministic commands and acknowledgements do not
trigger unnecessary embedding or generation calls.
"""
import unittest
from unittest.mock import MagicMock, patch, call

import assistant.main as app
from assistant.core import SHWANCore
from assistant.voice import confirm as voice_confirm
from tools import mac
from tools.policy import AutonomyPolicy, AutonomyMode


def _core(mode=AutonomyMode.MAXIMUM):
    client = MagicMock()
    client.chat_text.return_value = "You're welcome!"
    client.chat_json.return_value = '{"type":"response","response":"You\'re welcome!"}'
    return SHWANCore(ollama_client=client, policy=AutonomyPolicy(mode))


class DeterministicCommandRoutingTests(unittest.TestCase):
    def test_open_safari_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(mac, "_run"):
            app._handle_message(core, [], "Open Safari.")
        embed.assert_not_called()

    def test_open_safari_does_not_call_chat_json(self):
        """App-launch must not trigger the LLM planner."""
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(mac, "_run"):
            app._handle_message(core, [], "Open Safari.")
        core.ollama_client.chat_json.assert_not_called()

    def test_launch_notes_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(mac, "_run"):
            app._handle_message(core, [], "Launch Notes.")
        embed.assert_not_called()

    def test_open_photo_booth_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]), \
             patch.object(mac, "_run"):
            app._handle_message(core, [], "Open Photo Booth.")
        embed.assert_not_called()


class AcknowledgementRoutingTests(unittest.TestCase):
    def test_thanks_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]):
            app._handle_message(core, [], "Thank you.")
        embed.assert_not_called()

    def test_okay_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]):
            app._handle_message(core, [], "Okay.")
        embed.assert_not_called()

    def test_bye_does_not_call_embedding(self):
        core = _core()
        with patch.object(app, "generate_embedding") as embed, \
             patch.object(app, "current_records", return_value=[]):
            app._handle_message(core, [], "Bye!")
        embed.assert_not_called()


class ModelRouterCategoryTests(unittest.TestCase):
    def test_open_command_categorised_as_task(self):
        from assistant.model_router import _category
        self.assertEqual(_category("open safari"), "task")
        self.assertEqual(_category("launch notes please"), "task")
        self.assertEqual(_category("write a note"), "task")

    def test_conversation_category(self):
        from assistant.model_router import _category
        # "what is python" has no task verb — conversation
        self.assertEqual(_category("what is the weather?"), "conversation")
        # "tell me" has no open/create/write verb — conversation
        self.assertEqual(_category("who made you?"), "conversation")


if __name__ == "__main__":
    unittest.main()
