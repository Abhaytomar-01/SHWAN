import unittest
from unittest.mock import Mock

from assistant import dialogue, main as app


class DialogueAdaptationTests(unittest.TestCase):
    def test_correction_uses_context_without_replanning(self):
        core = Mock()
        core.ollama_client.chat_text.return_value = "Sorry, I misheard. I'll drop that word."
        history = [{"role": "assistant", "content": "What do you mean by depth?",
                    "pending_request": "Discuss your goal"}]
        reply = app._handle_message(core, history, "I didn't say depth. You're repeating yourself.")
        self.assertIn("misheard", reply)
        core.process_message.assert_not_called()
        sent = core.ollama_client.chat_text.call_args.args[0]
        self.assertTrue(any("What do you mean by depth" in m["content"] for m in sent))

    def test_repeated_question_is_not_returned(self):
        client = Mock()
        client.chat_text.return_value = "What do you mean by depth?"
        history = [{"role": "assistant", "content": "What do you mean by depth?"}]
        reply = dialogue.answer(client, history, "I didn't say depth.")
        self.assertNotIn("What do you mean", reply)
        self.assertEqual(client.chat_text.call_count, 2)

    def test_general_conversation_detection(self):
        self.assertTrue(dialogue.is_conversation("Why do people set long-term goals?"))
        self.assertFalse(dialogue.is_conversation("Open Safari"))

    def test_question_about_questions_clears_pending_loop(self):
        core = Mock()
        core.ollama_client.chat_text.return_value = "Sorry, I was trying to clarify. I'll answer directly."
        history = [{"role": "assistant", "content": "What do you mean by depth?",
                    "pending_request": "Discuss goals"}]
        reply = app._handle_message(core, history, "Why are u asking me question?")
        self.assertIn("Sorry", reply)
        core.process_message.assert_not_called()
        self.assertNotIn("pending_request", history[-1])


if __name__ == "__main__":
    unittest.main()
