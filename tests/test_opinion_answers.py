import json
import unittest
from unittest.mock import Mock

from assistant.intelligence.planner import TaskPlanner
from assistant import main as app


class OpinionTests(unittest.TestCase):
    def test_retries_question_as_answer(self):
        client = Mock()
        client.chat_json.side_effect = [
            json.dumps({"type": "question", "question": "Is a plan important to you?"}),
            json.dumps({"type": "response", "response": "A long-term goal benefits from a practical plan."}),
        ]
        selector = Mock()
        selector.catalogue.return_value = []
        plan = TaskPlanner(client, selector).plan([
            {"role": "assistant", "content": "What does being a millionaire mean to you?"},
            {"role": "user", "content": "A long-term goal. What do you think?"},
        ])
        self.assertEqual(plan.kind, "response")
        self.assertIn("practical plan", plan.response)
        self.assertEqual(client.chat_json.call_count, 2)

    def test_repeated_question_does_not_loop(self):
        client = Mock()
        client.chat_json.return_value = json.dumps({"type": "question", "question": "Why?"})
        selector = Mock()
        selector.catalogue.return_value = []
        plan = TaskPlanner(client, selector).plan([{"role": "user", "content": "What do you think?"}])
        self.assertEqual(plan.kind, "response")
        self.assertEqual(client.chat_json.call_count, 2)

    def test_opinion_supersedes_pending_clarification(self):
        core = Mock()
        core.ollama_client.chat_text.return_value = "I think a long-term plan makes sense."
        messages = [{"role": "assistant", "content": "What do you mean?", "pending_request": "Discuss goals"}]
        self.assertIn("long-term plan", app._handle_message(core, messages, "What do you think?"))
        self.assertNotIn("pending_request", messages[-1])


if __name__ == "__main__":
    unittest.main()
