import json
import unittest
from array import array
from unittest.mock import Mock

from assistant.voice.handsfree import BLOCK, record_utterance
from assistant.intelligence.planner import TaskPlanner


class TurnBehaviorTests(unittest.TestCase):
    def test_mid_sentence_pause_is_kept(self):
        def block(value):
            return array("h", [value] * BLOCK).tobytes()
        blocks = ([block(1000)] * 10 + [block(0)] * 60 +
                  [block(2000)] * 10 + [block(0)] * 110)
        class Stream:
            def __init__(self, **kwargs):
                self.blocks = iter(blocks)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, frames):
                return next(self.blocks), False
        pcm = record_utterance(wait_seconds=4, stream_factory=Stream,
                               threshold=450, silence_seconds=2.2)
        self.assertIn(block(2000), pcm)

    def test_planner_uses_one_system_prompt_and_retries(self):
        client = Mock()
        client.chat_json.side_effect = [
            "{}",
            json.dumps({"type": "response", "response": "Hello!"}),
        ]
        selector = Mock()
        selector.catalogue.return_value = []
        planner = TaskPlanner(client, selector)
        plan = planner.plan([
            {"role": "system", "content": "Old prompt"},
            {"role": "assistant", "content": "I couldn't create a reliable task plan: Unknown plan type."},
            {"role": "user", "content": "Hello"},
        ], reply_language="en")
        self.assertEqual(plan.response, "Hello!")
        messages = client.chat_json.call_args.args[0]
        self.assertEqual(sum(m["role"] == "system" for m in messages), 1)
        self.assertNotIn("Old prompt", str(messages))
        self.assertEqual(client.chat_json.call_count, 2)


if __name__ == "__main__":
    unittest.main()
