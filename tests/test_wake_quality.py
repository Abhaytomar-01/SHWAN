import unittest
from types import SimpleNamespace
from unittest.mock import patch

from assistant.voice.handsfree import wake_command
from assistant.voice import stt


class WakeQualityTests(unittest.TestCase):
    def test_short_and_repeated_wake_phrases(self):
        for phrase in ("Listen.", "Listen, listen.", "Hai Shuan.", "Hi Shwan."):
            self.assertEqual(wake_command(phrase), "")
        self.assertEqual(wake_command("Listen, what time is it?"), "what time is it?")
        self.assertIsNone(wake_command("I am listening to music."))

    @patch.object(stt.subprocess, "run")
    def test_prompt_is_only_added_when_requested(self, run):
        run.return_value = SimpleNamespace(stdout="Listen.")
        self.assertEqual(stt.transcribe("test.wav", language="en", prompt="Listen."), "Listen.")
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--prompt") + 1], "Listen.")
        stt.transcribe("test.wav", language="en")
        self.assertNotIn("--prompt", run.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
