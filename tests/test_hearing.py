from array import array
import os
import unittest
from unittest.mock import patch

from assistant.voice.handsfree import AdaptiveGate, BLOCK, record_utterance
from assistant.voice import stt


class HearingTests(unittest.TestCase):
    def test_gate_adapts_to_background(self):
        gate = AdaptiveGate()
        initial = gate.threshold()
        for _ in range(100):
            gate.observe_quiet(100)
        self.assertGreater(gate.threshold(), initial)
        self.assertLess(gate.threshold(), 500)

    def test_preserves_pause_and_quiet_ending(self):
        quiet = array("h", [0] * BLOCK).tobytes()
        voice = array("h", [500] * BLOCK).tobytes()
        soft = array("h", [150] * BLOCK).tobytes()

        class Stream:
            def __init__(self, **kwargs):
                self.blocks = iter([quiet] * 10 + [voice] * 8 +
                                   [quiet] * 60 + [voice] * 8 +
                                   [soft] * 5 + [quiet] * 150)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, frames):
                return next(self.blocks), False

        with patch.dict(os.environ, {}, clear=True):
            pcm = record_utterance(wait_seconds=4, stream_factory=Stream)
        self.assertEqual(pcm.count(voice), 16)
        self.assertIn(soft, pcm)

    @patch.object(stt.subprocess, "run")
    def test_optional_vocabulary(self, run):
        run.return_value.stdout = "Hello."
        with patch.dict(os.environ, {"SHWAN_STT_HINTS": "Abhay, Swarnim", "SHWAN_USE_STT_HINTS": "1"}):
            stt.transcribe("test.wav", language="en", prompt="Hey Shwan.")
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--prompt") + 1], "Hey Shwan. Abhay, Swarnim")


if __name__ == "__main__":
    unittest.main()
