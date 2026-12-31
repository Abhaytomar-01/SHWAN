import os
import unittest
from unittest.mock import patch

from assistant.voice import handsfree, stt
from assistant.voice.vad import contains_speech, FRAME_BYTES


class FalseHearingTests(unittest.TestCase):
    def test_silence_is_not_speech(self):
        self.assertFalse(contains_speech(bytes(FRAME_BYTES * 100)))
        self.assertFalse(contains_speech(b""))

    def test_silent_wake_never_reaches_whisper(self):
        with patch.object(stt, "transcribe") as transcribe:
            self.assertEqual(handsfree.transcribe_pcm(bytes(FRAME_BYTES * 100), "en", wake=True), "")
            transcribe.assert_not_called()

    def test_old_name_hints_are_disabled_by_default(self):
        with patch.dict(os.environ, {"SHWAN_STT_HINTS": "Abhay, Swarnim"}, clear=True), \
             patch.object(stt.subprocess, "run") as run:
            run.return_value.stdout = "Hello."
            stt.transcribe("test.wav", language="en")
            self.assertNotIn("--prompt", run.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
