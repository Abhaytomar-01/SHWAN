import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import assistant.main as app
from assistant.voice import audio, session, stt, tts


class FakeStream:
    def __init__(self, callback, **options):
        self.callback = callback

    def __enter__(self):
        self.callback(b"\x00\x00" * audio.SAMPLE_RATE, audio.SAMPLE_RATE, None, None)
        return self

    def __exit__(self, *args):
        return False


class VoiceTests(unittest.TestCase):
    def test_recording_is_one_second_wav(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.wav"
            seconds = audio.record_until_enter(path, FakeStream, lambda prompt: "")
            with wave.open(str(path)) as file:
                self.assertEqual(file.getframerate(), 16000)
        self.assertEqual(seconds, 1.0)

    def test_blank_audio_marker_is_removed(self):
        output = SimpleNamespace(stdout=" [BLANK_AUDIO]\n")
        with patch.object(stt.subprocess, "run", return_value=output):
            self.assertEqual(stt.transcribe("a.wav"), "")

    def test_code_and_links_are_not_read_aloud(self):
        spoken = tts.speakable("**Hi** ```x = 1``` https://a.com")
        self.assertNotIn("x = 1", spoken)
        self.assertNotIn("http", spoken)

    def test_voice_turn_reaches_handler_and_speaks(self):
        said, paths = [], []

        def record(path):
            path.write_bytes(b"x")
            paths.append(path)
            return 2.0

        class Speaker:
            def speak(self, text, *, language="en"):
                said.append(text)

        with patch.dict("sys.modules", {"sounddevice": SimpleNamespace()}), \
             patch.object(stt, "check_ready"), patch.object(tts, "Speaker", Speaker), \
             patch.object(audio, "record_until_enter", record), \
             patch.object(stt, "transcribe", return_value="hello"), \
             patch("builtins.input", side_effect=["", "q"]):
            session.run(lambda text, **options: f"got {text}", lambda text: False)

        self.assertEqual(said, ["got hello"])
        self.assertFalse(paths[0].exists())


class SharedHandlerTests(unittest.TestCase):
    def test_recall_goes_through_the_shared_handler(self):
        record = {"attribute": "learning", "value": "C++", "status": "current"}
        core = SimpleNamespace(recognize_intent=lambda text: None)
        with patch.object(app, "current_records", return_value=[record]):
            reply = app.handle_message(core, [], "What am I learning?")
        self.assertIn("C++", reply)


if __name__ == "__main__":
    unittest.main()
