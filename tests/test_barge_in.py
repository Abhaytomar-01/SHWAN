import threading
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
from assistant.voice import barge, tts


class BargeTests(unittest.TestCase):
    def test_explicit_interruption_phrases(self):
        for phrase in ("Stop Shwan.", "Stop, Shawn!", "Please stop speaking."):
            self.assertTrue(barge.is_interrupt(phrase))
        self.assertFalse(barge.is_interrupt("The weather is sunny today."))

    def test_playback_aborts_when_interrupted(self):
        event = threading.Event()
        stream = Mock()
        stream.write.side_effect = lambda data: event.set()
        with patch("sounddevice.query_devices", return_value={
            "name": "Test speakers", "default_samplerate": 24000
        }), patch.object(barge, "watch_interrupt", return_value=nullcontext(event)), \
             patch("assistant.voice.devices.open_stream", return_value=nullcontext(stream)), \
             patch("assistant.voice.devices.settle_audio"):
            stopped = tts.play_audio(np.ones(5000, dtype=np.float32), 24000,
                                     interruptible=True)
        self.assertTrue(stopped)
        stream.abort.assert_called_once()
        self.assertEqual(stream.write.call_count, 1)


if __name__ == "__main__":
    unittest.main()
