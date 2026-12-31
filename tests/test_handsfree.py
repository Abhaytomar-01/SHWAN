import unittest
from array import array

from assistant.voice.handsfree import (
    BLOCK, is_sleep, loud_enough, record_utterance, wake_command,
)
from assistant.voice.tts import pronounce_names


class HandsFreeTests(unittest.TestCase):
    def test_wake_phrases(self):
        for text in ("Hey Shwan", "Hi, Shawn!", "Hey, Xuan!", "Listen."):
            self.assertEqual(wake_command(text), "")
        self.assertEqual(wake_command("Hey Shwan, what time is it?"), "what time is it?")
        self.assertIsNone(wake_command("What time is it?"))

    def test_sleep(self):
        self.assertTrue(is_sleep("Stop listening."))
        self.assertTrue(is_sleep("Go to sleep"))
        self.assertFalse(is_sleep("Please explain how to sleep"))

    def test_record_until_silence(self):
        quiet = array("h", [0] * BLOCK).tobytes()
        voice = array("h", [1000] * BLOCK).tobytes()
        class Stream:
            def __init__(self, **kwargs):
                self.blocks = iter([quiet] * 5 + [voice] * 10 + [quiet] * 45)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, frames):
                return next(self.blocks), False
        self.assertFalse(loud_enough(quiet, 450))
        pcm = record_utterance(wait_seconds=4, stream_factory=Stream, threshold=450, silence_seconds=0.9)
        self.assertIn(voice, pcm)

    def test_pronunciation(self):
        self.assertEqual(pronounce_names("I am SHWAN.", "en"), "I am [Shwan](/ʃwˈɑn/).")
        self.assertEqual(pronounce_names("SHWAN", "hi"), "श्वान")


if __name__ == "__main__":
    unittest.main()
