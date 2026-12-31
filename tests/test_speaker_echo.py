import unittest

from assistant.voice.handsfree import is_speaker_echo


class SpeakerEchoTests(unittest.TestCase):
    def test_filters_recent_playback_fragment(self):
        spoken = "Thank you for rephrasing your request. How can I assist you today?"
        self.assertTrue(is_speaker_echo("Thank you.", spoken, seconds_since_playback=0.8))
        self.assertFalse(is_speaker_echo("Thank you.", spoken, seconds_since_playback=8))
        self.assertFalse(is_speaker_echo("Open Photos.", spoken, seconds_since_playback=1))

    def test_short_confirmations_are_not_filtered(self):
        self.assertFalse(is_speaker_echo("Yes.", "Yes, I can help.", seconds_since_playback=1))


if __name__ == "__main__":
    unittest.main()
